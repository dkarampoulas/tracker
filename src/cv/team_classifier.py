"""Upper-torso CIE Lab KMeans team classifier with referee/goalkeeper detection and temporal voting."""

from __future__ import annotations

import logging
import math
from collections import Counter, deque
from typing import Any

import cv2
import numpy as np
from sklearn.cluster import KMeans

from src.config import PITCH_LENGTH_M, PITCH_WIDTH_M

logger = logging.getLogger(__name__)

# HSV pitch grass exclusion range
_GRASS_HSV_LOWER = np.array([30, 35, 35], dtype=np.uint8)
_GRASS_HSV_UPPER = np.array([90, 255, 255], dtype=np.uint8)


class JerseyTeamClassifier:
    """Classifies tracked players into team_id 0/1 or referee (2) with stable majority voting."""

    def __init__(
        self,
        warmup_min_samples: int = 14,
        refit_max_frames: int = 30,
        vote_window: int = 25,
        max_referees_per_frame: int = 3,
        random_state: int = 42,
    ) -> None:
        self.warmup_min_samples = int(warmup_min_samples)
        self.refit_max_frames = int(refit_max_frames)
        self.vote_window = int(vote_window)
        self.max_referees_per_frame = int(max_referees_per_frame)
        self.random_state = int(random_state)

        self._warmup_features: list[np.ndarray] = []
        self._frames_seen: int = 0
        self._centroids: np.ndarray | None = None  # shape (2, 3) in CIE Lab
        self._is_permanently_fitted: bool = False

        self._team_history: dict[int, deque[int]] = {}
        self._role_history: dict[int, deque[str]] = {}

    def reset(self) -> None:
        """Reset learned centroids and temporal voting histories."""
        self._warmup_features.clear()
        self._frames_seen = 0
        self._centroids = None
        self._is_permanently_fitted = False
        self._team_history.clear()
        self._role_history.clear()

    @staticmethod
    def _extract_jersey_lab(
        frame_bgr: np.ndarray,
        bbox_xyxy: tuple[float, float, float, float],
    ) -> np.ndarray | None:
        """Extract upper-torso crop, mask pitch grass in HSV, and return median CIE Lab (L, a, b)."""
        h, w = frame_bgr.shape[:2]
        bx1, by1, bx2, by2 = (float(bbox_xyxy[0]), float(bbox_xyxy[1]), float(bbox_xyxy[2]), float(bbox_xyxy[3]))
        bw = bx2 - bx1
        bh = by2 - by1
        if bw < 3.0 or bh < 6.0:
            return None

        # Upper-torso crop: x in [20%, 80%], y in [15%, 52%]
        x1 = int(np.clip(round(bx1 + 0.20 * bw), 0, max(0, w - 1)))
        x2 = int(np.clip(round(bx1 + 0.80 * bw), x1 + 1, w))
        y1 = int(np.clip(round(by1 + 0.15 * bh), 0, max(0, h - 1)))
        y2 = int(np.clip(round(by1 + 0.52 * bh), y1 + 1, h))

        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        grass_mask = cv2.inRange(hsv, _GRASS_HSV_LOWER, _GRASS_HSV_UPPER)
        fg_mask = grass_mask == 0

        lab_u8 = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        # Convert OpenCV 8-bit Lab to standard CIE Lab: L in [0,100], a/b in [-128,127]
        lab = np.empty_like(lab_u8, dtype=np.float64)
        lab[..., 0] = lab_u8[..., 0] * (100.0 / 255.0)
        lab[..., 1] = lab_u8[..., 1].astype(np.float64) - 128.0
        lab[..., 2] = lab_u8[..., 2].astype(np.float64) - 128.0

        valid_pixels = lab[fg_mask]
        total_pixels = lab.shape[0] * lab.shape[1]
        # Guard against green goalkeeper kits losing all pixels to grass exclusion
        if len(valid_pixels) >= max(4, int(0.15 * total_pixels)):
            chosen = valid_pixels
        else:
            ch, cw = lab.shape[:2]
            cx1, cx2 = cw // 4, max(cw // 4 + 1, (3 * cw) // 4)
            cy1, cy2 = ch // 4, max(ch // 4 + 1, (3 * ch) // 4)
            chosen = lab[cy1:cy2, cx1:cx2].reshape(-1, 3)

        if len(chosen) == 0:
            return None
        return np.median(chosen, axis=0).astype(np.float64)

    @staticmethod
    def _is_ref_color_signature(lab_vec: np.ndarray) -> bool:
        """Detect extreme dark black or bright neon-yellow referee jersey colors in CIE Lab."""
        L, a, b = float(lab_vec[0]), float(lab_vec[1]), float(lab_vec[2])
        chroma = math.hypot(a, b)
        is_dark_black = L < 24.0 and chroma < 16.0
        is_neon_yellow = L > 56.0 and b > 36.0 and (-35.0 <= a <= 18.0)
        return is_dark_black or is_neon_yellow

    def _fit_kmeans(self, samples: np.ndarray) -> None:
        """Fit 2-cluster KMeans in CIE Lab while preserving cluster ID order across refits."""
        if len(samples) < 2:
            return
        if len(np.unique(np.round(samples, 2), axis=0)) < 2:
            # Degenerate identical samples: avoid crash, wait for more diversity
            if self._centroids is None:
                c0 = samples[0].copy()
                c1 = c0 + np.array([0.0, 20.0, 0.0], dtype=np.float64)
                self._centroids = np.vstack([c0, c1])
            return

        km = KMeans(n_clusters=2, n_init=10, random_state=self.random_state)
        km.fit(samples)
        new_centroids = km.cluster_centers_.astype(np.float64)

        if self._centroids is not None:
            # Match new cluster indices to old centroids to avoid mid-warmup team flips
            d_keep = np.linalg.norm(new_centroids[0] - self._centroids[0]) + np.linalg.norm(
                new_centroids[1] - self._centroids[1]
            )
            d_swap = np.linalg.norm(new_centroids[1] - self._centroids[0]) + np.linalg.norm(
                new_centroids[0] - self._centroids[1]
            )
            if d_swap < d_keep:
                new_centroids = new_centroids[[1, 0]]

        self._centroids = new_centroids

    def _majority_vote(self, track_id: int, raw_team: int) -> int:
        hist = self._team_history.setdefault(track_id, deque(maxlen=self.vote_window))
        hist.append(int(raw_team))
        counts = Counter(hist)
        most_common_count = counts.most_common(1)[0][1]
        tied = [k for k, v in counts.items() if v == most_common_count]
        if len(tied) == 1:
            return int(tied[0])
        # Tie-break toward most recent vote present in tied set
        for vote in reversed(hist):
            if vote in tied:
                return int(vote)
        return int(raw_team)

    def _majority_role(self, track_id: int, raw_role: str) -> str:
        hist = self._role_history.setdefault(track_id, deque(maxlen=self.vote_window))
        hist.append(raw_role)
        counts = Counter(hist)
        most_common_count = counts.most_common(1)[0][1]
        tied = [k for k, v in counts.items() if v == most_common_count]
        if len(tied) == 1:
            return tied[0]
        for vote in reversed(hist):
            if vote in tied:
                return vote
        return raw_role

    def _nearest_team(self, lab_vec: np.ndarray | None) -> tuple[int, float, float]:
        """Return (nearest_team_id, min_dist, inter_centroid_dist)."""
        if self._centroids is None or lab_vec is None:
            return 0, 0.0, 0.0
        d0 = float(np.linalg.norm(lab_vec - self._centroids[0]))
        d1 = float(np.linalg.norm(lab_vec - self._centroids[1]))
        inter = float(np.linalg.norm(self._centroids[0] - self._centroids[1]))
        if d0 <= d1:
            return 0, d0, inter
        return 1, d1, inter

    def classify_players(
        self,
        frame_bgr: np.ndarray,
        detections: list[dict[str, Any]],
        pitch_coords_m: dict[int, tuple[float, float]] | None = None,
    ) -> list[dict[str, Any]]:
        """Enrich player detections with stable team_id (0|1|2) and role ('PLAYER'|'GK'|'REF')."""
        if not detections:
            return []

        self._frames_seen += 1

        # 1. Extract CIE Lab jersey features for every player
        features: list[np.ndarray | None] = []
        for det in detections:
            bbox = det.get("bbox_xyxy")
            feat = self._extract_jersey_lab(frame_bgr, bbox) if bbox is not None else None
            features.append(feat)

        # 2. Collect warmup crops (outfield players only so refs/GKs don't skew centroids)
        if not self._is_permanently_fitted:
            for det, feat in zip(detections, features):
                if feat is None:
                    continue
                role_hint = det.get("role_hint")
                if role_hint in ("REF", "GK"):
                    continue
                self._warmup_features.append(feat)

            if len(self._warmup_features) > 600:
                # Cap memory if warmup spans crowded frames
                self._warmup_features = self._warmup_features[-600:]

            n_warmup = len(self._warmup_features)
            if n_warmup >= self.warmup_min_samples and self._frames_seen <= self.refit_max_frames:
                self._fit_kmeans(np.vstack(self._warmup_features))
                if self._frames_seen >= self.refit_max_frames:
                    self._is_permanently_fitted = True
            elif n_warmup >= self.warmup_min_samples and self._centroids is None:
                self._fit_kmeans(np.vstack(self._warmup_features))
                self._is_permanently_fitted = True
            elif self._frames_seen >= self.refit_max_frames and self._centroids is None and n_warmup >= 2:
                self._fit_kmeans(np.vstack(self._warmup_features))
                self._is_permanently_fitted = True
            elif self._centroids is None and n_warmup >= 2:
                # Temporary fit so early frames (or small tests) already separate two jerseys
                self._fit_kmeans(np.vstack(self._warmup_features))

        # 3. Referee identification (role_hint OR black/neon-yellow outlier, capped <= 3 per frame)
        ref_candidates: list[tuple[int, int, float]] = []  # (idx, priority, outlier_dist)
        raw_roles: list[str] = ["PLAYER"] * len(detections)
        raw_teams: list[int] = [0] * len(detections)
        min_dists: list[float] = [0.0] * len(detections)

        for idx, (det, feat) in enumerate(zip(detections, features)):
            role_hint = det.get("role_hint")
            nearest, min_d, inter_d = self._nearest_team(feat)
            raw_teams[idx] = nearest
            min_dists[idx] = min_d

            if role_hint == "REF":
                ref_candidates.append((idx, 2, min_d + 100.0))
            elif role_hint == "GK":
                raw_roles[idx] = "GK"
            elif feat is not None and self._centroids is not None and self._is_ref_color_signature(feat):
                # Ensure the color is actually an outlier relative to both team centroids
                thresh = max(24.0, min(42.0, 1.05 * inter_d))
                if min_d >= thresh:
                    ref_candidates.append((idx, 1, min_d))

        # Enforce max_referees_per_frame cap using unique track_id ranking
        ref_candidates.sort(key=lambda item: (item[1], item[2]), reverse=True)
        chosen_ref_indices: set[int] = set()
        seen_ref_ids: set[int] = set()
        for idx, _, _ in ref_candidates:
            tid = int(detections[idx].get("track_id", idx))
            if tid in seen_ref_ids:
                continue
            if len(seen_ref_ids) >= self.max_referees_per_frame:
                break
            seen_ref_ids.add(tid)
            chosen_ref_indices.add(idx)

        for idx in chosen_ref_indices:
            raw_roles[idx] = "REF"
            raw_teams[idx] = 2

        # 4. Goalkeeper heuristic when pitch coordinates are available (< 18m from either goal line)
        if pitch_coords_m:
            left_zone: list[tuple[int, float, float]] = []   # (idx, x_m, dist_from_centroids)
            right_zone: list[tuple[int, float, float]] = []
            for idx, det in enumerate(detections):
                if raw_roles[idx] == "REF":
                    continue
                tid = int(det.get("track_id", -1))
                pos = pitch_coords_m.get(tid)
                if pos is None:
                    continue
                x_m, y_m = float(pos[0]), float(pos[1])
                if not (6.0 <= y_m <= PITCH_WIDTH_M - 6.0):
                    continue
                if x_m <= 18.0:
                    left_zone.append((idx, x_m, min_dists[idx]))
                elif x_m >= PITCH_LENGTH_M - 18.0:
                    right_zone.append((idx, x_m, min_dists[idx]))

            for zone_items, sort_left in ((left_zone, True), (right_zone, False)):
                if not zone_items:
                    continue
                # Deepest player inside the 18m goal zone
                deepest_idx, _, d_outlier = (
                    min(zone_items, key=lambda t: t[1])
                    if sort_left
                    else max(zone_items, key=lambda t: t[1])
                )
                if raw_roles[deepest_idx] == "GK" or (
                    self._centroids is not None and d_outlier >= 22.0
                ):
                    raw_roles[deepest_idx] = "GK"
                    # Assign GK to the majority team of nearby outfield players in the same box if known
                    teammate_votes = [
                        raw_teams[i]
                        for i, _, _ in zone_items
                        if i != deepest_idx and raw_teams[i] in (0, 1)
                    ]
                    if teammate_votes:
                        raw_teams[deepest_idx] = Counter(teammate_votes).most_common(1)[0][0]

        # 5. Apply majority-vote temporal smoothing per track_id
        enriched: list[dict[str, Any]] = []
        for idx, det in enumerate(detections):
            item = dict(det)
            tid = int(det.get("track_id", idx))
            r_team = int(raw_teams[idx])
            r_role = raw_roles[idx]

            stable_role = self._majority_role(tid, r_role)
            stable_team = self._majority_vote(tid, r_team)

            # Keep team_id and role strictly consistent
            if stable_role == "REF":
                stable_team = 2
            elif stable_team == 2 and stable_role != "REF":
                # Fallback to current non-ref assignment when role vote overrides a brief ref vote
                stable_team = r_team if r_team in (0, 1) else self._nearest_team(features[idx])[0]

            item["team_id"] = int(stable_team)
            item["role"] = stable_role
            enriched.append(item)

        return enriched
