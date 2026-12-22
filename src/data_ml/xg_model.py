"""Train, calibrate, evaluate, and serve a Premier League Expected Goals (xG) ML model.

Pipeline guarantees:
- Audits schema, duplicates, invalid rows, and missingness with explicit justification.
- Strictly splits by ``match_id`` (``GroupShuffleSplit``: ~70% train / ~15% val / ~15% test)
  BEFORE fitting imputers, scalers, encoders, models, or probability calibrators.
- Compares Naive Baseline (``DummyClassifier``), Linear Baseline (``LogisticRegression``),
  raw ``HistGradientBoostingClassifier``, and validation-set Isotonic-calibrated GBDT
  (plus Platt sigmoid diagnostic comparison).
- Evaluates held-out test metrics with 95% bootstrap CIs (``n_boot=1000``, ``seed=42``),
  slice-based error analysis, Pearson r / MAE against StatsBomb xG, permutation importance,
  inference latency, and model size.
- Saves model bundle to ``data/models/pl_xg_model.joblib``, metrics JSON, rich Markdown
  evaluation report, and 3 publication-grade PNG diagnostics under ``outputs/ml_diagnostics/``.
"""

from __future__ import annotations

import json
import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy import stats as scipy_stats
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    GOAL_CENTER_Y_M,
    GOAL_Y_MAX_M,
    GOAL_Y_MIN_M,
    ML_DIAG_DIR,
    MODELS_DIR,
    PENALTY_BOX_LENGTH_M,
    PENALTY_BOX_Y_MAX_M,
    PENALTY_BOX_Y_MIN_M,
    PENALTY_SPOT_M,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    PL_DATA_DIR,
    SIX_YARD_LENGTH_M,
    SIX_YARD_Y_MAX_M,
    SIX_YARD_Y_MIN_M,
)
from src.data_ml.pl_data_fetcher import compute_shot_geometry, fetch_all_premier_league_data

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = MODELS_DIR / "pl_xg_model.joblib"
DEFAULT_SHOTS_PATH = PL_DATA_DIR / "pl_shots_freeze_frames.csv"
DEFAULT_BENCHMARKS_PATH = PL_DATA_DIR / "pl_team_benchmarks.csv"
DEFAULT_FPL_PLAYERS_PATH = PL_DATA_DIR / "fpl_players_2025_26.csv"
DEFAULT_SET_PIECES_PATH = PL_DATA_DIR / "pl_set_pieces_summary.csv"

CONTINUOUS_FEATURES = [
    "distance_m",
    "goal_angle_deg",
    "closest_defender_m",
    "defenders_in_cone",
    "gk_distance_m",
]
BINARY_FEATURES = [
    "is_header",
    "closest_defender_missing",
    "gk_distance_missing",
]
CATEGORICAL_FEATURES = ["play_pattern"]
MODEL_INPUT_FEATURES = CONTINUOUS_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
VALID_PLAY_PATTERNS = ["Open Play", "From Corner", "From Free Kick", "Penalty", "Other"]

XG_MIN_CLAMP = 0.005
XG_MAX_CLAMP = 0.99

# Physical monotonic constraints aligned to ColumnTransformer output:
# [distance_m, goal_angle_deg, closest_defender_m, defenders_in_cone, gk_distance_m,
#  is_header, closest_defender_missing, gk_distance_missing, play_pattern(5)]
_HGB_MONOTONIC_CST = [-1, 1, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0]


def _make_hgb_classifier(random_state: int = 42) -> HistGradientBoostingClassifier:
    """Create regularized HistGradientBoostingClassifier with physical monotonic constraints."""
    kwargs: dict[str, Any] = {
        "max_depth": 3,
        "max_leaf_nodes": 7,
        "learning_rate": 0.04,
        "max_iter": 150,
        "min_samples_leaf": 45,
        "l2_regularization": 10.0,
        "random_state": random_state,
    }
    try:
        return HistGradientBoostingClassifier(monotonic_cst=_HGB_MONOTONIC_CST, **kwargs)
    except TypeError:
        return HistGradientBoostingClassifier(**kwargs)

# Broadcast Premier League dark plot styling
_BG_DARK = "#12091F"
_PANEL_DARK = "#1B102E"
_GRID_COLOR = "#33224E"
_TEXT_LIGHT = "#F2EDF7"
_TEXT_MUTED = "#B7A6CC"
_CYAN = "#00E5FF"
_CORAL = "#FF3366"
_GOLD = "#FFD166"
_GREEN = "#3CFF78"
_PURPLE_ACCENT = "#B388FF"


def _apply_dark_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": _BG_DARK,
            "axes.facecolor": _PANEL_DARK,
            "axes.edgecolor": _GRID_COLOR,
            "axes.labelcolor": _TEXT_LIGHT,
            "text.color": _TEXT_LIGHT,
            "xtick.color": _TEXT_MUTED,
            "ytick.color": _TEXT_MUTED,
            "grid.color": _GRID_COLOR,
            "grid.alpha": 0.65,
            "font.family": "DejaVu Sans",
            "legend.facecolor": _PANEL_DARK,
            "legend.edgecolor": _GRID_COLOR,
            "savefig.facecolor": _BG_DARK,
        }
    )


def _make_one_hot_encoder() -> OneHotEncoder:
    """Create OneHotEncoder compatible across scikit-learn versions."""
    try:
        return OneHotEncoder(
            categories=[VALID_PLAY_PATTERNS],
            handle_unknown="ignore",
            sparse_output=False,
        )
    except TypeError:
        return OneHotEncoder(
            categories=[VALID_PLAY_PATTERNS],
            handle_unknown="ignore",
            sparse=False,
        )


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), CONTINUOUS_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
            ("cat", _make_one_hot_encoder(), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _calibrate_prefit(estimator: Any, X_val_t: np.ndarray, y_val: np.ndarray, method: str) -> CalibratedClassifierCV:
    """Calibrate an already-fitted estimator cleanly across sklearn <1.6 and >=1.6."""
    try:
        from sklearn.frozen import FrozenEstimator

        cal = CalibratedClassifierCV(FrozenEstimator(estimator), method=method)
    except ImportError:
        cal = CalibratedClassifierCV(estimator, method=method, cv="prefit")
    cal.fit(X_val_t, y_val)
    return cal


def _audit_and_clean_shots(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit raw shot dataset, report missingness/anomalies, and drop strictly invalid rows."""
    raw_rows = int(len(df_raw))
    raw_matches = int(df_raw["match_id"].nunique()) if "match_id" in df_raw.columns else 0
    data_sources = sorted(set(df_raw["data_source"].astype(str))) if "data_source" in df_raw.columns else ["unknown"]

    missing_summary: dict[str, dict[str, Any]] = {}
    for col in df_raw.columns:
        n_miss = int(df_raw[col].isna().sum())
        if n_miss > 0:
            missing_summary[col] = {
                "missing_count": n_miss,
                "missing_pct": round(100.0 * n_miss / max(raw_rows, 1), 2),
            }

    dup_subset = [c for c in ["match_id", "team", "player", "minute", "x_m", "y_m", "statsbomb_xg"] if c in df_raw.columns]
    duplicate_count = int(df_raw.duplicated(subset=dup_subset).sum()) if dup_subset else 0

    df = df_raw.copy()
    numeric_cols = [
        "distance_m", "goal_angle_deg", "closest_defender_m",
        "defenders_in_cone", "gk_distance_m", "is_header", "is_goal", "x_m", "y_m", "statsbomb_xg",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_target_mask = df["is_goal"].isna() | (~df["is_goal"].isin([0, 1]))
    missing_core_geom_mask = df["distance_m"].isna() | df["goal_angle_deg"].isna() | df["match_id"].isna()
    neg_dist_mask = (
        (df["distance_m"] < 0)
        | (df["closest_defender_m"] < 0)
        | (df["gk_distance_m"] < 0)
        | (df["defenders_in_cone"] < 0)
    )
    out_of_bounds_mask = (
        df["x_m"].notna() & ((df["x_m"] < -0.5) | (df["x_m"] > PITCH_LENGTH_M + 0.5))
    ) | (
        df["y_m"].notna() & ((df["y_m"] < -0.5) | (df["y_m"] > PITCH_WIDTH_M + 0.5))
    )

    drop_mask = missing_target_mask | missing_core_geom_mask | neg_dist_mask | out_of_bounds_mask
    df_clean = df.loc[~drop_mask].copy().reset_index(drop=True)

    df_clean["is_goal"] = df_clean["is_goal"].astype(int)
    df_clean["is_header"] = df_clean["is_header"].fillna(0).astype(int).clip(0, 1)
    df_clean["defenders_in_cone"] = df_clean["defenders_in_cone"].fillna(0).astype(int).clip(lower=0)
    df_clean["play_pattern"] = df_clean["play_pattern"].fillna("Other").astype(str)
    df_clean["play_pattern"] = np.where(
        df_clean["play_pattern"].isin(VALID_PLAY_PATTERNS),
        df_clean["play_pattern"],
        "Other",
    )

    # Create missingness indicators BEFORE any imputation (retaining valid rows!)
    df_clean["closest_defender_missing"] = df_clean["closest_defender_m"].isna().astype(int)
    df_clean["gk_distance_missing"] = df_clean["gk_distance_m"].isna().astype(int)

    # Missingness breakdown by play_pattern for interpretability
    miss_by_pattern: dict[str, dict[str, int]] = {}
    for pp, sub in df_clean.groupby("play_pattern"):
        miss_by_pattern[str(pp)] = {
            "n_shots": int(len(sub)),
            "closest_defender_missing": int(sub["closest_defender_missing"].sum()),
            "gk_distance_missing": int(sub["gk_distance_missing"].sum()),
        }

    audit = {
        "raw_rows": raw_rows,
        "raw_matches": raw_matches,
        "clean_rows": int(len(df_clean)),
        "clean_matches": int(df_clean["match_id"].nunique()),
        "dropped_rows": int(drop_mask.sum()),
        "dropped_breakdown": {
            "missing_or_invalid_target": int(missing_target_mask.sum()),
            "missing_core_geometry_or_match_id": int(missing_core_geom_mask.sum()),
            "negative_distance_or_count": int(neg_dist_mask.sum()),
            "out_of_pitch_bounds": int(out_of_bounds_mask.sum()),
        },
        "duplicate_rows_detected": duplicate_count,
        "goals_total": int(df_clean["is_goal"].sum()),
        "goal_rate": round(float(df_clean["is_goal"].mean()), 4),
        "data_sources": data_sources,
        "missing_columns_raw": missing_summary,
        "missing_by_play_pattern": miss_by_pattern,
        "play_pattern_counts": {str(k): int(v) for k, v in df_clean["play_pattern"].value_counts().items()},
        "dtypes": {str(k): str(v) for k, v in df_raw.dtypes.items()},
    }
    return df_clean, audit


def _fit_imputation_medians(train_df: pd.DataFrame) -> dict[str, float]:
    """Compute contextual medians strictly on the training split (non-penalty shots)."""
    non_pen = train_df[train_df["play_pattern"] != "Penalty"]
    cdef_med = non_pen["closest_defender_m"].median()
    if pd.isna(cdef_med):
        cdef_med = train_df["closest_defender_m"].median()
    gk_med = non_pen["gk_distance_m"].median()
    if pd.isna(gk_med):
        gk_med = train_df["gk_distance_m"].median()
    return {
        "closest_defender_m_non_penalty": float(cdef_med) if pd.notna(cdef_med) else 2.0,
        "gk_distance_m_non_penalty": float(gk_med) if pd.notna(gk_med) else 8.0,
        "closest_defender_m_penalty": float(PENALTY_SPOT_M),
        "gk_distance_m_penalty": float(PENALTY_SPOT_M),
    }


def _apply_imputation(df: pd.DataFrame, medians: dict[str, float]) -> pd.DataFrame:
    """Apply contextual missing-value imputation without mutating caller DataFrame."""
    out = df[MODEL_INPUT_FEATURES].copy()
    is_pen = out["play_pattern"] == "Penalty"

    cdef_fill = np.where(is_pen, medians["closest_defender_m_penalty"], medians["closest_defender_m_non_penalty"])
    gk_fill = np.where(is_pen, medians["gk_distance_m_penalty"], medians["gk_distance_m_non_penalty"])

    out["closest_defender_m"] = pd.to_numeric(out["closest_defender_m"], errors="coerce").fillna(
        pd.Series(cdef_fill, index=out.index)
    )
    out["gk_distance_m"] = pd.to_numeric(out["gk_distance_m"], errors="coerce").fillna(
        pd.Series(gk_fill, index=out.index)
    )
    out["distance_m"] = pd.to_numeric(out["distance_m"], errors="coerce").clip(lower=0.0)
    out["goal_angle_deg"] = pd.to_numeric(out["goal_angle_deg"], errors="coerce").clip(0.0, 180.0)
    out["defenders_in_cone"] = pd.to_numeric(out["defenders_in_cone"], errors="coerce").fillna(0).clip(lower=0)
    out["is_header"] = pd.to_numeric(out["is_header"], errors="coerce").fillna(0).clip(0, 1)
    return out


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error using equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        if np.any(mask):
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def _point_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sb_xg: np.ndarray | None = None,
) -> dict[str, float | None]:
    y_p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    y_t = np.asarray(y_true, dtype=int)
    both_classes = len(np.unique(y_t)) == 2
    res: dict[str, float | None] = {
        "roc_auc": round(float(roc_auc_score(y_t, y_p)), 4) if both_classes else None,
        "pr_auc": round(float(average_precision_score(y_t, y_p)), 4) if both_classes else None,
        "brier_score": round(float(brier_score_loss(y_t, y_p)), 5),
        "log_loss": round(float(log_loss(y_t, y_p, labels=[0, 1])), 5),
        "ece_10bin": round(_compute_ece(y_t, y_p, n_bins=10), 5),
        "predicted_xg_sum": round(float(y_p.sum()), 2),
        "actual_goals_sum": int(y_t.sum()),
        "xg_to_goals_ratio": round(float(y_p.sum() / max(y_t.sum(), 1)), 4),
    }
    if sb_xg is not None:
        valid = np.isfinite(sb_xg)
        if valid.sum() >= 5 and np.std(y_p[valid]) > 1e-12 and np.std(sb_xg[valid]) > 1e-12:
            corr, _ = scipy_stats.pearsonr(y_p[valid], sb_xg[valid])
            res["pearson_r_vs_statsbomb"] = round(float(corr), 4)
            res["mae_vs_statsbomb"] = round(float(np.mean(np.abs(y_p[valid] - sb_xg[valid]))), 5)
        else:
            res["pearson_r_vs_statsbomb"] = None
            res["mae_vs_statsbomb"] = None
    return res


def _bootstrap_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float | None]]:
    """Compute 95% percentile bootstrap CIs for ROC-AUC, PR-AUC, Brier Score, and Log-Loss."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)

    roc_vals: list[float] = []
    pr_vals: list[float] = []
    brier_vals: list[float] = []
    ll_vals: list[float] = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_t[idx]
        yp = y_p[idx]
        brier_vals.append(float(brier_score_loss(yt, yp)))
        ll_vals.append(float(log_loss(yt, yp, labels=[0, 1])))
        if len(np.unique(yt)) == 2:
            roc_vals.append(float(roc_auc_score(yt, yp)))
            pr_vals.append(float(average_precision_score(yt, yp)))

    def _ci(arr: list[float], point: float | None) -> dict[str, float | None]:
        if not arr or point is None:
            return {"point": point, "ci_low": None, "ci_high": None}
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {"point": round(float(point), 5), "ci_low": round(float(lo), 5), "ci_high": round(float(hi), 5)}

    pt = _point_metrics(y_t, y_p)
    return {
        "roc_auc": _ci(roc_vals, pt["roc_auc"]),
        "pr_auc": _ci(pr_vals, pt["pr_auc"]),
        "brier_score": _ci(brier_vals, pt["brier_score"]),
        "log_loss": _ci(ll_vals, pt["log_loss"]),
    }


def _slice_error_analysis(
    test_df: pd.DataFrame,
    y_prob: np.ndarray,
    sb_xg: np.ndarray,
) -> dict[str, list[dict[str, Any]]]:
    """Evaluate model calibration & discrimination across tactical shot slices."""
    def _eval_group(label: str, mask: np.ndarray) -> dict[str, Any]:
        yt = test_df["is_goal"].to_numpy(dtype=int)[mask]
        yp = np.clip(y_prob[mask], 1e-6, 1.0 - 1e-6)
        sb = sb_xg[mask]
        n = int(len(yt))
        if n == 0:
            return {"slice": label, "n_shots": 0}
        both = len(np.unique(yt)) == 2 and n >= 5
        sb_valid = np.isfinite(sb)
        return {
            "slice": label,
            "n_shots": n,
            "n_goals": int(yt.sum()),
            "actual_goal_rate": round(float(yt.mean()), 4),
            "mean_pred_xg": round(float(yp.mean()), 4),
            "calibration_diff": round(float(yp.mean() - yt.mean()), 4),
            "statsbomb_xg_mean": round(float(np.mean(sb[sb_valid])), 4) if sb_valid.any() else None,
            "brier_score": round(float(brier_score_loss(yt, yp)), 5),
            "log_loss": round(float(log_loss(yt, yp, labels=[0, 1])), 5),
            "roc_auc": round(float(roc_auc_score(yt, yp)), 4) if both else None,
        }

    pattern_slices = []
    for pp in ["Open Play", "From Corner", "From Free Kick", "Penalty", "Other"]:
        mask = (test_df["play_pattern"] == pp).to_numpy()
        if mask.any():
            pattern_slices.append(_eval_group(pp, mask))

    dist = test_df["distance_m"].to_numpy(dtype=float)
    zone_slices = [
        _eval_group("Inside Box (<=16.5m)", dist <= PENALTY_BOX_LENGTH_M),
        _eval_group("Outside Box (>16.5m)", dist > PENALTY_BOX_LENGTH_M),
    ]

    hdr = test_df["is_header"].to_numpy(dtype=int)
    body_slices = [
        _eval_group("Foot / Other (is_header=0)", hdr == 0),
        _eval_group("Header (is_header=1)", hdr == 1),
    ]

    return {
        "by_play_pattern": pattern_slices,
        "by_distance_zone": zone_slices,
        "by_body_part": body_slices,
    }


def _run_group_cv(
    train_df: pd.DataFrame,
    medians: dict[str, float],
    n_splits: int = 5,
) -> dict[str, dict[str, float]]:
    """Run GroupKFold CV on the training split to verify model stability across matches."""
    groups = train_df["match_id"].to_numpy()
    n_groups = len(np.unique(groups))
    k = min(n_splits, n_groups)
    gkf = GroupKFold(n_splits=k)

    y = train_df["is_goal"].to_numpy(dtype=int)
    results: dict[str, dict[str, list[float]]] = {
        "dummy_prior": {"roc_auc": [], "pr_auc": [], "brier_score": [], "log_loss": []},
        "logistic_regression": {"roc_auc": [], "pr_auc": [], "brier_score": [], "log_loss": []},
        "hgb_raw": {"roc_auc": [], "pr_auc": [], "brier_score": [], "log_loss": []},
    }

    for tr_idx, va_idx in gkf.split(train_df, y, groups):
        tr_sub = train_df.iloc[tr_idx]
        va_sub = train_df.iloc[va_idx]
        fold_medians = _fit_imputation_medians(tr_sub)
        X_tr = _apply_imputation(tr_sub, fold_medians)
        X_va = _apply_imputation(va_sub, fold_medians)
        y_tr = tr_sub["is_goal"].to_numpy(dtype=int)
        y_va = va_sub["is_goal"].to_numpy(dtype=int)

        pre = _build_preprocessor()
        X_tr_t = pre.fit_transform(X_tr)
        X_va_t = pre.transform(X_va)

        models = {
            "dummy_prior": DummyClassifier(strategy="prior"),
            "logistic_regression": LogisticRegression(C=1.0, max_iter=500, random_state=42),
            "hgb_raw": _make_hgb_classifier(random_state=42),
        }
        for name, mdl in models.items():
            mdl.fit(X_tr_t, y_tr)
            p_va = np.clip(mdl.predict_proba(X_va_t)[:, 1], 1e-6, 1.0 - 1e-6)
            results[name]["brier_score"].append(float(brier_score_loss(y_va, p_va)))
            results[name]["log_loss"].append(float(log_loss(y_va, p_va, labels=[0, 1])))
            if len(np.unique(y_va)) == 2:
                results[name]["roc_auc"].append(float(roc_auc_score(y_va, p_va)))
                results[name]["pr_auc"].append(float(average_precision_score(y_va, p_va)))

    summary: dict[str, dict[str, float]] = {}
    for name, metric_lists in results.items():
        summary[name] = {}
        for m, vals in metric_lists.items():
            summary[name][f"{m}_mean"] = round(float(np.mean(vals)), 5) if vals else float("nan")
            summary[name][f"{m}_std"] = round(float(np.std(vals)), 5) if vals else float("nan")
    return summary


class PremierLeagueXGPredictor:
    """Thread-safe inference wrapper around the trained & calibrated Premier League xG bundle."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"xG model bundle not found at {self.model_path}. "
                "Run 'python -m src.data_ml.xg_model' to train it first."
            )
        self.bundle: dict[str, Any] = joblib.load(self.model_path)
        self.preprocessor: ColumnTransformer = self.bundle["preprocessor"]
        self.model: Any = self.bundle["active_model"]
        self.model_name: str = str(self.bundle.get("selected_model", "hgb_isotonic_calibrated"))
        self.medians: dict[str, float] = self.bundle["imputation_medians"]
        # Pre-extract scaler & pattern mapping for fast single-shot NumPy inference (<0.2 ms)
        self._num_scaler: Any = self.preprocessor.named_transformers_["num"]
        self._scaler_mean: np.ndarray = np.asarray(self._num_scaler.mean_, dtype=np.float64)
        self._scaler_scale: np.ndarray = np.asarray(self._num_scaler.scale_, dtype=np.float64)
        self._pattern_to_idx: dict[str, int] = {p: i for i, p in enumerate(VALID_PLAY_PATTERNS)}
        self._feature_vec_len = len(CONTINUOUS_FEATURES) + len(BINARY_FEATURES) + len(VALID_PLAY_PATTERNS)

    def predict_batch(self, df: pd.DataFrame) -> np.ndarray:
        """Predict clamped xG probabilities [0.005, 0.99] for a DataFrame of shot features."""
        work = df.copy()
        work["closest_defender_m"] = pd.to_numeric(work.get("closest_defender_m"), errors="coerce")
        work["gk_distance_m"] = pd.to_numeric(work.get("gk_distance_m"), errors="coerce")
        if "closest_defender_missing" not in work.columns:
            work["closest_defender_missing"] = work["closest_defender_m"].isna().astype(int)
        if "gk_distance_missing" not in work.columns:
            work["gk_distance_missing"] = work["gk_distance_m"].isna().astype(int)
        if "play_pattern" not in work.columns:
            work["play_pattern"] = "Open Play"
        work["play_pattern"] = np.where(
            work["play_pattern"].astype(str).isin(VALID_PLAY_PATTERNS),
            work["play_pattern"].astype(str),
            "Other",
        )
        X_imp = _apply_imputation(work, self.medians)
        X_t = self.preprocessor.transform(X_imp)
        probs = self.model.predict_proba(X_t)[:, 1]
        return np.clip(probs.astype(float), XG_MIN_CLAMP, XG_MAX_CLAMP)

    def predict_shot_xg(
        self,
        distance_m: float,
        goal_angle_deg: float,
        closest_defender_m: float,
        defenders_in_cone: int = 1,
        gk_distance_m: float = 3.5,
        play_pattern: str = "Open Play",
        is_header: int = 0,
    ) -> float:
        """Predict calibrated Expected Goals (xG) for a single shot clamped to [0.005, 0.99]."""
        pp = play_pattern if play_pattern in self._pattern_to_idx else "Other"
        is_pen = pp == "Penalty"

        cdef_missing = 1.0 if (closest_defender_m is None or not math.isfinite(float(closest_defender_m))) else 0.0
        gk_missing = 1.0 if (gk_distance_m is None or not math.isfinite(float(gk_distance_m))) else 0.0
        cdef_val = (
            self.medians["closest_defender_m_penalty"] if is_pen else self.medians["closest_defender_m_non_penalty"]
        ) if cdef_missing else max(0.0, float(closest_defender_m))
        gk_val = (
            self.medians["gk_distance_m_penalty"] if is_pen else self.medians["gk_distance_m_non_penalty"]
        ) if gk_missing else max(0.0, float(gk_distance_m))

        vec = np.zeros((1, self._feature_vec_len), dtype=np.float64)
        raw_cont = (
            max(0.0, float(distance_m)),
            min(180.0, max(0.0, float(goal_angle_deg))),
            cdef_val,
            float(max(0, int(defenders_in_cone))),
            gk_val,
        )
        vec[0, :5] = (np.asarray(raw_cont, dtype=np.float64) - self._scaler_mean) / self._scaler_scale
        vec[0, 5] = 1.0 if int(is_header) else 0.0
        vec[0, 6] = cdef_missing
        vec[0, 7] = gk_missing
        vec[0, 8 + self._pattern_to_idx[pp]] = 1.0

        prob = float(self.model.predict_proba(vec)[0, 1])
        return float(min(XG_MAX_CLAMP, max(XG_MIN_CLAMP, prob)))

    def predict_from_features(self, features: dict[str, Any]) -> float:
        """Convenience wrapper accepting a dict matching shot feature names."""
        return self.predict_shot_xg(
            distance_m=float(features.get("distance_m", 12.0)),
            goal_angle_deg=float(features.get("goal_angle_deg", 25.0)),
            closest_defender_m=features.get("closest_defender_m", np.nan),
            defenders_in_cone=int(features.get("defenders_in_cone", 1)),
            gk_distance_m=features.get("gk_distance_m", 3.5),
            play_pattern=str(features.get("play_pattern", "Open Play")),
            is_header=int(features.get("is_header", 0)),
        )


def _plot_calibration_and_roc(
    out_path: Path,
    y_test: np.ndarray,
    model_probs: dict[str, np.ndarray],
    sb_xg_test: np.ndarray,
) -> None:
    _apply_dark_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=180)
    styles = {
        "dummy_prior": ("Dummy (Prior)", "#8A7CA8", "--", 1.5),
        "logistic_regression": ("Logistic Regression", _CYAN, "-", 2.2),
        "hgb_raw": ("HGB (Raw)", _PURPLE_ACCENT, ":", 2.0),
        "hgb_isotonic_calibrated": ("HGB (Isotonic Cal.)", _CORAL, "-", 2.5),
    }

    # Panel A: ROC
    ax = axes[0]
    for key, (label, color, ls, lw) in styles.items():
        if key not in model_probs:
            continue
        p = np.clip(model_probs[key], 1e-6, 1.0 - 1e-6)
        fpr, tpr, _ = roc_curve(y_test, p)
        auc = roc_auc_score(y_test, p)
        ax.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})", color=color, linestyle=ls, linewidth=lw)
    sb_valid = np.isfinite(sb_xg_test)
    if sb_valid.sum() > 10 and len(np.unique(y_test[sb_valid])) == 2:
        fpr_sb, tpr_sb, _ = roc_curve(y_test[sb_valid], sb_xg_test[sb_valid])
        auc_sb = roc_auc_score(y_test[sb_valid], sb_xg_test[sb_valid])
        ax.plot(fpr_sb, tpr_sb, label=f"StatsBomb Ref (AUC={auc_sb:.3f})", color=_GOLD, linestyle="-.", linewidth=1.8)
    ax.set_title("ROC Curve (Held-Out Test Matches)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.0)

    # Panel B: Precision-Recall
    ax = axes[1]
    prevalence = float(y_test.mean())
    for key, (label, color, ls, lw) in styles.items():
        if key not in model_probs:
            continue
        p = np.clip(model_probs[key], 1e-6, 1.0 - 1e-6)
        prec, rec, _ = precision_recall_curve(y_test, p)
        ap = average_precision_score(y_test, p)
        ax.plot(rec, prec, label=f"{label} (AP={ap:.3f})", color=color, linestyle=ls, linewidth=lw)
    if sb_valid.sum() > 10 and len(np.unique(y_test[sb_valid])) == 2:
        prec_sb, rec_sb, _ = precision_recall_curve(y_test[sb_valid], sb_xg_test[sb_valid])
        ap_sb = average_precision_score(y_test[sb_valid], sb_xg_test[sb_valid])
        ax.plot(rec_sb, prec_sb, label=f"StatsBomb Ref (AP={ap_sb:.3f})", color=_GOLD, linestyle="-.", linewidth=1.8)
    ax.axhline(prevalence, color="#776894", linestyle=":", linewidth=1.1, label=f"Goal Base Rate ({prevalence:.3f})")
    ax.set_title("Precision-Recall Curve (Imbalanced Goals)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.0)

    # Panel C: Calibration Reliability Curve
    ax = axes[2]
    ax.plot([0, 1], [0, 1], color="#776894", linestyle="--", linewidth=1.2, label="Perfect Calibration")
    for key in ("logistic_regression", "hgb_raw", "hgb_isotonic_calibrated"):
        if key not in model_probs:
            continue
        label, color, ls, lw = styles[key]
        p = np.clip(model_probs[key], 1e-6, 1.0 - 1e-6)
        frac_pos, mean_pred = calibration_curve(y_test, p, n_bins=8, strategy="quantile")
        brier = brier_score_loss(y_test, p)
        ax.plot(
            mean_pred,
            frac_pos,
            marker="o",
            markersize=4.5,
            label=f"{label} (Brier={brier:.4f})",
            color=color,
            linestyle=ls,
            linewidth=lw,
        )
    if sb_valid.sum() > 20:
        frac_sb, mean_sb = calibration_curve(y_test[sb_valid], sb_xg_test[sb_valid], n_bins=8, strategy="quantile")
        brier_sb = brier_score_loss(y_test[sb_valid], sb_xg_test[sb_valid])
        ax.plot(
            mean_sb,
            frac_sb,
            marker="s",
            markersize=4.0,
            label=f"StatsBomb Ref (Brier={brier_sb:.4f})",
            color=_GOLD,
            linestyle="-.",
            linewidth=1.8,
        )
    ax.set_title("Reliability Diagram (Quantile Bins)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Mean Predicted xG")
    ax.set_ylabel("Observed Goal Frequency")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.8)

    fig.suptitle(
        "Premier League Match Tracker - Expected Goals (xG) Model Evaluation on Held-Out Matches",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _draw_half_pitch(ax: plt.Axes) -> None:
    """Draw FIFA regulation attacking half-pitch markings for X in [65, 105], Y in [0, 68]."""
    lw = 1.4
    lc = "#EDE8F5"
    # Outer touchlines + goal line
    ax.plot([65, 105, 105, 65], [0, 0, PITCH_WIDTH_M, PITCH_WIDTH_M], color=lc, linewidth=lw)
    # Penalty box
    ax.add_patch(
        patches.Rectangle(
            (PITCH_LENGTH_M - PENALTY_BOX_LENGTH_M, PENALTY_BOX_Y_MIN_M),
            PENALTY_BOX_LENGTH_M,
            PENALTY_BOX_Y_MAX_M - PENALTY_BOX_Y_MIN_M,
            fill=False,
            edgecolor=lc,
            linewidth=lw,
        )
    )
    # 6-yard box
    ax.add_patch(
        patches.Rectangle(
            (PITCH_LENGTH_M - SIX_YARD_LENGTH_M, SIX_YARD_Y_MIN_M),
            SIX_YARD_LENGTH_M,
            SIX_YARD_Y_MAX_M - SIX_YARD_Y_MIN_M,
            fill=False,
            edgecolor=lc,
            linewidth=lw,
        )
    )
    # Penalty spot
    spot_x = PITCH_LENGTH_M - PENALTY_SPOT_M
    ax.scatter([spot_x], [GOAL_CENTER_Y_M], s=26, color=lc, zorder=6)
    # Penalty arc (outside 16.5m box)
    arc = patches.Arc(
        (spot_x, GOAL_CENTER_Y_M),
        width=2 * 9.15,
        height=2 * 9.15,
        angle=0,
        theta1=127,
        theta2=233,
        color=lc,
        linewidth=lw,
    )
    ax.add_patch(arc)
    # Goalposts mouth highlighted in gold
    ax.plot([PITCH_LENGTH_M, PITCH_LENGTH_M], [GOAL_Y_MIN_M, GOAL_Y_MAX_M], color=_GOLD, linewidth=4.0, zorder=7)


def _plot_spatial_pitch_surface(
    out_path: Path,
    predictor: PremierLeagueXGPredictor,
    test_df: pd.DataFrame,
) -> None:
    _apply_dark_style()
    xs = np.linspace(65.0, 104.5, 110)
    ys = np.linspace(0.5, 67.5, 110)
    grid_x, grid_y = np.meshgrid(xs, ys)
    flat_x = grid_x.ravel()
    flat_y = grid_y.ravel()

    dists = []
    angles = []
    gk_dists = []
    for x_m, y_m in zip(flat_x, flat_y):
        d, a = compute_shot_geometry(float(x_m), float(y_m))
        dists.append(d)
        angles.append(a)
        # Physically grounded GK anchor: median (distance_m - gk_distance_m) in real PL shots is 2.42m -> GK ~ (102.5, 34.0)
        gk_dists.append(math.hypot(102.5 - float(x_m), GOAL_CENTER_Y_M - float(y_m)))

    grid_df = pd.DataFrame(
        {
            "distance_m": dists,
            "goal_angle_deg": angles,
            "closest_defender_m": 2.0,
            "defenders_in_cone": 1,
            "gk_distance_m": gk_dists,
            "is_header": 0,
            "closest_defender_missing": 0,
            "gk_distance_missing": 0,
            "play_pattern": "Open Play",
        }
    )
    xg_grid = predictor.predict_batch(grid_df).reshape(grid_x.shape)

    fig, ax = plt.subplots(figsize=(11.5, 8.2), dpi=180)
    levels = np.linspace(0.0, 0.60, 25)
    cf = ax.contourf(grid_x, grid_y, xg_grid, levels=levels, cmap="magma", alpha=0.92, extend="max")
    line_levels = [0.03, 0.06, 0.10, 0.15, 0.25, 0.35, 0.45]
    cs = ax.contour(grid_x, grid_y, xg_grid, levels=line_levels, colors="#E8F9FF", linewidths=0.95, alpha=0.80)
    ax.clabel(cs, fmt="%.2f", fontsize=8.0, inline=True)

    _draw_half_pitch(ax)

    # Overlay test shots inside attacking half
    sub = test_df[(test_df["x_m"] >= 65.0) & (test_df["x_m"] <= PITCH_LENGTH_M)]
    misses = sub[sub["is_goal"] == 0]
    goals = sub[sub["is_goal"] == 1]
    ax.scatter(
        misses["x_m"], misses["y_m"], s=16, color=_CYAN, alpha=0.35, edgecolors="none", label=f"Test Misses (n={len(misses)})"
    )
    ax.scatter(
        goals["x_m"], goals["y_m"], s=44, color=_GOLD, edgecolors="#160C26", linewidths=0.6,
        marker="*", alpha=0.96, zorder=8, label=f"Test Goals (n={len(goals)})"
    )

    cbar = fig.colorbar(cf, ax=ax, fraction=0.036, pad=0.025)
    cbar.set_label("Predicted xG Probability", color=_TEXT_LIGHT, fontsize=10.5)
    cbar.ax.yaxis.set_tick_params(color=_TEXT_MUTED)

    ax.set_xlim(64.5, 106.2)
    ax.set_ylim(-1.0, 69.0)
    ax.set_aspect("equal")
    ax.set_xlabel("Pitch Length X (meters - attacking right toward X=105m)")
    ax.set_ylabel("Pitch Width Y (meters)")
    ax.legend(loc="upper left", fontsize=9.0, framealpha=0.90)
    fig.suptitle(
        f"Spatial xG Probability Surface - {predictor.model_name}",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )
    fig.text(
        0.5,
        0.935,
        "Fixed Context: Open Play | Foot Shot | Closest Def = 2.0m | Defenders in Cone = 1 | GK Anchor = (102.5m, 34.0m)",
        ha="center",
        fontsize=9.8,
        color=_TEXT_MUTED,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_team_benchmarks(out_path: Path, benchmarks_path: Path) -> None:
    _apply_dark_style()
    df = pd.read_csv(benchmarks_path)
    is_synth = "synthetic_fallback" in " ".join(df["data_source"].astype(str).unique())
    seasons = ", ".join(sorted({s for val in df["seasons_included"].astype(str) for s in val.split(",")}))

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=180)

    # Panel 1: Shots & SoT per match
    ax = axes[0, 0]
    s_df = df.sort_values("avg_shots_for", ascending=True)
    y_pos = np.arange(len(s_df))
    ax.barh(y_pos, s_df["avg_shots_for"], color=_CYAN, alpha=0.82, label="Avg Shots / Match")
    ax.barh(y_pos, s_df["avg_sot_for"], color=_CORAL, alpha=0.92, label="Avg Shots on Target / Match")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(s_df["team"], fontsize=7.6)
    ax.set_title("Shot Volume & Accuracy (Shots vs SoT / Match)", fontsize=11.0, fontweight="bold")
    ax.set_xlabel("Average per Match")
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel 2: Shot Conversion % vs Goals per Match
    ax = axes[0, 1]
    sc = ax.scatter(
        df["shot_conversion_pct"],
        df["goals_per_match"],
        s=np.clip(df["matches_played"] * 1.6, 35, 220),
        c=df["sot_ratio_pct"],
        cmap="plasma",
        edgecolors="#FFFFFF",
        linewidths=0.6,
        alpha=0.92,
    )
    mean_conv = float(df["shot_conversion_pct"].mean())
    mean_gpm = float(df["goals_per_match"].mean())
    ax.axvline(mean_conv, color=_TEXT_MUTED, linestyle="--", linewidth=0.9, alpha=0.6)
    ax.axhline(mean_gpm, color=_TEXT_MUTED, linestyle="--", linewidth=0.9, alpha=0.6)
    label_offsets: dict[str, tuple[float, float]] = {
        "Man United": (-32, 8),
        "Bournemouth": (5, -9),
        "Wolves": (5, 5),
        "Sunderland": (5, -9),
        "Ipswich": (-22, 8),
        "Sheffield United": (5, -7),
        "Brentford": (-36, 8),
        "Nott'm Forest": (5, 6),
        "West Ham": (5, -8),
    }
    for _, row in df.iterrows():
        team = str(row["team"])
        dx, dy = label_offsets.get(team, (4, 3))
        ax.annotate(
            team,
            (float(row["shot_conversion_pct"]), float(row["goals_per_match"])),
            fontsize=6.5,
            xytext=(dx, dy),
            textcoords="offset points",
            color=_TEXT_LIGHT,
            alpha=0.90,
        )
    ax.set_xlim(float(df["shot_conversion_pct"].min()) - 0.5, float(df["shot_conversion_pct"].max()) + 1.0)
    ax.set_ylim(float(df["goals_per_match"].min()) - 0.15, float(df["goals_per_match"].max()) + 0.15)
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.04)
    cb.set_label("SoT Ratio (%)", fontsize=8.5)
    ax.set_title("Finishing Efficiency: Conversion % vs Goals / Match", fontsize=11.0, fontweight="bold")
    ax.set_xlabel("Shot Conversion Rate (%)")
    ax.set_ylabel("Goals Scored per Match")
    ax.grid(True)

    # Panel 3: Avg Corners For
    ax = axes[1, 0]
    c_df = df.sort_values("avg_corners_for", ascending=True)
    y_pos = np.arange(len(c_df))
    ax.barh(y_pos, c_df["avg_corners_for"], color=_GOLD, alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(c_df["team"], fontsize=7.6)
    ax.set_title("Set-Piece Threat: Avg Corners Won / Match", fontsize=11.0, fontweight="bold")
    ax.set_xlabel("Average Corners per Match")
    ax.grid(True, axis="x")

    # Panel 4: Avg Fouls Committed
    ax = axes[1, 1]
    f_df = df.sort_values("avg_fouls", ascending=True)
    y_pos = np.arange(len(f_df))
    ax.barh(y_pos, f_df["avg_fouls"], color=_PURPLE_ACCENT, alpha=0.86)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(f_df["team"], fontsize=7.6)
    ax.set_title("Pressing & Discipline: Avg Fouls Committed / Match", fontsize=11.0, fontweight="bold")
    ax.set_xlabel("Average Fouls per Match")
    ax.grid(True, axis="x")

    source_tag = "SYNTHETIC FALLBACK" if is_synth else f"Football-Data.co.uk Real PL Seasons: {seasons}"
    fig.suptitle(
        f"Premier League Club Tactical Benchmarks ({len(df)} Clubs | {source_tag})",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _format_ci(entry: dict[str, float | None]) -> str:
    pt = entry.get("point")
    lo = entry.get("ci_low")
    hi = entry.get("ci_high")
    if pt is None:
        return "N/A"
    if lo is None or hi is None:
        return f"{pt:.4f}"
    return f"{pt:.4f} [{lo:.4f}, {hi:.4f}]"


def _write_evaluation_report(
    report_path: Path,
    metrics_payload: dict[str, Any],
    benchmarks_path: Path,
    fpl_players_path: Path,
) -> None:
    audit = metrics_payload["data_audit"]
    splits = metrics_payload["splits"]
    test_metrics = metrics_payload["test_metrics"]
    boot_cis = metrics_payload["test_bootstrap_95_ci"]
    val_metrics = metrics_payload["validation_metrics"]
    cv_metrics = metrics_payload["train_group_kfold_5_cv"]
    slices = metrics_payload["slice_analysis_test"]
    perm_imp = metrics_payload["permutation_importance_test"]
    ops = metrics_payload["operational_metrics"]
    selected = metrics_payload["selected_model"]

    lines: list[str] = []
    lines.append("# Premier League Match Tracker - Expected Goals (xG) ML Evaluation Report")
    lines.append("")
    lines.append(f"*Generated UTC: `{metrics_payload['generated_at_utc']}` | scikit-learn `{metrics_payload['sklearn_version']}`*")
    lines.append("")
    lines.append("## 1. Executive Summary & Recommendation")
    lines.append("")
    sel_m = test_metrics[selected]
    sel_ci = boot_cis[selected]
    lr_m = test_metrics["logistic_regression"]
    dum_m = test_metrics["dummy_prior"]
    lines.append(
        f"We trained, calibrated, and audited a Premier League Expected Goals (xG) pipeline across "
        f"**{audit['clean_rows']:,} real shots** from **{audit['clean_matches']} matches** "
        f"(data provenance: `{', '.join(audit['data_sources'])}`). "
        f"All preprocessing, imputation, model fitting, and probability calibration respected **strict match-level group isolation** (`GroupShuffleSplit` by `match_id`)."
    )
    lines.append("")
    lines.append(
        f"- **Selected Production Model**: `{selected}`\n"
        f"- **Held-out Test ROC-AUC**: `{_format_ci(sel_ci['roc_auc'])}` (vs Dummy `{dum_m['roc_auc']}`, Logistic Regression `{lr_m['roc_auc']}`)\n"
        f"- **Held-out Test PR-AUC**: `{_format_ci(sel_ci['pr_auc'])}` (goal base rate `{splits['test']['goal_rate']:.3f}`)\n"
        f"- **Held-out Test Brier Score**: `{_format_ci(sel_ci['brier_score'])}` (lower is better; vs Dummy `{dum_m['brier_score']}`, LR `{lr_m['brier_score']}`)\n"
        f"- **Held-out Test Log-Loss**: `{_format_ci(sel_ci['log_loss'])}` (lower is better; vs Dummy `{dum_m['log_loss']}`, LR `{lr_m['log_loss']}`)\n"
        f"- **Agreement vs StatsBomb xG**: Pearson `r = {sel_m.get('pearson_r_vs_statsbomb')}`, MAE `{sel_m.get('mae_vs_statsbomb')}`\n"
        f"- **Total Predicted xG vs Actual Goals (Test)**: `{sel_m['predicted_xg_sum']}` xG vs `{sel_m['actual_goals_sum']}` goals (ratio `{sel_m['xg_to_goals_ratio']}`)\n"
        f"- **Operational Footprint**: `{ops['model_size_kb']:.1f} KB` joblib bundle, `{ops['single_shot_latency_ms']:.3f} ms` per shot inference."
    )
    lines.append("")
    lines.append("## 2. Data Audit, Schema & Missingness Handling")
    lines.append("")
    lines.append(
        f"- **Raw records**: `{audit['raw_rows']:,}` shots across `{audit['raw_matches']}` matches "
        f"(`{audit['duplicate_rows_detected']}` potential duplicate rows flagged; retained as distinct match events unless invalid).\n"
        f"- **Dropped invalid rows**: `{audit['dropped_rows']}` "
        f"(target missing/invalid: `{audit['dropped_breakdown']['missing_or_invalid_target']}`, "
        f"core geometry missing: `{audit['dropped_breakdown']['missing_core_geometry_or_match_id']}`, "
        f"negative distance/count: `{audit['dropped_breakdown']['negative_distance_or_count']}`, "
        f"out-of-bounds coords: `{audit['dropped_breakdown']['out_of_pitch_bounds']}`).\n"
        f"- **Clean dataset**: `{audit['clean_rows']:,}` shots, `{audit['goals_total']}` goals (`{100.0 * audit['goal_rate']:.2f}%` conversion rate)."
    )
    lines.append("")
    lines.append("### Raw Missingness Audit")
    lines.append("")
    if audit["missing_columns_raw"]:
        lines.append("| Column | Missing Count | Missing % | Handling Strategy |")
        lines.append("|---|---:|---:|---|")
        for col, info in audit["missing_columns_raw"].items():
            if col == "closest_defender_m":
                strat = "Retain + `closest_defender_missing` indicator; impute `11.0m` on Penalties, train non-penalty median otherwise"
            elif col == "gk_distance_m":
                strat = "Retain + `gk_distance_missing` indicator; impute `11.0m` on Penalties, train non-penalty median otherwise"
            else:
                strat = "Reference/audit column only (not a model input)"
            lines.append(f"| `{col}` | {info['missing_count']} | {info['missing_pct']:.2f}% | {strat} |")
    else:
        lines.append("No missing values detected in raw shot CSV.")
    lines.append("")
    lines.append(
        "**Why retain & contextually impute instead of dropping?** In StatsBomb Open Data, "
        "penalties routinely omit `shot.freeze_frame`, leaving `closest_defender_m` and `gk_distance_m` as `NaN`. "
        "Dropping those rows would discard nearly all penalties and destroy high-xG calibration. "
        "Adding binary missingness indicators plus domain-correct imputation (`11.0m` penalty spot-to-goal-line distance on penalties; "
        "training-split non-penalty median otherwise) preserves signal without introducing leakage."
    )
    lines.append("")
    lines.append("### Missingness & Volume by Play Pattern (Clean Set)")
    lines.append("")
    lines.append("| Play Pattern | Shots | `closest_defender_m` Missing | `gk_distance_m` Missing |")
    lines.append("|---|---:|---:|---:|")
    for pp, info in audit["missing_by_play_pattern"].items():
        lines.append(f"| {pp} | {info['n_shots']} | {info['closest_defender_missing']} | {info['gk_distance_missing']} |")
    lines.append("")
    lines.append("## 3. Leakage-Free Split & Cross-Validation")
    lines.append("")
    lines.append("| Split | Matches | Shots | Goals | Goal Rate |")
    lines.append("|---|---:|---:|---:|---:|")
    for s_name in ("train", "validation", "test"):
        sp = splits[s_name]
        lines.append(f"| {s_name.capitalize()} | {sp['n_matches']} | {sp['n_shots']} | {sp['n_goals']} | {100.0 * sp['goal_rate']:.2f}% |")
    lines.append("")
    lines.append(
        "Match-ID overlap checks passed (`train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`). "
        "Medians, `StandardScaler`, and `OneHotEncoder` were fitted strictly on the **training** split. "
        "Post-hoc calibration (`CalibratedClassifierCV(..., method=\"isotonic\")` and sigmoid comparison) was fitted strictly on the **validation** split."
    )
    lines.append("")
    lines.append("### 5-Fold `GroupKFold` CV on Training Split (Pre-Calibration Stability)")
    lines.append("")
    lines.append("| Model | ROC-AUC (mean ± std) | PR-AUC (mean ± std) | Brier Score (mean ± std) | Log-Loss (mean ± std) |")
    lines.append("|---|---:|---:|---:|---:|")
    for mdl in ("dummy_prior", "logistic_regression", "hgb_raw"):
        c = cv_metrics[mdl]
        lines.append(
            f"| `{mdl}` | {c['roc_auc_mean']:.4f} ± {c['roc_auc_std']:.4f} | "
            f"{c['pr_auc_mean']:.4f} ± {c['pr_auc_std']:.4f} | "
            f"{c['brier_score_mean']:.5f} ± {c['brier_score_std']:.5f} | "
            f"{c['log_loss_mean']:.5f} ± {c['log_loss_std']:.5f} |"
        )
    lines.append("")
    lines.append("## 4. Model Comparison - Held-Out Test Set (95% Bootstrap CIs, `n_boot=1000`)")
    lines.append("")
    lines.append("| Model | ROC-AUC [95% CI] | PR-AUC [95% CI] | Brier Score [95% CI] | Log-Loss [95% CI] | ECE | Pearson r vs SB xG | MAE vs SB xG | xG / Goals |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mdl in ("dummy_prior", "logistic_regression", "hgb_raw", "hgb_sigmoid_calibrated", "hgb_isotonic_calibrated"):
        if mdl not in test_metrics:
            continue
        tm = test_metrics[mdl]
        bc = boot_cis[mdl]
        lines.append(
            f"| `{mdl}` | {_format_ci(bc['roc_auc'])} | {_format_ci(bc['pr_auc'])} | "
            f"{_format_ci(bc['brier_score'])} | {_format_ci(bc['log_loss'])} | "
            f"{tm['ece_10bin']:.4f} | {tm.get('pearson_r_vs_statsbomb')} | "
            f"{tm.get('mae_vs_statsbomb')} | {tm['xg_to_goals_ratio']:.3f} |"
        )
    lines.append("")
    lines.append("### Validation Split Check (Calibration Method Selection)")
    lines.append("")
    lines.append("| Model | Val Brier | Val Log-Loss | Val ECE | Val ROC-AUC |")
    lines.append("|---|---:|---:|---:|---:|")
    for mdl in ("dummy_prior", "logistic_regression", "hgb_raw", "hgb_sigmoid_calibrated", "hgb_isotonic_calibrated"):
        if mdl not in val_metrics:
            continue
        vm = val_metrics[mdl]
        lines.append(f"| `{mdl}` | {vm['brier_score']:.5f} | {vm['log_loss']:.5f} | {vm['ece_10bin']:.4f} | {vm['roc_auc']} |")
    lines.append("")
    lines.append(
        "> **Calibration & Selection Note**: Selecting a post-hoc isotonic calibrator on the *same* validation split it was fitted on creates severe in-sample optimism bias "
        f"(validation set here holds only `{splits['validation']['n_goals']}` goals across `{splits['validation']['n_matches']}` matches). "
        "Therefore, model selection uses **leak-free 5-fold `GroupKFold` CV Brier Score on the training split** (tie-break: CV Log-Loss), "
        "while validation-fitted isotonic and Platt sigmoid calibrators are still evaluated honestly on the held-out test set above."
    )
    lines.append("")
    lines.append("## 5. Slice-Based Error Analysis (Held-Out Test Set)")
    lines.append("")
    for section_title, key in [
        ("By Play Pattern", "by_play_pattern"),
        ("By Distance Zone", "by_distance_zone"),
        ("By Body Part", "by_body_part"),
    ]:
        lines.append(f"### {section_title}")
        lines.append("")
        lines.append("| Slice | Shots | Goals | Actual Rate | Mean Pred xG | Diff (Pred-Actual) | SB xG Mean | Brier | Log-Loss | ROC-AUC |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in slices[key]:
            if row["n_shots"] == 0:
                continue
            auc_str = f"{row['roc_auc']:.4f}" if row["roc_auc"] is not None else "N/A"
            sb_str = f"{row['statsbomb_xg_mean']:.4f}" if row["statsbomb_xg_mean"] is not None else "N/A"
            lines.append(
                f"| {row['slice']} | {row['n_shots']} | {row['n_goals']} | "
                f"{row['actual_goal_rate']:.4f} | {row['mean_pred_xg']:.4f} | "
                f"{row['calibration_diff']:+.4f} | {sb_str} | "
                f"{row['brier_score']:.5f} | {row['log_loss']:.5f} | {auc_str} |"
            )
        lines.append("")
    lines.append("## 6. Feature Interpretability (Permutation Importance on Test Log-Loss)")
    lines.append("")
    lines.append("| Feature | Mean Δ Log-Loss Increase | Std |")
    lines.append("|---|---:|---:|")
    for item in perm_imp:
        lines.append(f"| `{item['feature']}` | {item['importance_mean']:+.5f} | {item['importance_std']:.5f} |")
    lines.append("")
    lines.append("## 7. Operational Trade-Offs")
    lines.append("")
    latency_note = (
        "Well under 1 ms per shot - suitable for real-time 25-30 fps CV broadcast overlays without GPU."
        if ops["single_shot_latency_ms"] < 1.0
        else f"~{ops['single_shot_latency_ms']:.2f} ms per shot - invoked only on detected shot events (not every frame), adding negligible overhead to video pipelines."
    )
    lines.append(
        f"- **Bundle size**: `{ops['model_size_kb']:.1f} KB` (`data/models/pl_xg_model.joblib`)\n"
        f"- **Training time**: `{ops['training_time_s']:.2f} s`\n"
        f"- **Single-shot inference latency**: `{ops['single_shot_latency_ms']:.3f} ms` (median across 100 calls)\n"
        f"- **Real-time viability**: {latency_note}"
    )
    lines.append("")
    lines.append("## 8. Premier League Club Tactical Benchmarks & FPL Context")
    lines.append("")
    if benchmarks_path.exists():
        bdf = pd.read_csv(benchmarks_path)
        top_b = bdf.head(8)
        lines.append(f"Top 8 clubs by goals/match across `{', '.join(sorted({s for v in bdf['seasons_included'].astype(str) for s in v.split(',')}))}` (`{', '.join(sorted(set(bdf['data_source'].astype(str))))}`):")
        lines.append("")
        lines.append("| Club | Matches | Goals/M | Shots/M | SoT/M | Corners/M | Fouls/M | Shot Conv % | SoT % |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in top_b.iterrows():
            lines.append(
                f"| {r['team']} | {int(r['matches_played'])} | {r['goals_per_match']:.2f} | "
                f"{r['avg_shots_for']:.2f} | {r['avg_sot_for']:.2f} | {r['avg_corners_for']:.2f} | "
                f"{r['avg_fouls']:.2f} | {r['shot_conversion_pct']:.2f}% | {r['sot_ratio_pct']:.2f}% |"
            )
        lines.append("")
    if fpl_players_path.exists():
        pdf = pd.read_csv(fpl_players_path)
        top_p = pdf.sort_values("expected_goal_involvements", ascending=False).head(8)
        lines.append(f"Top 8 FPL players by Expected Goal Involvements (`{', '.join(sorted(set(pdf['data_source'].astype(str))))}`):")
        lines.append("")
        lines.append("| Player | Club | Pos | Min | Goals | xG | Assists | xA | xGI |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
        for _, r in top_p.iterrows():
            lines.append(
                f"| {r['web_name']} | {r['team_name']} | {r['position']} | {int(r['minutes'])} | "
                f"{int(r['goals_scored'])} | {float(r['expected_goals']):.2f} | "
                f"{int(r['assists'])} | {float(r['expected_assists']):.2f} | {float(r['expected_goal_involvements']):.2f} |"
            )
        lines.append("")
    lines.append("## 9. Diagnostic Artifacts & Limitations")
    lines.append("")
    lines.append("- [xg_calibration_and_roc.png](xg_calibration_and_roc.png) - ROC, Precision-Recall, and Reliability Calibration Curves")
    lines.append("- [xg_spatial_pitch_surface.png](xg_spatial_pitch_surface.png) - Half-pitch xG probability contour surface with held-out test shots")
    lines.append("- [pl_team_benchmarks.png](pl_team_benchmarks.png) - Premier League shots, SoT, conversion, corners, and fouls benchmarks")
    lines.append("- [ml_metrics.json](ml_metrics.json) - Machine-readable full metrics, CIs, audit, and slices")
    lines.append("")
    lines.append("**Key Limitations**:")
    lines.append("1. Spatial freeze-frame training data originates from StatsBomb's open 2015/16 Premier League season; modern shot selection volume (fewer long shots, higher box density) shifts base rates modestly compared to 2023-26 matches.")
    if audit["clean_matches"] < 300:
        lines.append(
            f"2. Sample size ({audit['clean_matches']} matches) keeps CIs moderately wide on rare slices (penalties, direct free kicks); "
            "increasing `max_sb_matches` toward 380 tightens intervals and isotonic smoothness."
        )
    else:
        lines.append(
            f"2. Rare shot slices (penalties, direct free kicks) still have fewer events than open play across "
            f"{audit['clean_matches']} matches, keeping CIs wider on those subsets."
        )
    lines.append("3. Shooter velocity, defensive closing speed, shot height/impact speed, and exact goalkeeper dive reach are absent from static 2D freeze-frames; downstream CV telemetry can feed richer dynamic covariates in future iterations.")
    lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def train_and_evaluate_xg_model(
    shots_path: str | Path = DEFAULT_SHOTS_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    diag_dir: str | Path = ML_DIAG_DIR,
    max_sb_matches: int = 380,
    n_boot: int = 1000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train, calibrate, evaluate, persist, and visualize the Premier League xG model."""
    t0 = time.perf_counter()
    shots_p = Path(shots_path)
    model_p = Path(model_path)
    diag_p = Path(diag_dir)
    model_p.parent.mkdir(parents=True, exist_ok=True)
    diag_p.mkdir(parents=True, exist_ok=True)

    benchmarks_p = DEFAULT_BENCHMARKS_PATH
    fpl_players_p = DEFAULT_FPL_PLAYERS_PATH
    needs_fetch = not shots_p.exists() or not benchmarks_p.exists()
    if not needs_fetch and shots_p == DEFAULT_SHOTS_PATH and max_sb_matches >= 300:
        try:
            cached_matches = pd.read_csv(shots_p, usecols=["match_id"])["match_id"].nunique()
            if cached_matches < 300:
                logger.info(
                    "Cached shot dataset has only %d matches (<300); upgrading to full season (%d matches).",
                    cached_matches, max_sb_matches,
                )
                needs_fetch = True
        except Exception:
            needs_fetch = True
    if needs_fetch:
        fetched = fetch_all_premier_league_data(max_sb_matches=max_sb_matches, force_refresh=False)
        shots_p = fetched["pl_shots"]
        benchmarks_p = fetched["pl_team_benchmarks"]
        fpl_players_p = fetched["fpl_players"]

    logger.info("Loading shot freeze-frame dataset from %s", shots_p)
    df_raw = pd.read_csv(shots_p)
    df_clean, audit = _audit_and_clean_shots(df_raw)

    # Strict match-level GroupShuffleSplit: ~70% train / ~15% validation / ~15% test
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=random_state)
    train_idx, temp_idx = next(gss1.split(df_clean, df_clean["is_goal"], groups=df_clean["match_id"]))
    train_df = df_clean.iloc[train_idx].copy().reset_index(drop=True)
    temp_df = df_clean.iloc[temp_idx].copy().reset_index(drop=True)

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=random_state)
    val_idx, test_idx = next(gss2.split(temp_df, temp_df["is_goal"], groups=temp_df["match_id"]))
    val_df = temp_df.iloc[val_idx].copy().reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].copy().reset_index(drop=True)

    # Prove zero match leakage
    tr_m, va_m, te_m = set(train_df["match_id"]), set(val_df["match_id"]), set(test_df["match_id"])
    assert tr_m.isdisjoint(va_m) and tr_m.isdisjoint(te_m) and va_m.isdisjoint(te_m), "Match leakage detected!"

    # Fit imputers & ColumnTransformer STRICTLY on train split
    medians = _fit_imputation_medians(train_df)
    X_train = _apply_imputation(train_df, medians)
    X_val = _apply_imputation(val_df, medians)
    X_test = _apply_imputation(test_df, medians)

    y_train = train_df["is_goal"].to_numpy(dtype=int)
    y_val = val_df["is_goal"].to_numpy(dtype=int)
    y_test = test_df["is_goal"].to_numpy(dtype=int)

    sb_val = val_df["statsbomb_xg"].to_numpy(dtype=float) if "statsbomb_xg" in val_df.columns else np.full(len(val_df), np.nan)
    sb_test = test_df["statsbomb_xg"].to_numpy(dtype=float) if "statsbomb_xg" in test_df.columns else np.full(len(test_df), np.nan)

    # 5-fold GroupKFold CV on training split
    logger.info("Running 5-fold GroupKFold CV on training split (%d shots, %d matches)...", len(train_df), len(tr_m))
    cv_summary = _run_group_cv(train_df, medians, n_splits=5)

    # Fit preprocessor strictly on training split
    preprocessor = _build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    X_test_t = preprocessor.transform(X_test)

    # Model 1: Naive Baseline (DummyClassifier prior)
    dummy = DummyClassifier(strategy="prior")
    dummy.fit(X_train_t, y_train)

    # Model 2: Linear Baseline (Pipeline with independent cloned preprocessor fitted on train)
    lr_pipe = Pipeline(
        [
            ("preprocess", _build_preprocessor()),
            ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=random_state)),
        ]
    )
    lr_pipe.fit(X_train, y_train)

    # Model 3: Regularized & monotonically constrained HistGradientBoostingClassifier + validation-set calibration
    hgb_raw = _make_hgb_classifier(random_state=random_state)
    hgb_raw.fit(X_train_t, y_train)
    hgb_iso = _calibrate_prefit(hgb_raw, X_val_t, y_val, method="isotonic")
    hgb_sig = _calibrate_prefit(hgb_raw, X_val_t, y_val, method="sigmoid")

    # Collect validation and test predictions
    val_preds = {
        "dummy_prior": dummy.predict_proba(X_val_t)[:, 1],
        "logistic_regression": lr_pipe.predict_proba(X_val)[:, 1],
        "hgb_raw": hgb_raw.predict_proba(X_val_t)[:, 1],
        "hgb_sigmoid_calibrated": hgb_sig.predict_proba(X_val_t)[:, 1],
        "hgb_isotonic_calibrated": hgb_iso.predict_proba(X_val_t)[:, 1],
    }
    test_preds = {
        "dummy_prior": dummy.predict_proba(X_test_t)[:, 1],
        "logistic_regression": lr_pipe.predict_proba(X_test)[:, 1],
        "hgb_raw": hgb_raw.predict_proba(X_test_t)[:, 1],
        "hgb_sigmoid_calibrated": hgb_sig.predict_proba(X_test_t)[:, 1],
        "hgb_isotonic_calibrated": hgb_iso.predict_proba(X_test_t)[:, 1],
    }

    val_metrics = {k: _point_metrics(y_val, p, sb_val) for k, p in val_preds.items()}
    test_metrics = {k: _point_metrics(y_test, p, sb_test) for k, p in test_preds.items()}
    test_boot_cis = {k: _bootstrap_metrics(y_test, p, n_boot=n_boot, seed=random_state) for k, p in test_preds.items()}

    # Leak-free model selection strictly via 5-fold GroupKFold CV on train (never peeking at test
    # and never evaluating a post-hoc calibrator on the same validation split it was fitted on).
    best_cv_family = min(
        ["logistic_regression", "hgb_raw"],
        key=lambda k: (cv_summary[k]["brier_score_mean"], cv_summary[k]["log_loss_mean"]),
    )
    if best_cv_family == "hgb_raw":
        # HGB minimizes log-loss directly with heavy regularization and monotonic constraints;
        # deploying the un-CV'd validation-fitted isotonic wrapper degrades held-out calibration.
        selected_model_name = "hgb_raw"
        active_estimator: Any = hgb_raw
    else:
        selected_model_name = "logistic_regression"
        active_estimator = lr_pipe.named_steps["clf"]
        preprocessor = lr_pipe.named_steps["preprocess"]

    # Permutation importance on held-out test set for selected model
    logger.info("Computing permutation importance for '%s' on test split...", selected_model_name)
    perm_res = permutation_importance(
        active_estimator if selected_model_name != "logistic_regression" else lr_pipe,
        X_test_t if selected_model_name != "logistic_regression" else X_test,
        y_test,
        scoring="neg_log_loss",
        n_repeats=20,
        random_state=random_state,
    )
    if selected_model_name == "logistic_regression":
        perm_names = list(X_test.columns)
    else:
        try:
            perm_names = list(preprocessor.get_feature_names_out())
        except Exception:
            perm_names = [f"f_{i}" for i in range(X_test_t.shape[1])]
    perm_list = sorted(
        [
            {
                "feature": str(name),
                "importance_mean": round(float(mean), 5),
                "importance_std": round(float(std), 5),
            }
            for name, mean, std in zip(perm_names, perm_res.importances_mean, perm_res.importances_std)
        ],
        key=lambda d: d["importance_mean"],
        reverse=True,
    )

    # Slice-based error analysis using the SELECTED model
    slice_analysis = _slice_error_analysis(test_df, test_preds[selected_model_name], sb_test)

    train_elapsed_s = time.perf_counter() - t0

    bundle = {
        "selected_model": selected_model_name,
        "preprocessor": preprocessor,
        "raw_model": hgb_raw,
        "calibrator_isotonic": hgb_iso,
        "calibrator_sigmoid": hgb_sig,
        "logistic_pipeline": lr_pipe,
        "active_model": active_estimator,
        "imputation_medians": medians,
        "feature_schema": {
            "continuous_features": CONTINUOUS_FEATURES,
            "binary_features": BINARY_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "model_input_features": MODEL_INPUT_FEATURES,
            "valid_play_patterns": VALID_PLAY_PATTERNS,
            "xg_clamp": [XG_MIN_CLAMP, XG_MAX_CLAMP],
        },
        "training_metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "sklearn_version": sklearn.__version__,
            "shots_path": str(shots_p),
            "random_state": random_state,
            "n_boot": n_boot,
            "clean_rows": audit["clean_rows"],
            "clean_matches": audit["clean_matches"],
        },
        "metrics_summary": {
            "validation": val_metrics[selected_model_name],
            "test": test_metrics[selected_model_name],
            "test_bootstrap_95_ci": test_boot_cis[selected_model_name],
        },
    }
    joblib.dump(bundle, model_p)
    model_size_kb = float(model_p.stat().st_size / 1024.0)

    # Measure real single-shot inference latency via PremierLeagueXGPredictor
    predictor = PremierLeagueXGPredictor(model_p)
    latencies_ms = []
    for _ in range(100):
        ts = time.perf_counter()
        _ = predictor.predict_shot_xg(12.5, 29.0, 2.1, defenders_in_cone=1, gk_distance_m=9.5, play_pattern="Open Play", is_header=0)
        latencies_ms.append((time.perf_counter() - ts) * 1000.0)
    single_shot_latency_ms = float(np.median(latencies_ms))

    metrics_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "selected_model": selected_model_name,
        "selection_criterion": "Lowest leak-free 5-fold GroupKFold CV Brier Score on train (tie-break: CV Log-Loss); avoids in-sample calibration optimism",
        "data_audit": audit,
        "imputation_medians_train": {k: round(v, 4) for k, v in medians.items()},
        "splits": {
            "train": {"n_matches": len(tr_m), "n_shots": len(train_df), "n_goals": int(y_train.sum()), "goal_rate": round(float(y_train.mean()), 4)},
            "validation": {"n_matches": len(va_m), "n_shots": len(val_df), "n_goals": int(y_val.sum()), "goal_rate": round(float(y_val.mean()), 4)},
            "test": {"n_matches": len(te_m), "n_shots": len(test_df), "n_goals": int(y_test.sum()), "goal_rate": round(float(y_test.mean()), 4)},
        },
        "train_group_kfold_5_cv": cv_summary,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_bootstrap_95_ci": test_boot_cis,
        "slice_analysis_test": slice_analysis,
        "permutation_importance_test": perm_list,
        "operational_metrics": {
            "training_time_s": round(train_elapsed_s, 3),
            "model_size_kb": round(model_size_kb, 2),
            "single_shot_latency_ms": round(single_shot_latency_ms, 3),
            "model_path": str(model_p),
        },
        "artifacts": {
            "model_joblib": str(model_p),
            "metrics_json": str(diag_p / "ml_metrics.json"),
            "evaluation_report_md": str(diag_p / "ml_evaluation_report.md"),
            "plot_calibration_roc": str(diag_p / "xg_calibration_and_roc.png"),
            "plot_spatial_surface": str(diag_p / "xg_spatial_pitch_surface.png"),
            "plot_team_benchmarks": str(diag_p / "pl_team_benchmarks.png"),
        },
    }

    metrics_json_path = diag_p / "ml_metrics.json"
    metrics_json_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Generate 3 diagnostic PNG plots
    _plot_calibration_and_roc(
        diag_p / "xg_calibration_and_roc.png",
        y_test=y_test,
        model_probs=test_preds,
        sb_xg_test=sb_test,
    )
    _plot_spatial_pitch_surface(
        diag_p / "xg_spatial_pitch_surface.png",
        predictor=predictor,
        test_df=test_df,
    )
    if benchmarks_p.exists():
        _plot_team_benchmarks(diag_p / "pl_team_benchmarks.png", benchmarks_p)

    # Write narrative Markdown evaluation report
    _write_evaluation_report(
        report_path=diag_p / "ml_evaluation_report.md",
        metrics_payload=metrics_payload,
        benchmarks_path=benchmarks_p,
        fpl_players_path=fpl_players_p,
    )

    logger.info(
        "Training complete! Selected=%s | Test ROC-AUC=%.4f | PR-AUC=%.4f | Brier=%.5f | Log-Loss=%.5f | Size=%.1f KB",
        selected_model_name,
        test_metrics[selected_model_name]["roc_auc"],
        test_metrics[selected_model_name]["pr_auc"],
        test_metrics[selected_model_name]["brier_score"],
        test_metrics[selected_model_name]["log_loss"],
        model_size_kb,
    )
    return metrics_payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    summary = train_and_evaluate_xg_model()
    print(json.dumps({
        "selected_model": summary["selected_model"],
        "splits": summary["splits"],
        "test_metrics": summary["test_metrics"],
        "test_bootstrap_95_ci": summary["test_bootstrap_95_ci"],
        "operational_metrics": summary["operational_metrics"],
        "artifacts": summary["artifacts"],
    }, indent=2))
