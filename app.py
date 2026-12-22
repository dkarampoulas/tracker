"""Premier League Match Tracker: interactive Streamlit analytics application.

Launch:
    .\.venv\Scripts\streamlit.exe run app.py
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.spatial import ConvexHull

from src.config import (
    GOAL_CENTER_Y_M,
    GOAL_Y_MAX_M,
    GOAL_Y_MIN_M,
    ML_DIAG_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    PENALTY_BOX_LENGTH_M,
    PENALTY_BOX_Y_MAX_M,
    PENALTY_BOX_Y_MIN_M,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    PL_DATA_DIR,
    PROJECT_ROOT,
    SIX_YARD_LENGTH_M,
    SIX_YARD_Y_MAX_M,
    SIX_YARD_Y_MIN_M,
)
from src.data_ml.xg_model import PremierLeagueXGPredictor
from src.rendering.video_pipeline import MatchVideoAnalyzer
from src.tactics.shot_replay_analyzer import compute_goal_angle_deg

# Page setup and dark-mode broadcast theme
st.set_page_config(
    page_title="Premier League Match Tracker",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #230733 0%, #0d0816 55%, #07050c 100%);
        color: #f3f0fa;
    }
    .pv-hero {
        background: linear-gradient(110deg, #37003c 0%, #1d092b 60%, #0b2435 100%);
        border: 1px solid rgba(0, 229, 255, 0.32);
        border-radius: 14px;
        padding: 18px 24px;
        margin-bottom: 18px;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
    }
    .pv-hero h1 {
        margin: 0;
        font-size: 1.85rem;
        letter-spacing: 0.4px;
        color: #ffffff;
    }
    .pv-hero p {
        margin: 6px 0 0 0;
        color: #c9bfe0;
        font-size: 0.96rem;
    }
    .pv-card {
        background: rgba(25, 14, 41, 0.85);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .pv-alert {
        background: rgba(120, 18, 36, 0.55);
        border-left: 4px solid #ff3366;
        border-radius: 6px;
        padding: 10px 14px;
        margin: 6px 0;
    }
    .pv-ok {
        background: rgba(14, 92, 52, 0.45);
        border-left: 4px solid #3cff78;
        border-radius: 6px;
        padding: 10px 14px;
        margin: 6px 0;
    }
    div[data-testid="stMetric"] {
        background: rgba(27, 13, 44, 0.88);
        border: 1px solid rgba(0, 229, 255, 0.22);
        border-radius: 10px;
        padding: 10px 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# Helper functions
def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _count_file_lines(path: Path) -> int:
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _draw_pitch_ax(ax: plt.Axes, half_right_only: bool = False) -> None:
    """Draw a dark-mode FIFA 105x68m pitch on a matplotlib Axes."""
    ax.set_facecolor("#0f2b1d")
    line_c = "#8ee0b0"
    lw = 1.2

    x0 = 52.5 if half_right_only else 0.0
    stripe_w = 5.25
    for i in range(20):
        sx = i * stripe_w
        if sx + stripe_w < x0:
            continue
        c = "#133624" if i % 2 == 0 else "#0f2c1e"
        ax.add_patch(patches.Rectangle((sx, 0), stripe_w, PITCH_WIDTH_M, color=c, zorder=0))

    ax.plot(
        [x0, PITCH_LENGTH_M, PITCH_LENGTH_M, x0, x0],
        [0, 0, PITCH_WIDTH_M, PITCH_WIDTH_M, 0],
        color=line_c,
        lw=lw,
    )
    if not half_right_only:
        ax.plot([52.5, 52.5], [0, PITCH_WIDTH_M], color=line_c, lw=lw)
        ax.add_patch(patches.Circle((52.5, 34.0), 9.15, fill=False, edgecolor=line_c, lw=lw))
        ax.scatter([52.5], [34.0], color=line_c, s=16)

        ax.add_patch(
            patches.Rectangle(
                (0, PENALTY_BOX_Y_MIN_M),
                PENALTY_BOX_LENGTH_M,
                PENALTY_BOX_Y_MAX_M - PENALTY_BOX_Y_MIN_M,
                fill=False,
                edgecolor=line_c,
                lw=lw,
            )
        )
        ax.add_patch(
            patches.Rectangle(
                (0, SIX_YARD_Y_MIN_M),
                SIX_YARD_LENGTH_M,
                SIX_YARD_Y_MAX_M - SIX_YARD_Y_MIN_M,
                fill=False,
                edgecolor=line_c,
                lw=lw,
            )
        )
        ax.plot([0, 0], [GOAL_Y_MIN_M, GOAL_Y_MAX_M], color="#ffd166", lw=3.5)

    rx = PITCH_LENGTH_M - PENALTY_BOX_LENGTH_M
    ax.add_patch(
        patches.Rectangle(
            (rx, PENALTY_BOX_Y_MIN_M),
            PENALTY_BOX_LENGTH_M,
            PENALTY_BOX_Y_MAX_M - PENALTY_BOX_Y_MIN_M,
            fill=False,
            edgecolor=line_c,
            lw=lw,
        )
    )
    ax.add_patch(
        patches.Rectangle(
            (PITCH_LENGTH_M - SIX_YARD_LENGTH_M, SIX_YARD_Y_MIN_M),
            SIX_YARD_LENGTH_M,
            SIX_YARD_Y_MAX_M - SIX_YARD_Y_MIN_M,
            fill=False,
            edgecolor=line_c,
            lw=lw,
        )
    )
    ax.scatter([94.0], [34.0], color=line_c, s=16)
    ax.plot([PITCH_LENGTH_M, PITCH_LENGTH_M], [GOAL_Y_MIN_M, GOAL_Y_MAX_M], color="#ffd166", lw=3.5)

    ax.set_xlim(x0 - 1.5, PITCH_LENGTH_M + 2.0)
    ax.set_ylim(PITCH_WIDTH_M + 1.5, -1.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


@st.cache_resource
def _get_xg_predictor() -> PremierLeagueXGPredictor | None:
    mp = MODELS_DIR / "pl_xg_model.joblib"
    if not mp.exists():
        return None
    return PremierLeagueXGPredictor(mp)


@st.cache_resource
def _get_hardware_profile() -> dict[str, Any]:
    try:
        from src.cv.accelerator import probe_hardware

        profile = probe_hardware()
        if hasattr(profile, "to_dict"):
            return dict(profile.to_dict())
        return dict(profile)
    except Exception:
        return {
            "device_name": "CPU (accelerator module unavailable)",
            "recommended_device": "cpu",
            "vram_total_mb": 0,
            "recommended_precision": "fp32",
            "ort_providers": [],
        }


@st.cache_data
def _get_available_clubs() -> list[dict[str, str]]:
    try:
        from src.data_ml.roster_resolver import SquadRosterResolver

        clubs = SquadRosterResolver.list_available_clubs()
        return [dict(c) for c in clubs] if clubs else []
    except Exception:
        return []


# Header and sidebar dataset selector
st.markdown(
    """
    <div class="pv-hero">
      <h1>Premier League Match Tracker</h1>
      <p>YOLO Segmentation &amp; ByteTrack | 2D Homography (105x68m) | Live Telemetry | Shot Replay Diagnostics | Set-Piece Auditing | Calibrated xG Model</p>
    </div>
    """,
    unsafe_allow_html=True,
)

available_runs: dict[str, tuple[Path, Path, Path]] = {}
candidates = [
    ("4-Phase Tactical Showcase (Open Play, Shot/Replay, Foul, Corner)", "pl_4phase_analyzed.mp4", "pl_4phase_summary.json", "pl_4phase_players.csv"),
    ("Real Broadcast Match (YOLO + 32-kp Homography)", "real_match_tracked.mp4", "real_match_summary.json", "real_match_players.csv"),
    ("Custom Uploaded Match", "uploaded_match_tracked.mp4", "uploaded_match_summary.json", "uploaded_match_players.csv"),
]
for label, mp4, sj, pcsv in candidates:
    if (OUTPUTS_DIR / sj).exists():
        available_runs[label] = (OUTPUTS_DIR / mp4, OUTPUTS_DIR / sj, OUTPUTS_DIR / pcsv)

with st.sidebar:
    st.markdown("### Match Analysis Selector")
    if available_runs:
        selected_label = st.selectbox("Saved analysis run", list(available_runs.keys()))
        video_path, summary_path, players_csv_path = available_runs[selected_label]
        summary = _load_json(summary_path)
    else:
        st.warning("No analyzed matches found in `outputs/`. Run `main.py run-all`.")
        video_path = summary_path = players_csv_path = None
        summary = None

    st.markdown("---")
    st.markdown("### Hardware Acceleration")
    hw_profile = _get_hardware_profile()
    ort_providers = hw_profile.get("ort_providers") or hw_profile.get("onnx_providers") or []
    has_cuda_ep = "CUDAExecutionProvider" in ort_providers
    cuda_ep_status = "ACTIVE" if has_cuda_ep else "CPU ONLY"
    vram_raw = hw_profile.get("vram_total_mb", 0)
    vram_txt = f"{float(vram_raw):.0f} MB" if vram_raw else "N/A"
    st.markdown(
        f"""
        <div class="pv-card" style="font-size: 0.86rem; line-height: 1.55;">
          <b>Device:</b> {hw_profile.get("device_name", "Unknown")}<br>
          <b>Recommended:</b> <code>{hw_profile.get("recommended_device", "cpu")}</code><br>
          <b>VRAM Total:</b> {vram_txt}<br>
          <b>Precision:</b> <code>{hw_profile.get("recommended_precision", "fp32")}</code><br>
          <b>CUDAExecutionProvider:</b> <code>{cuda_ep_status}</code>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("### Analyze Custom Video (.mp4)")
    uploaded = st.file_uploader("Upload a match clip", type=["mp4", "mov", "avi"])
    up_max_frames = st.slider("Max frames to process", 50, 400, 150, step=25)
    hw_c1, hw_c2 = st.columns(2)
    up_device = hw_c1.selectbox("Device", ["auto", "cuda:0", "cpu"], index=0)
    up_backend = hw_c2.selectbox("Backend", ["pytorch", "onnx"], index=0)
    club_entries = _get_available_clubs()
    club_options: dict[str, str | None] = {"Generic (No Roster)": None}
    for c in club_entries:
        c_code = str(c.get("code") or c.get("club_code") or "").strip()
        c_name = str(c.get("name") or c.get("club_name") or c.get("short_name") or c_code).strip()
        if c_code:
            club_options[f"{c_code} - {c_name}"] = c_code
    club_labels = list(club_options.keys())
    cl_c1, cl_c2 = st.columns(2)
    up_home_label = cl_c1.selectbox("Home Club", club_labels, index=0)
    up_away_label = cl_c2.selectbox("Away Club", club_labels, index=0)
    up_home_club = club_options[up_home_label]
    up_away_club = club_options[up_away_label]
    if uploaded is not None and st.button("Run YOLO Tracking", use_container_width=True):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(uploaded.read())
            tmp_in = tmp.name
        prog = st.progress(0.0, text="Initializing YOLO tracking pipeline...")

        def _cb(done: int, total: int, msg: str) -> None:
            prog.progress(min(1.0, done / max(1, total)), text=msg)

        analyzer = MatchVideoAnalyzer(
            team_names={
                0: up_home_club or "TEAM A",
                1: up_away_club or "TEAM B",
                2: "REF",
            }
        )
        analyzer.analyze_video(
            video_path=tmp_in,
            output_video_path=str((OUTPUTS_DIR / "uploaded_match_tracked.mp4").as_posix()),
            summary_json_path=str((OUTPUTS_DIR / "uploaded_match_summary.json").as_posix()),
            players_csv_path=str((OUTPUTS_DIR / "uploaded_match_players.csv").as_posix()),
            max_frames=up_max_frames,
            progress_cb=_cb,
            device=up_device,
            backend=up_backend,
            home_club=up_home_club,
            away_club=up_away_club,
        )
        prog.empty()
        st.success("Analysis complete. Select `Custom Uploaded Match` to inspect results.")
        st.rerun()

    st.markdown("---")
    st.caption("Premier League Match Tracker | CUDA/CPU | H.264 Pipeline")

# Main 6 tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "Live Match & Video",
        "Shot Telemetry & Replay",
        "Set-Pieces (Fouls & Corners)",
        "Players, Ratings & Mistakes",
        "PL Data & xG Model",
        "Live Stream & Cloud Export",
    ]
)

# Tab 1: Live Match & Video
with tab1:
    if summary is None:
        st.info("No match analysis results are available yet.")
    else:
        meta = summary["metadata"]
        kpis = summary["kpis"]
        tnames = meta.get("team_names", {"0": "TEAM A", "1": "TEAM B"})
        ta, tb = tnames.get("0", "TEAM A"), tnames.get("1", "TEAM B")

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric(f"Possession {ta} / {tb}", f"{kpis['possession_pct'][0]:.1f}% / {kpis['possession_pct'][1]:.1f}%")
        c2.metric("xG (Live ML)", f"{kpis['cumulative_xg'][0]:.2f} - {kpis['cumulative_xg'][1]:.2f}")
        c3.metric("Shots (On / Off Target)", f"{sum(kpis['shots_on_target'])} / {sum(kpis['shots_off_target'])}")
        c4.metric("Avg Line Height", f"{kpis['avg_line_height_m']:.1f} m")
        c5.metric("Avg Back-Line Width", f"{kpis['avg_back_line_width_m']:.1f} m")
        c6.metric("Peak Ball Speed", f"{kpis['peak_ball_speed_kmh']:.1f} km/h")

        col_vid, col_info = st.columns([2.2, 1.0])
        with col_vid:
            if video_path is not None and video_path.exists():
                st.video(str(video_path))
                st.caption(
                    f"Mode: `{meta['mode']}` | Resolution: `{meta['width']}x{meta['height']}` | "
                    f"Source Frames: `{meta['total_source_frames']}` | Output Frames (with replays): `{meta['output_frames']}` | "
                    f"Duration: `{meta['duration_s']:.1f}s` | Replays Inserted: `{meta['replay_events_inserted']}`"
                )
            else:
                st.warning("Annotated MP4 video file not found.")
        with col_info:
            st.markdown("#### Match Summary")
            xg_status = "OK (Calibrated PL model)" if meta.get("xg_model_loaded") else "WARNING (Analytic fallback)"
            id_meta = meta.get("identity")
            id_html = ""
            if isinstance(id_meta, dict):
                id_html = (
                    f"<br><b>Canonical Players:</b> {id_meta.get('canonical_identities', 0)}"
                    f"<br><b>Re-ID Merges:</b> {id_meta.get('reid_merges', 0)}"
                    f"<br><b>Confirmed Jerseys:</b> {id_meta.get('confirmed_jerseys', 0)}"
                    f"<br><b>Resolved Names:</b> {id_meta.get('resolved_players', 0)}"
                )
            st.markdown(
                f"""
                <div class="pv-card">
                  <b>Total Shots:</b> {kpis['shots_total']}<br>
                  <b>Set-Pieces Detected:</b> {kpis['set_pieces_detected']}<br>
                  <b>Defensive Mistakes:</b> {kpis['total_mistakes']}<br>
                  <b>xG Model Status:</b> {xg_status}<br>
                  <b>Tracked Players:</b> {len(summary.get('players', []))}{id_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
            if summary.get("most_mistakes"):
                top_m = summary["most_mistakes"][0]
                st.markdown(
                    f"""
                    <div class="pv-alert">
                      <b>WARNING - Most Mistakes:</b> #{top_m['track_id']} ({top_m['display_name']})<br>
                      {top_m['mistakes_total']} mistakes | Rating: <b>{top_m['live_rating']:.2f}</b>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        fs = summary.get("frame_series", [])
        if fs:
            df_fs = pd.DataFrame(fs)
            st.markdown("#### Time-Series Telemetry (Line Height, Back-Line Width, Ball Speed & xG)")
            fig, axes = plt.subplots(1, 3, figsize=(16, 4.0), facecolor="#0d0816")
            for ax in axes:
                ax.set_facecolor("#160d24")
                ax.tick_params(colors="#d5cbe8", labelsize=8)
                for sp_name in ["top", "right"]:
                    ax.spines[sp_name].set_visible(False)
                for sp_name in ["bottom", "left"]:
                    ax.spines[sp_name].set_color("#463363")
                ax.grid(alpha=0.18, color="#8f78b8")

            t = df_fs["timestamp_s"]
            if "line_height_team_1_m" in df_fs.columns and df_fs["line_height_team_1_m"].notna().any():
                axes[0].plot(t, df_fs["line_height_team_1_m"], color="#ff3366", lw=2, label=f"{tb} Line Height (m)")
            if "line_height_team_0_m" in df_fs.columns and df_fs["line_height_team_0_m"].notna().any():
                axes[0].plot(t, df_fs["line_height_team_0_m"], color="#00e5ff", lw=2, label=f"{ta} Line Height (m)")
            axes[0].set_title("Defensive Line Height (m)", color="white", fontsize=10)
            axes[0].set_xlabel("Time (s)", color="#c9bfe0", fontsize=8)
            axes[0].legend(facecolor="#1e1231", edgecolor="#463363", labelcolor="white", fontsize=8)

            if "back_line_width_team_1_m" in df_fs.columns and df_fs["back_line_width_team_1_m"].notna().any():
                axes[1].plot(t, df_fs["back_line_width_team_1_m"], color="#ff3366", lw=2, label=f"{tb} Back Width (m)")
            if "back_line_width_team_0_m" in df_fs.columns and df_fs["back_line_width_team_0_m"].notna().any():
                axes[1].plot(t, df_fs["back_line_width_team_0_m"], color="#00e5ff", lw=2, label=f"{ta} Back Width (m)")
            axes[1].set_title("Back-Line Width (m)", color="white", fontsize=10)
            axes[1].set_xlabel("Time (s)", color="#c9bfe0", fontsize=8)
            axes[1].legend(facecolor="#1e1231", edgecolor="#463363", labelcolor="white", fontsize=8)

            if "ball_speed_kmh" in df_fs.columns:
                axes[2].plot(t, df_fs["ball_speed_kmh"], color="#ffd166", lw=2, label="Ball Speed (km/h)")
            if "xg_a" in df_fs.columns:
                ax_xg = axes[2].twinx()
                ax_xg.plot(t, df_fs["xg_a"], color="#3cff78", lw=1.8, ls="--", label=f"{ta} xG")
                ax_xg.tick_params(colors="#3cff78", labelsize=8)
            axes[2].set_title("Ball Speed (km/h) & Cumulative xG", color="white", fontsize=10)
            axes[2].set_xlabel("Time (s)", color="#c9bfe0", fontsize=8)
            axes[2].legend(loc="upper left", facecolor="#1e1231", edgecolor="#463363", labelcolor="white", fontsize=8)

            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)


# Tab 2: Shot Telemetry & Replay
with tab2:
    shots = summary.get("shots", []) if summary else []
    if not shots:
        st.info("No shots were recorded in the selected run. Choose `4-Phase Tactical Showcase` for shot and replay diagnostics.")
    else:
        options = [
            f"Shot #{s['shot_id']} | t={s['timestamp_s']:.1f}s | Shooter #{s['shooter_id']} | {s['shot_speed_kmh']:.1f} km/h | xG={s['xg']:.3f}"
            for s in shots
        ]
        sel_idx = st.selectbox("Select shot for replay inspection", range(len(shots)), format_func=lambda i: options[i])
        shot = shots[sel_idx]

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Shot Speed", f"{shot['shot_speed_kmh']:.1f} km/h")
        m2.metric("Distance", f"{shot['distance_m']:.1f} m")
        m3.metric("Goal Angle", f"{shot['goal_angle_deg']:.1f} deg")
        m4.metric("Closest Defender", f"{shot['closest_defender_m']:.1f} m")
        m5.metric("ML xG", f"{shot['xg']:.3f}")
        m6.metric("Outcome", "ON TARGET" if shot["on_target"] else "OFF TARGET")

        col_p, col_r = st.columns([1.3, 1.0])
        with col_p:
            fig, ax = plt.subplots(figsize=(8.2, 6.0), facecolor="#0d0816")
            _draw_pitch_ax(ax, half_right_only=True)
            ox, oy = shot["origin_m"]
            gx = shot["target_goal_x_m"]
            cone = patches.Polygon(
                [[ox, oy], [gx, GOAL_Y_MIN_M], [gx, GOAL_Y_MAX_M]],
                closed=True,
                facecolor="#ffd166",
                alpha=0.28,
                edgecolor="#ffd166",
                lw=1.8,
            )
            ax.add_patch(cone)
            ax.scatter([ox], [oy], s=180, color="#00e5ff", edgecolors="white", lw=1.8, zorder=5, label=f"Shooter #{shot['shooter_id']}")
            if shot.get("closest_defender_xy_m"):
                dx, dy = shot["closest_defender_xy_m"]
                ax.scatter([dx], [dy], s=160, color="#ff3366", edgecolors="white", lw=1.6, zorder=5, label=f"Closest Def #{shot['closest_defender_id']}")
                ax.plot([ox, dx], [oy, dy], color="#ff3366", ls="--", lw=2.0)
                ax.text((ox + dx) / 2, (oy + dy) / 2 - 1.2, f"{shot['closest_defender_m']:.1f}m", color="#ffccd7", fontsize=9, fontweight="bold", ha="center")

            for mk in shot.get("mistakes", []):
                pts = mk.get("highlight_points_m", [])
                if len(pts) >= 2:
                    xs, ys = zip(*pts)
                    ax.plot(xs, ys, color="#ff3366", lw=3.0, alpha=0.85, zorder=4)
                elif len(pts) == 1:
                    ax.add_patch(patches.Circle((pts[0][0], pts[0][1]), 2.2, fill=False, edgecolor="#ff3366", lw=2.4, ls="--", zorder=4))

            ax.set_title(
                f"Shot #{shot['shot_id']} Cone & Defensive Errors (Defenders in cone: {shot['defenders_in_cone']})",
                color="white",
                fontsize=11,
            )
            ax.legend(facecolor="#1e1231", edgecolor="#463363", labelcolor="white", fontsize=8.5, loc="upper left")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with col_r:
            st.markdown("#### Replay Root-Cause Diagnostics")
            mistakes = shot.get("mistakes", [])
            if not mistakes:
                st.markdown('<div class="pv-ok">OK: No defensive errors flagged on this shot.</div>', unsafe_allow_html=True)
            else:
                for mk in mistakes:
                    pids = ", ".join(f"#{i}" for i in mk.get("responsible_player_ids", [])) or "Team"
                    title = mk.get("title") or mk.get("title_gr", "") or mk.get("mistake_type", "ERROR")
                    desc = mk.get("description") or mk.get("description_gr", "")
                    st.markdown(
                        f"""
                        <div class="pv-alert">
                          <b>{title}</b> (<code>{mk['mistake_type']}</code>)<br>
                          {desc}<br>
                          <small>Responsible: <b>{pids}</b> | Metric: <b>{mk['metric_value']:.1f} {mk['metric_unit']}</b></small>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            st.caption(
                f"Replay window: frame `{shot['replay_start_frame']}` -> peak `{shot['replay_peak_frame']}` -> `{shot['replay_end_frame']}`"
            )


# Tab 3: Set-Pieces (Fouls & Corners)
with tab3:
    sps = summary.get("set_pieces", []) if summary else []
    if not sps:
        st.info("No set-pieces (free kicks or corners) were detected in the selected run.")
    else:
        sp_opts = [
            f"{'CORNER' if e['set_piece_type'] == 'CORNER' else 'FREE KICK'} #{e['event_id']} | t={e['timestamp_s']:.1f}s | Taker #{e['taker_id']}"
            for e in sps
        ]
        sp_i = st.selectbox("Select set-piece event", range(len(sps)), format_func=lambda i: sp_opts[i])
        sp = sps[sp_i]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Taker", f"#{sp['taker_id']}")
        k2.metric("Distance to Goal", f"{sp['ball_to_goal_m']:.1f} m")
        k3.metric("Unmarked Attackers", len(sp.get("unmarked_attackers", [])))
        k4.metric("Box Gaps", len(sp.get("defensive_gaps", [])))
        if sp["set_piece_type"] == "FOUL_FREE_KICK" and sp.get("wall_distance_m") is not None:
            ok_txt = "OK" if sp.get("wall_compliant_915m") else "VIOLATION <9.15m"
            k5.metric("Wall Distance", f"{sp['wall_distance_m']:.1f} m ({ok_txt})")
        else:
            k5.metric("Out of Position", len(sp.get("out_of_position_defenders", [])))

        col_sp_fig, col_sp_info = st.columns([1.25, 1.0])
        with col_sp_fig:
            fig, ax = plt.subplots(figsize=(8.0, 5.8), facecolor="#0d0816")
            _draw_pitch_ax(ax, half_right_only=True)
            bx, by = sp["ball_xy_m"]
            ax.scatter([bx], [by], s=140, color="#ffd166", edgecolors="black", zorder=7, label="Ball / Taker")
            ax.plot([bx, 105.0], [by, GOAL_CENTER_Y_M], color="#ffd166", ls=":", lw=1.6)
            if sp["set_piece_type"] == "FOUL_FREE_KICK":
                ax.add_patch(patches.Circle((bx, by), 9.15, fill=False, edgecolor="#00e5ff", ls="--", lw=1.5, label="9.15m Limit"))

            for g in sp.get("defensive_gaps", []):
                cx, cy = g["centroid_m"]
                rad = max(2.2, float(g.get("radius_m", 3.0)))
                ax.add_patch(patches.Circle((cx, cy), rad, color="#ff3366", alpha=0.28, edgecolor="#ff3366", lw=2.0, zorder=3))
                ax.text(cx, cy, f"GAP\n{g['area_m2']:.0f} m^2", color="#ffe5ec", fontsize=8.5, ha="center", va="center", fontweight="bold")

            for u in sp.get("unmarked_attackers", []):
                ux, uy = u["pos_m"]
                ax.scatter([ux], [uy], s=190, color="#ffeb50", edgecolors="#ff3366", lw=2.4, zorder=6)
                ax.text(ux, uy - 2.0, f"#{u['player_id']} ({u['distance_m']:.1f}m)", color="#ffeb50", fontsize=8.5, ha="center", fontweight="bold")

            for o in sp.get("out_of_position_defenders", []):
                ox, oy = o["pos_m"]
                ax.scatter([ox], [oy], s=170, color="#ff3366", marker="X", edgecolors="white", lw=1.2, zorder=6)
                ax.text(ox, oy + 2.4, f"#{o['player_id']} OUT", color="#ffccd7", fontsize=8, ha="center")

            ax.set_title(f"{sp['set_piece_type']} - Box Marking & Gap Map", color="white", fontsize=11)
            ax.legend(facecolor="#1e1231", edgecolor="#463363", labelcolor="white", fontsize=8, loc="upper left")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with col_sp_info:
            st.markdown("#### Flagged Set-Piece Mistakes")
            for mk in sp.get("mistakes", []):
                title = mk.get("title") or mk.get("title_gr", "") or mk.get("mistake_type", "ERROR")
                desc = mk.get("description") or mk.get("description_gr", "")
                pids = ", ".join(f"#{i}" for i in mk.get("responsible_player_ids", [])) or "Team"
                st.markdown(
                    f"""
                    <div class="pv-alert">
                      <b>{title}</b><br>
                      {desc}<br>
                      <small>Type: <code>{mk['mistake_type']}</code> | Responsible: {pids}</small>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            if sp.get("unmarked_attackers"):
                st.markdown("**Unmarked Attackers**")
                st.dataframe(pd.DataFrame(sp["unmarked_attackers"]), use_container_width=True, hide_index=True)
            if sp.get("out_of_position_defenders"):
                st.markdown("**Out-of-Position Defenders**")
                st.dataframe(pd.DataFrame(sp["out_of_position_defenders"]), use_container_width=True, hide_index=True)


# Tab 4: Players, Ratings & Mistakes
with tab4:
    players_data = summary.get("players", []) if summary else []
    if not players_data:
        st.info("No player statistics available for the selected run.")
    else:
        df_pl = pd.DataFrame(players_data)
        show_cols = [
            "track_id",
            "jersey_number",
            "player_name",
            "display_name",
            "team_id",
            "reid_merges",
            "live_rating",
            "total_distance_m",
            "high_intensity_m",
            "sprint_count",
            "top_speed_kmh",
            "area_covered_m2",
            "passes_completed",
            "passes_attempted",
            "pass_accuracy_pct",
            "shots_total",
            "shots_on_target",
            "shot_accuracy_pct",
            "xg_total",
            "interceptions",
            "mistakes_total",
        ]
        avail_cols = [c for c in show_cols if c in df_pl.columns]
        st.markdown("#### Player Statistics & Live Ratings")
        st.dataframe(
            df_pl[avail_cols].sort_values(by=["live_rating", "total_distance_m"], ascending=[False, False]),
            use_container_width=True,
            hide_index=True,
        )

        col_mm, col_hm = st.columns([1.0, 1.25])
        with col_mm:
            st.markdown("#### Most Mistakes Leaderboard")
            mm = summary.get("most_mistakes", [])
            if not mm:
                st.markdown('<div class="pv-ok">OK: No player mistakes recorded in this match.</div>', unsafe_allow_html=True)
            else:
                df_mm = pd.DataFrame(mm).head(10)
                fig, ax = plt.subplots(figsize=(6.2, 4.2), facecolor="#0d0816")
                ax.set_facecolor("#160d24")
                labels = [f"#{r['track_id']} {r['display_name']}" for _, r in df_mm.iterrows()][::-1]
                vals = list(df_mm["mistakes_total"])[::-1]
                bars = ax.barh(labels, vals, color="#ff3366", edgecolor="#ffccd7", height=0.62)
                for b, v in zip(bars, vals):
                    ax.text(v + 0.08, b.get_y() + b.get_height() / 2, str(v), color="white", va="center", fontweight="bold", fontsize=9)
                ax.set_xlabel("Total Mistakes", color="#c9bfe0", fontsize=9)
                ax.tick_params(colors="white", labelsize=9)
                ax.set_xlim(0, max(vals) + 1.0)
                for s in ["top", "right"]:
                    ax.spines[s].set_visible(False)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

        with col_hm:
            st.markdown("#### Player Trajectory & Coverage Area (Convex Hull m^2)")
            trajs = summary.get("player_trajectories", {})
            valid_ids = [
                str(r["track_id"])
                for _, r in df_pl.iterrows()
                if str(r["track_id"]) in trajs and len(trajs[str(r["track_id"])]) >= 2
            ]
            if valid_ids:
                pid_sel = st.selectbox(
                    "Select player",
                    valid_ids,
                    format_func=lambda tid: f"#{tid} - {df_pl.loc[df_pl['track_id'] == int(tid), 'display_name'].iloc[0]}",
                )
                pts = np.array(trajs[pid_sel], dtype=np.float64)
                p_row = df_pl.loc[df_pl["track_id"] == int(pid_sel)].iloc[0]

                fig, ax = plt.subplots(figsize=(7.6, 5.0), facecolor="#0d0816")
                _draw_pitch_ax(ax, half_right_only=False)
                ax.plot(pts[:, 0], pts[:, 1], color="#00e5ff", lw=2.0, alpha=0.85, label="Trajectory")
                ax.scatter(pts[:, 0], pts[:, 1], c=np.linspace(0, 1, len(pts)), cmap="plasma", s=24, zorder=4)
                if len(pts) >= 3:
                    try:
                        hull = ConvexHull(pts)
                        hp = pts[hull.vertices]
                        ax.add_patch(
                            patches.Polygon(
                                hp,
                                closed=True,
                                facecolor="#00e5ff",
                                alpha=0.20,
                                edgecolor="#00e5ff",
                                lw=1.8,
                                label=f"Area: {p_row['area_covered_m2']:.1f} m^2",
                            )
                        )
                    except Exception:
                        pass
                ax.set_title(
                    f"#{pid_sel} {p_row['display_name']} | Dist: {p_row['total_distance_m']:.1f}m | Top: {p_row['top_speed_kmh']:.1f} km/h | Rating: {p_row['live_rating']:.2f}",
                    color="white",
                    fontsize=10,
                )
                ax.legend(facecolor="#1e1231", edgecolor="#463363", labelcolor="white", fontsize=8)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            else:
                st.info("Insufficient trajectory points for heatmap rendering.")


# Tab 5: PL Data & xG Model
with tab5:
    st.markdown("#### Premier League Data & Calibrated xG Model Evaluation")
    ml_metrics = _load_json(ML_DIAG_DIR / "ml_metrics.json")

    if ml_metrics:
        sel_m = ml_metrics["selected_model"]
        tm = ml_metrics["test_metrics"]
        ci = ml_metrics["test_bootstrap_95_ci"][sel_m]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Selected Model", sel_m)
        c2.metric(
            "Test ROC-AUC [95% CI]",
            f"{tm[sel_m]['roc_auc']:.4f}",
            f"[{ci['roc_auc']['ci_low']:.3f}, {ci['roc_auc']['ci_high']:.3f}]",
        )
        c3.metric(
            "Test Brier Score",
            f"{tm[sel_m]['brier_score']:.5f}",
            f"vs Dummy {tm['dummy_prior']['brier_score']:.5f}",
        )
        r_sb = tm[sel_m]["pearson_r_vs_statsbomb"]
        r_txt = f"{r_sb:.4f}" if r_sb is not None else "N/A"
        c4.metric(
            "Pearson r vs StatsBomb xG",
            r_txt,
            f"xG/Goals: {tm[sel_m]['xg_to_goals_ratio']:.3f}",
        )

        rows = []
        for mname, vals in tm.items():
            b_ci = ml_metrics["test_bootstrap_95_ci"][mname]["brier_score"]
            rows.append(
                {
                    "Model": mname,
                    "ROC-AUC": vals["roc_auc"],
                    "PR-AUC": vals["pr_auc"],
                    "Brier Score": vals["brier_score"],
                    "Brier 95% CI": f"[{b_ci['ci_low']:.4f}, {b_ci['ci_high']:.4f}]",
                    "Log-Loss": vals["log_loss"],
                    "r vs StatsBomb": vals["pearson_r_vs_statsbomb"],
                    "xG / Goals": vals["xg_to_goals_ratio"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    p1, p2, p3 = (
        ML_DIAG_DIR / "xg_calibration_and_roc.png",
        ML_DIAG_DIR / "xg_spatial_pitch_surface.png",
        ML_DIAG_DIR / "pl_team_benchmarks.png",
    )
    gc1, gc2 = st.columns(2)
    if p1.exists():
        gc1.image(str(p1), caption="ROC, PR, and Reliability Calibration Curves (Held-Out Test)", use_container_width=True)
    if p2.exists():
        gc2.image(str(p2), caption="2D Half-Pitch Expected Goals Surface", use_container_width=True)
    if p3.exists():
        st.image(str(p3), caption="Premier League Club Benchmarks (2023-26)", use_container_width=True)

    st.markdown("---")
    st.markdown("#### Interactive What-If xG Calculator")
    predictor = _get_xg_predictor()
    if predictor is not None:
        wc1, wc2, wc3, wc4 = st.columns(4)
        wx = wc1.slider("Shot X (m, 105 = goal line)", 65.0, 104.0, 91.0, 0.5)
        wy = wc2.slider("Shot Y (m, 34 = center)", 5.0, 63.0, 34.0, 0.5)
        wdef = wc3.slider("Closest Defender (m)", 0.5, 12.0, 3.5, 0.25)
        wcone = wc4.slider("Defenders in Goal Cone", 0, 5, 1, 1)

        wc5, wc6, wc7 = st.columns(3)
        wpat = wc5.selectbox("Play Pattern", ["Open Play", "From Corner", "From Free Kick", "Penalty"])
        whead = wc6.checkbox("Header", value=False)
        wdist = math.hypot(PITCH_LENGTH_M - wx, GOAL_CENTER_Y_M - wy)
        wang = compute_goal_angle_deg((wx, wy), PITCH_LENGTH_M)
        wxg = predictor.predict_shot_xg(
            distance_m=wdist,
            goal_angle_deg=wang,
            closest_defender_m=wdef,
            defenders_in_cone=wcone,
            gk_distance_m=max(2.0, wdist - 1.5),
            play_pattern=wpat,
            is_header=int(whead),
        )
        wc7.metric("Predicted xG", f"{wxg:.3f} ({wxg * 100:.1f}%)", f"Dist {wdist:.1f}m | Angle {wang:.1f} deg")
    else:
        st.info("Run `main.py fetch-and-train` to enable the What-If xG calculator.")

    st.markdown("#### Source Datasets (`data/premier_league/`)")
    sub_fpl, sub_bench, sub_shots = st.tabs(["FPL Players 2025-26", "Team Benchmarks 2023-26", "StatsBomb Shots Freeze-Frames"])
    with sub_fpl:
        fp = PL_DATA_DIR / "fpl_players_2025_26.csv"
        if fp.exists():
            df_fpl = pd.read_csv(fp)
            st.dataframe(df_fpl.sort_values("expected_goals", ascending=False).head(50), use_container_width=True, hide_index=True)
    with sub_bench:
        bp = PL_DATA_DIR / "pl_team_benchmarks.csv"
        if bp.exists():
            st.dataframe(pd.read_csv(bp), use_container_width=True, hide_index=True)
    with sub_shots:
        sp_csv = PL_DATA_DIR / "pl_shots_freeze_frames.csv"
        if sp_csv.exists():
            st.dataframe(pd.read_csv(sp_csv).head(100), use_container_width=True, hide_index=True)


# Tab 6: Live Stream & Cloud Export
with tab6:
    st.markdown("#### Live Rolling Telemetry (`outputs/live_telemetry.json`)")
    live_path = OUTPUTS_DIR / "live_telemetry.json"
    if st.button("Refresh live telemetry"):
        st.rerun()

    live_data = _load_json(live_path)
    if live_data is None:
        st.info(
            "No live telemetry snapshot found at `outputs/live_telemetry.json`. "
            "Start a live capture session using one of the commands below."
        )
    else:
        k_live = live_data.get("kpis", live_data)
        fps_val = live_data.get("effective_fps", live_data.get("fps", k_live.get("fps", 0.0)))
        poss = k_live.get("possession_pct", live_data.get("possession_pct", [0.0, 0.0]))
        xg_vals = k_live.get("cumulative_xg", live_data.get("cumulative_xg", [0.0, 0.0]))
        line_h_raw = k_live.get("line_height_m", k_live.get("avg_line_height_m"))
        back_w_raw = k_live.get("back_line_width_m", k_live.get("avg_back_line_width_m"))
        ball_spd = k_live.get("ball_speed_kmh", k_live.get("peak_ball_speed_kmh", 0.0))

        def _fmt_team_metric(val: Any) -> str:
            if isinstance(val, dict):
                v0 = val.get("0")
                v1 = val.get("1")
                s0 = f"{float(v0):.1f}" if v0 is not None else "N/A"
                s1 = f"{float(v1):.1f}" if v1 is not None else "N/A"
                return f"{s0} / {s1} m"
            if val is None:
                return "N/A"
            return f"{float(val):.1f} m"

        l1, l2, l3, l4, l5, l6 = st.columns(6)
        l1.metric("Live FPS", f"{float(fps_val):.1f}")
        l2.metric(
            "Possession",
            f"{float(poss[0]):.1f}% / {float(poss[1]):.1f}%" if isinstance(poss, list) and len(poss) >= 2 else str(poss),
        )
        l3.metric(
            "xG",
            f"{float(xg_vals[0]):.2f} - {float(xg_vals[1]):.2f}" if isinstance(xg_vals, list) and len(xg_vals) >= 2 else str(xg_vals),
        )
        l4.metric("Line Height (A / B)", _fmt_team_metric(line_h_raw))
        l5.metric("Back-Line Width (A / B)", _fmt_team_metric(back_w_raw))
        l6.metric("Ball Speed", f"{float(ball_spd):.1f} km/h")

        src_lbl = live_data.get("source", "unknown")
        mode_lbl = live_data.get("mode", "LIVE_OPEN_PLAY")
        frames_lbl = live_data.get("frames_processed", 0)
        ts_lbl = live_data.get("timestamp_utc", "")
        hw_parts = []
        for k, label in [("device", "Device"), ("backend", "Backend"), ("precision", "Precision")]:
            if live_data.get(k) is not None:
                hw_parts.append(f"{label}: `{live_data[k]}`")
        hw_suffix = (" | " + " | ".join(hw_parts)) if hw_parts else ""
        st.caption(f"Source: `{src_lbl}` | Mode: `{mode_lbl}` | Frames: `{frames_lbl}`{hw_suffix} | Updated: `{ts_lbl}`")

        lc1, lc2 = st.columns(2)
        with lc1:
            st.markdown("**Latest Shot & Set-Piece**")
            latest_shot = live_data.get("latest_shot")
            latest_sp = live_data.get("latest_set_piece")
            if latest_shot:
                st.json(latest_shot)
            else:
                st.caption("No shot detected in live buffer yet.")
            if latest_sp:
                st.json(latest_sp)
            else:
                st.caption("No set-piece detected in live buffer yet.")
        with lc2:
            st.markdown("**Top Mistakes**")
            top_mistakes = live_data.get("top_mistakes") or live_data.get("most_mistakes") or []
            if top_mistakes:
                st.dataframe(pd.DataFrame(top_mistakes).head(10), use_container_width=True, hide_index=True)
            else:
                st.caption("No mistakes recorded in live buffer yet.")

    st.markdown("---")
    st.markdown("#### Live Capture & Stream Commands (Windows PowerShell)")
    st.code(
        "# Capture a 1280x720 desktop region with live OpenCV overlay\n"
        ".\\.venv\\Scripts\\python.exe main.py live --source screen --region 0,0,1280,720\n\n"
        "# Headless capture with MP4 recording (stride=2, imgsz=640)\n"
        ".\\.venv\\Scripts\\python.exe main.py live --source screen --region 0,0,1280,720 --detect-every 2 --imgsz 640 --headless --max-frames 300 --out-video outputs/live_capture.mp4\n\n"
        "# Analyze a stream URL (HLS/RTSP) or webcam index\n"
        ".\\.venv\\Scripts\\python.exe main.py live --source \"https://example.com/stream.m3u8\" --detect-every 2 --imgsz 640\n\n"
        "# Offline analysis of a local match video\n"
        ".\\.venv\\Scripts\\python.exe main.py analyze --video data/videos/0bfacc_0.mp4 --out-prefix outputs/real_match --max-frames 200 --device auto --backend pytorch\n\n"
        "# Hardware inference benchmark (CPU vs CUDA / ONNX)\n"
        ".\\.venv\\Scripts\\python.exe main.py benchmark --video data/videos/121364_0.mp4 --frames 36 --warmup 4",
        language="powershell",
    )

    st.markdown("---")
    st.markdown("#### Hardware Inference Benchmark")
    bench_path = ML_DIAG_DIR / "gpu_benchmark.json"
    bench_data = _load_json(bench_path)
    if bench_data is None:
        st.info(
            "No benchmark report found at `outputs/ml_diagnostics/gpu_benchmark.json`. "
            "Run `main.py benchmark` to measure FPS and speedup across configurations."
        )
    else:
        raw_results = (
            bench_data.get("results")
            or bench_data.get("benchmarks")
            or bench_data.get("configs")
            or {}
        )
        if isinstance(raw_results, dict):
            raw_rows = [{"config": k, **v} for k, v in raw_results.items() if isinstance(v, dict)]
        else:
            raw_rows = list(raw_results)
        if not raw_rows:
            st.info("Benchmark JSON exists but contains no configuration rows.")
        else:
            df_bench = pd.DataFrame(raw_rows)
            bench_hw = bench_data.get("hardware")
            if isinstance(bench_hw, dict):
                st.caption(
                    f"Host Device: `{bench_hw.get('device_name', 'Unknown')}` | "
                    f"Recommended: `{bench_hw.get('recommended_device', 'cpu')}` | "
                    f"VRAM: `{bench_hw.get('vram_total_mb', 0)} MB`"
                )
            st.dataframe(df_bench, use_container_width=True, hide_index=True)

            label_col = next(
                (c for c in ["config", "name", "label", "profile"] if c in df_bench.columns),
                None,
            )
            if label_col is not None:
                chart_labels = df_bench[label_col].astype(str).tolist()
            else:
                chart_labels = [
                    f"{r.get('device', '?')}-{r.get('backend', '?')}-{r.get('imgsz', '?')}"
                    for r in raw_rows
                ]

            fps_col = next((c for c in ["fps", "mean_fps", "throughput_fps"] if c in df_bench.columns), None)
            spd_col = next(
                (
                    c
                    for c in ["speedup_vs_cpu_640", "speedup_vs_cpu_960", "speedup_vs_cpu", "speedup"]
                    if c in df_bench.columns
                ),
                None,
            )
            if fps_col is not None or spd_col is not None:
                n_panels = int(fps_col is not None) + int(spd_col is not None)
                fig_b, axes_b = plt.subplots(1, n_panels, figsize=(7.0 * n_panels, 4.0), facecolor="#0d0816")
                if n_panels == 1:
                    axes_b = [axes_b]
                p_idx = 0
                if fps_col is not None:
                    ax_f = axes_b[p_idx]
                    vals_f = pd.to_numeric(df_bench[fps_col], errors="coerce").fillna(0.0).tolist()
                    ax_f.set_facecolor("#160d24")
                    bars_f = ax_f.bar(range(len(chart_labels)), vals_f, color="#00e5ff", edgecolor="#ccf9ff")
                    for b, v in zip(bars_f, vals_f):
                        ax_f.text(
                            b.get_x() + b.get_width() / 2,
                            v + max(vals_f or [1.0]) * 0.02,
                            f"{v:.1f}",
                            color="white",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                            fontweight="bold",
                        )
                    ax_f.set_xticks(range(len(chart_labels)))
                    ax_f.set_xticklabels(chart_labels, rotation=20, ha="right", color="#d5cbe8", fontsize=8)
                    ax_f.set_ylabel("FPS", color="#c9bfe0", fontsize=9)
                    ax_f.set_title("Measured Inference Throughput (FPS)", color="white", fontsize=10)
                    ax_f.tick_params(colors="#d5cbe8", labelsize=8)
                    ax_f.grid(axis="y", alpha=0.18, color="#8f78b8")
                    for sp_name in ["top", "right"]:
                        ax_f.spines[sp_name].set_visible(False)
                    for sp_name in ["bottom", "left"]:
                        ax_f.spines[sp_name].set_color("#463363")
                    p_idx += 1

                if spd_col is not None:
                    ax_s = axes_b[p_idx]
                    vals_s = pd.to_numeric(df_bench[spd_col], errors="coerce").fillna(0.0).tolist()
                    ax_s.set_facecolor("#160d24")
                    bars_s = ax_s.bar(range(len(chart_labels)), vals_s, color="#3cff78", edgecolor="#d4ffe2")
                    for b, v in zip(bars_s, vals_s):
                        ax_s.text(
                            b.get_x() + b.get_width() / 2,
                            v + max(vals_s or [1.0]) * 0.02,
                            f"{v:.2f}x",
                            color="white",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                            fontweight="bold",
                        )
                    ax_s.axhline(1.0, color="#ffd166", ls="--", lw=1.2, alpha=0.8)
                    ax_s.set_xticks(range(len(chart_labels)))
                    ax_s.set_xticklabels(chart_labels, rotation=20, ha="right", color="#d5cbe8", fontsize=8)
                    ax_s.set_ylabel("Speedup vs CPU (x)", color="#c9bfe0", fontsize=9)
                    ax_s.set_title("Speedup vs CPU Baseline", color="white", fontsize=10)
                    ax_s.tick_params(colors="#d5cbe8", labelsize=8)
                    ax_s.grid(axis="y", alpha=0.18, color="#8f78b8")
                    for sp_name in ["top", "right"]:
                        ax_s.spines[sp_name].set_visible(False)
                    for sp_name in ["bottom", "left"]:
                        ax_s.spines[sp_name].set_color("#463363")

                plt.tight_layout()
                st.pyplot(fig_b, use_container_width=True)
                plt.close(fig_b)

    st.markdown("---")
    st.markdown("#### BigQuery NDJSON Warehouse Export")
    wh_dir = OUTPUTS_DIR / "warehouse"
    if st.button("Export BigQuery NDJSON Warehouse", use_container_width=False):
        if summary_path is None or not summary_path.exists():
            st.warning("Select a valid saved analysis run in the sidebar before exporting.")
        else:
            try:
                from src.cloud.gcp_warehouse import MatchWarehouseExporter

                exporter = MatchWarehouseExporter()
                result = exporter.export_local_ndjson(str(summary_path), str(wh_dir.as_posix()))
                st.success(f"Exported NDJSON tables from `{summary_path.name}` to `{wh_dir.as_posix()}`.")
                if result:
                    st.json({k: str(v.as_posix()) if isinstance(v, Path) else str(v) for k, v in result.items()})
            except ImportError as exc:
                st.error(f"Warehouse exporter module unavailable: {exc}")
            except Exception as exc:
                st.error(f"Warehouse export failed: {exc}")

    if wh_dir.exists():
        ndjson_files = sorted(wh_dir.glob("*.ndjson"))
        if ndjson_files:
            st.markdown("**Generated `.ndjson` Files**")
            wh_rows = [
                {
                    "file_path": p.as_posix(),
                    "rows": _count_file_lines(p),
                    "size_bytes": p.stat().st_size,
                }
                for p in ndjson_files
            ]
            st.dataframe(pd.DataFrame(wh_rows), use_container_width=True, hide_index=True)

    sql_path = PROJECT_ROOT / "sql" / "bigquery_ddl_and_analytics.sql"
    st.markdown("**SQL Schema & Analytics Preview (`sql/bigquery_ddl_and_analytics.sql`)**")
    if sql_path.exists():
        sql_text = sql_path.read_text(encoding="utf-8")
        preview_lines = sql_text.splitlines()[:120]
        suffix = "\n-- (truncated; open sql/bigquery_ddl_and_analytics.sql for full script)" if len(sql_text.splitlines()) > 120 else ""
        st.code("\n".join(preview_lines) + suffix, language="sql")
    else:
        st.info("`sql/bigquery_ddl_and_analytics.sql` was not found in the repository yet.")
