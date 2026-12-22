# Premier League Match Tracker

Computer vision, planar homography telemetry, calibrated Expected Goals (xG) modeling, set-piece auditing, and BigQuery warehouse export for broadcast football footage.

This system ingests offline match recordings, RTSP/HLS streams, webcams, or live desktop screen regions, tracks players and the ball in metric pitch coordinates (`105.0 x 68.0 m`), evaluates defensive shape and shot quality, inserts slow-motion tactical replay diagnostics, and exports normalized NDJSON tables for analytics workloads.

| Mode | Entry Point | Output Artifacts |
|---|---|---|
| Offline video pipeline | `main.py analyze` / `main.py run-all` | Annotated H.264 `.mp4`, match summary `.json`, per-player `.csv` |
| Real-time screen / stream overlay | `main.py live` | Live OpenCV window (or headless `.mp4`) + atomic `outputs/live_telemetry.json` |
| Interactive analytics dashboard | `streamlit run app.py` | 6-tab web UI for replay review, set-pieces, player stats, xG simulator, and exports |
| Cloud warehouse export | `main.py export-warehouse` | 5 normalized `.ndjson` files + `schemas.json` + optional GCS/BigQuery load |

## Visual Results

All three match screenshots below are rendered from elevated wide-angle broadcast match footage using minimal under-foot arcs, collision-free English annotations, and calibrated 32-keypoint homography.

| Real Broadcast Tracking (`YOLO + 32-kp Homography`) | Real-Match Shot Replay & Tactical Breakdown |
|---|---|
| ![Real broadcast tracking](docs/assets/real_broadcast_tracking.png) | ![Tactical shot replay](docs/assets/tactical_shot_replay.png) |

| Real-Match Free-Kick Marking & Space Audit | xG Calibration, ROC & PR Curves (380 PL Matches) |
|---|---|
| ![Set-piece analysis](docs/assets/set_piece_analysis.png) | ![xG calibration and ROC](docs/assets/xg_calibration_and_roc.png) |

| 2D Half-Pitch Expected Goals Surface |
|---|
| ![xG spatial pitch surface](docs/assets/xg_spatial_pitch_surface.png) |

## System Architecture & Data Flow

```text
tracker/
├── main.py                           # CLI entrypoint (fetch-and-train, generate-showcase, analyze, live, export-warehouse, run-all)
├── app.py                            # 6-tab Streamlit dashboard and What-If xG simulator
├── pyproject.toml                    # Project metadata, pytest config, ruff settings
├── requirements.txt                  # Curated runtime dependencies (optional GCP packages commented)
├── .github/workflows/ci.yml          # GitHub Actions CI running pytest on Ubuntu
├── sql/
│   └── bigquery_ddl_and_analytics.sql # Partitioned BigQuery DDL (5 tables) and 4 analytical views
├── src/
│   ├── config.py                     # FIFA 105x68m geometry, 32 pitch keypoints, thresholds, colors
│   ├── schemas.py                    # Typed dataclasses with JSON serialization helpers
│   ├── utils_io.py                   # Unicode-safe OpenCV I/O, downloader, H.264 writer, text renderer
│   ├── cv/
│   │   ├── detector_tracker.py       # YOLO11-seg + fine-tuned detector, ByteTrack, Kalman ball tracker
│   │   ├── team_classifier.py        # Upper-torso CIE Lab KMeans team assignment and majority voting
│   │   └── homography.py             # 32-keypoint RANSAC homography + LK optical flow propagation
│   ├── tactics/
│   │   ├── live_metrics.py           # Savitzky-Golay kinematics, possession, back lines, pressing links
│   │   ├── shot_replay_analyzer.py   # Subtended goal angle, shot detection, replay root-cause checks
│   │   ├── set_piece_analyzer.py     # Free-kick 9.15m wall check, Hungarian marking, box gap extraction
│   │   └── player_ratings.py         # Per-player cumulative stats, live ratings, mistake leaderboard
│   ├── data_ml/
│   │   ├── pl_data_fetcher.py        # FPL API, football-data.co.uk, and StatsBomb Open Data ingestion
│   │   └── xg_model.py               # Leak-free GroupShuffleSplit/GroupKFold xG training and calibration
│   ├── rendering/
│   │   ├── broadcast_hud.py          # Frame overlays, radar minimap, shot HUD, replay cards
│   │   ├── scenario_generator.py     # Calibrated 4-phase synthetic showcase generator
│   │   ├── video_pipeline.py         # Offline frame loop with slow-motion replay splicing
│   │   └── live_capture.py           # Frame-strided mss/VideoCapture live loop and telemetry writer
│   └── cloud/
│       └── gcp_warehouse.py          # Summary JSON -> NDJSON normalizer + optional GCS/BigQuery loader
├── tests/
│   └── test_pipeline.py              # Automated pytest suite
├── data/
│   ├── models/                       # Pitch pose, player detection, YOLO11n-seg, and xG joblib artifacts
│   ├── premier_league/               # Cached CSV datasets (FPL, football-data, StatsBomb)
│   └── videos/                       # Broadcast sample clip and 4-phase calibrated showcase video
├── docs/assets/                      # README preview images
└── outputs/
    ├── ml_diagnostics/               # ml_metrics.json, ml_evaluation_report.md, diagnostic PNGs
    └── warehouse/                    # Generated BigQuery NDJSON tables and schemas.json
```

Data flow:

1. **Detection & Projection**: `FootballDetectorTracker` detects players, goalkeepers, referees, and the ball, associates IDs via ByteTrack, extracts player contours (YOLO polygons or HSV grass-subtraction fallback), and smooths ball tracks with a Kalman filter. `PitchHomographyEstimator` maps footpoints from image pixels to FIFA pitch meters (`[0, 105] x [0, 68]`). `JerseyTeamClassifier` clusters upper-torso colors in CIE Lab space with temporal majority voting.
2. **Kinematics & Events**: `LiveBiomechanicsAndTacticsEngine` filters tracking noise and computes speeds, sprints, convex-hull coverage, possession, back-line metrics, and pressing links. `ShotAndReplayAnalyzer` and `SetPieceAnalyzer` detect shots, corners, and free kicks and emit structured `TacticalMistake` objects. `PlayerRatingsAndStatsAggregator` maintains per-player ratings and the mistake leaderboard.
3. **Rendering & Export**: `BroadcastHUDRenderer` composites overlays onto video frames (offline via `MatchVideoAnalyzer` or live via `LiveMatchOverlayEngine`). `MatchWarehouseExporter` normalizes saved match summaries into five relational NDJSON tables compatible with `sql/bigquery_ddl_and_analytics.sql`.

## Algorithmic & Mathematical Design

### 32-Keypoint RANSAC Homography & Optical Flow Propagation

On every keyframe (default stride `15`), `PitchHomographyEstimator` runs the YOLO-pose pitch model against the 32 standard `roboflow/sports` pitch vertices (`PITCH_32_VERTICES_M`). Candidate correspondences (`conf >= 0.50`) must pass an SVD collinearity ratio test (`s_2 / s_1 >= 0.03`) before fitting a projective homography via `cv2.findHomography(..., cv2.RANSAC, 5.0)`. Matrices are rejected if their determinant is degenerate, the lower-pitch quadrilateral flips across the horizon or explodes in area (`[20, 25000] m^2`), or median inlier reprojection error exceeds `4.5 m`.

Between pose keyframes, `cv2.calcOpticalFlowPyrLK` tracks up to 120 grass-masked corners and fits a 2D similarity transform (`cv2.estimateAffinePartial2D` with RANSAC threshold `3.0 px`), guarded by scale (`[0.85, 1.15]`), rotation (`<= 8 deg`), and translation (`<= 120 px`) bounds. The propagated matrix is updated as $H_t = H_{t-1} A^{-1}$ and blended with normalized exponential moving average smoothing ($\alpha = 0.35$).

### Trajectory Smoothing & Teleport Filtering

Player ground positions use an EMA warm-up ($\alpha = 0.4$) followed by a causal Savitzky-Golay filter (`window_length=7`, `polyorder=2`) once seven samples accumulate, using the filtered `t - 1` coordinate on window transition to avoid step spikes. Frame-to-frame player jumps exceeding `42.0 km/h` are rejected as tracker swaps or homography glitches, and accepted speeds are clamped to `38.5 km/h` (ball speeds reject jumps above `1.25 * 145.0 km/h` and clamp to `145.0 km/h`). Spatial area covered combines `scipy.spatial.ConvexHull` polygon area with a `1 m` visited-cell occupancy floor.

### Exact Subtended Goal Angle

Given shooter position $O = (o_x, o_y)$ and goalposts $P_1 = (x_g, 30.34)$ and $P_2 = (x_g, 37.66)$ (standard `7.32 m` goal width centered at `y = 34.0 m`), define $\vec{u}_1 = P_1 - O$ and $\vec{u}_2 = P_2 - O$. The exact subtended shooting angle is:

$$\theta = |\operatorname{atan2}(\vec{u}_1 \times \vec{u}_2, \vec{u}_1 \cdot \vec{u}_2)|$$

converted to degrees. Defenders inside the triangle $(O, P_1, P_2)$ are counted with exact 2D half-plane orientation tests (`count_defenders_in_cone`). On-target projection intersects the ray $O + t \vec{v}$ with $x = x_g$ and checks $y \in [30.34, 37.66]$.

### Hungarian Set-Piece Marking & Box Gap Extraction

When the ball stays below `4.5 km/h` near a corner (`<= 4.5 m`) or free-kick zone (`16.5-38.0 m` from the goal line), `SetPieceAnalyzer` runs:

1. **Free-kick wall compliance**: Projects outfield defenders onto the ball-to-goal unit vector (lateral half-width `3.5 m`, distance `0.5-16.0 m`) and flags violations when the closest wall defender stands under `9.0 m` (FIFA `9.15 m` rule tolerance).
2. **Bipartite marking assignment**: Builds the Euclidean distance matrix between attacking runners within `26.0 m` of the goal line and non-wall, non-GK defenders, solving optimal 1-to-1 matching via `scipy.optimize.linear_sum_assignment`. Unmatched attackers or pairs separated by more than `2.6 m` trigger `UNMARKED_ATTACKER`.
3. **Out-of-position checks**: Flags `GOAL_SIDE_ERROR` when a matched defender is more than `0.8 m` farther from the goal center than their mark, and `BROKEN_LINE_DEPTH` when a defender deviates more than `2.8 m` from the defensive line median depth.
4. **Connected-component box gaps**: Evaluates minimum distance to any defender on a `1.0 m` grid covering `|x - x_g| <= 15.0 m` and `y in [18.5, 50.0)`. Pixels with nearest defender distance above `3.6 m` are grouped via `scipy.ndimage.label`; connected components with area `>= 10.0 m^2` are reported as `DEFENSIVE_GAP` with equivalent radius $r = \sqrt{A / \pi}$.

### Live Player Rating Formula

`PlayerRatingsAndStatsAggregator` initializes each tracked player at `6.5` and updates deterministically, clamped to `[3.0, 10.0]`:

- `+1.40 * xg_total`
- `+0.45 * shots_on_target`
- `-0.12 * shots_off_target`
- `+0.35 * interceptions`
- `+(pass_accuracy_pct - 70.0) / 100.0 * 0.80` (applied when `passes_attempted >= 2`)
- `-0.35 * mistakes_total`

## Expected Goals (xG) Model Evaluation

Training data is pulled via `src/data_ml/pl_data_fetcher.py`:

- **StatsBomb Open Data PL 2015/16 (full season)**: `9,908` clean shots (`988` goals, `9.97%` goal rate; `91` penalties at `81.32%` conversion) with `freeze_frame` coordinates and `13,658` set-piece records across `380 / 380` matches.
- **football-data.co.uk (2023-24, 2024-25, 2025-26)**: `1,140` Premier League match records (`25` aggregated club rows across seasons).
- **Official Premier League FPL API (2025-26)**: `686` player rows and `20` team rows.

To prevent match-level leakage, splits use `GroupShuffleSplit` by `match_id` (`train`: `266` matches / `6,896` shots / `681` goals; `validation`: `57` matches / `1,452` shots / `147` goals; `test`: `57` matches / `1,560` shots / `160` goals). Missing `closest_defender_m` (`73` penalty shots) and `gk_distance_m` are retained using binary missingness indicators plus domain-informed imputation (`11.0 m` on penalties; training non-penalty median otherwise). Model selection uses lowest leak-free 5-fold `GroupKFold` CV Brier Score on the training split (`hgb_raw` CV Brier `0.07361 +- 0.00538`, ROC-AUC `0.7915 +- 0.0181`, Log-Loss `0.26221 +- 0.01718` vs logistic regression CV Brier `0.07395 +- 0.00516`).

### Full 380-Match Held-Out Test Results (`outputs/ml_diagnostics/ml_metrics.json`)

| Model | Test ROC-AUC [95% CI] | Test PR-AUC | Test Brier [95% CI] | Test Log-Loss | ECE (10-bin) | r vs StatsBomb xG | xG / Goals |
|---|---|---|---|---|---|---|---|
| `dummy_prior` | 0.5000 [0.5000, 0.5000] | 0.1026 | 0.09206 [0.07898, 0.10631] | 0.33076 | 0.00382 | N/A | 0.963 |
| `hgb_raw` (selected) | **0.7842** [0.7442, 0.8215] | 0.3922 | **0.07731** [0.06681, 0.08784] | **0.27247** | **0.00465** | **0.8914** | **0.988** |
| `logistic_regression` | 0.7813 [0.7429, 0.8196] | **0.3924** | 0.07731 [0.06675, 0.08777] | 0.27292 | 0.01099 | 0.8805 | 0.983 |
| `hgb_isotonic_calibrated` | 0.7794 [0.7405, 0.8174] | 0.3577 | 0.07850 [0.06779, 0.08941] | 0.28901 | 0.01609 | 0.8827 | 0.962 |

Operational metrics for the selected `hgb_raw` model:

- Training time: `18.73 s` (cached 380-match retrain)
- Serialized joblib size: `143.62 KB` (`data/models/pl_xg_model.joblib`)
- Single-shot inference latency: `1.183 ms` median (100 calls)
- Held-out test predicted xG vs actual goals: `158.01` vs `160` (`0.9876` ratio, MAE vs StatsBomb xG: `0.03247`)
- Penalty slice check (`n=15` test penalties): predicted mean xG `0.7762` vs StatsBomb reference `0.7835`
- Top permutation-importance features (test Log-Loss delta, all non-negative): `goal_angle_deg` (`+0.03208`), `gk_distance_m` (`+0.02115`), `defenders_in_cone` (`+0.01189`), `closest_defender_m` (`+0.01133`), `is_header` (`+0.00163`), `gk_distance_missing` (`+0.00051`), `distance_m` (`+0.00024`).

## Hardware Acceleration & GTX 1650 Benchmarks

`src/cv/accelerator.py` provides CUDA/cuDNN DLL registration for Windows `onnxruntime-gpu`, Turing GTX 16xx (`1630`/`1650`/`1660`) FP16 overflow guarding with empirical finiteness validation, ONNX export, and batched YOLO inference (`process_batch`). Because the HUD uses minimal under-foot arcs rather than body polygons, `FootballDetectorTracker` defaults to `extract_contours=False`, skipping the redundant `yolo11n-seg.pt` pass when the fine-tuned detector is active.

Measured on `NVIDIA GeForce GTX 1650` (`4096 MB` VRAM, Turing `sm_75`, `torch 2.14.1+cu126`, `onnxruntime-gpu 1.23.2`, `1920x1080` real broadcast footage `121364_0.mp4`, `36` measured frames + `4` warmup, `outputs/ml_diagnostics/gpu_benchmark.json`):

| Configuration | Device | Backend | Precision | Batch | Mean Latency (ms) | Throughput (FPS) | Speedup vs CPU 640 | Mean Detections | Peak PyTorch VRAM (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `cpu_pytorch_fp32_640` | `cpu` | `pytorch` | `fp32` | 1 | 679.0 | 1.47 | 1.00x | 20.33 | 0.0 |
| `cpu_pytorch_fp32_960` | `cpu` | `pytorch` | `fp32` | 1 | 1144.0 | 0.87 | 0.59x | 22.81 | 0.0 |
| `cuda_pytorch_640` | `cuda:0` | `pytorch` | `fp32` | 1 | **73.7** | **13.57** | **9.21x** | 20.33 | 330.7 |
| `cuda_pytorch_960_b1` | `cuda:0` | `pytorch` | `fp32` | 1 | 145.6 | 6.87 | 4.66x | 22.81 | 408.3 |
| `cuda_pytorch_960_b4` | `cuda:0` | `pytorch` | `fp32` | 4 | 138.5 | 7.22 | 4.90x (8.26x vs CPU 960) | 22.81 | 845.4 |
| `onnx_runtime_640` | `cuda:0` | `onnx` | `fp32` | 1 | 120.3 | 8.32 | 5.65x | 20.33 | 6.1 |

Exact detection parity (`20.33` at `640p`, `22.81` at `960p`) holds across CPU, CUDA PyTorch, and ONNX Runtime `CUDAExecutionProvider`.

## Player Re-Identification, Jersey OCR & Roster Matching

- **Multi-Stripe Re-ID (`src/cv/reid_ocr.py`)**: Uses `MobileNetV3-Small` on CUDA to extract 3 horizontal spatial stripes (head/hair `0-25%`, torso `25-65%`, shorts/socks/boots `65-100%`) concatenated with a 24-dim HSV head/boot histogram (`1752`-dim L2-normalized embedding; pure-OpenCV CIE-Lab/HSV fallback offline). New raw ByteTrack IDs are matched against dormant same-team identities using cosine similarity (`>= 0.62`) and spatial plausibility (`11.5 m/s * dt + 6.0 m`).
- **CUDA Jersey Number OCR (`JerseyDigitNet`)**: Preprocesses upper-back torso crops into `48x48x3` tensors (`[CLAHE luminance, border-normalized CIE-Lab jersey contrast, Sobel gradient magnitude]`) and predicts length (`{0, 1, 2}`) plus first/second digits (`1..99`). Trained on the GTX 1650 using 18,000 procedural multi-font synthetic crops with 25% hard negatives (`data/models/jersey_ocr_cnn.pt`), reaching `1.000` synthetic validation exact accuracy and `0.000` false-positive rate on blanks/sponsors. Temporal Bayesian voting (`min_votes=3`, `min_cum_conf=2.2`, `min_share=0.60`) enforces per-team uniqueness and emits retroactive `merge_identities()` events in `PlayerRatingsAndStatsAggregator`.
- **Premier League Squad Roster Mapping (`src/data_ml/roster_resolver.py`)**: Because the official FPL API omits `squad_number`, rosters and jersey numbers for all 20 Premier League clubs (`615` players) are fetched from the public ESPN `eng.1` API and cross-joined against `fpl_players_2025_26.csv` (`536/615` FPL-matched). Pass `--home-club ARS --away-club MCI` to resolve labels like `Saka #7` and `Haaland #9` directly onto the minimal HUD and Streamlit stats tables.

## Usage & CLI Reference (Windows PowerShell)

Setup environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Common commands:

```powershell
# 1. End-to-end pipeline: download assets, train xG (default 380 SB matches), analyze showcase & broadcast clips
.\.venv\Scripts\python.exe main.py run-all --max-frames 200

# 2. Fetch Premier League datasets and retrain calibrated xG model only
.\.venv\Scripts\python.exe main.py fetch-and-train --max-sb-matches 380 --force-refresh

# 3. Analyze any local match video file (.mp4)
.\.venv\Scripts\python.exe main.py analyze --video data/videos/0bfacc_0.mp4 --out-prefix outputs/real_match --max-frames 200

# 4. Live desktop screen capture with OpenCV HUD overlay (press 'q' or Esc to stop)
.\.venv\Scripts\python.exe main.py live --source screen --region 0,0,1280,720 --detect-every 2 --imgsz 640

# 5. Live headless capture recording an H.264 clip and updating outputs/live_telemetry.json
.\.venv\Scripts\python.exe main.py live --source screen --region 0,0,1280,720 --headless --max-frames 300 --out-video outputs/live_capture.mp4

# 6. Export match summary JSON to BigQuery-ready NDJSON tables (local only)
.\.venv\Scripts\python.exe main.py export-warehouse --summary outputs/pl_4phase_summary.json --out-dir outputs/warehouse

# 7. Launch the 6-tab Streamlit analytics dashboard
.\.venv\Scripts\streamlit.exe run app.py

# 8. Run hardware inference benchmark (CPU vs CUDA vs ONNX Runtime)
.\.venv\Scripts\python.exe main.py benchmark --video data/videos/121364_0.mp4 --frames 36 --warmup 4

# 9. Run automated pytest verification suite
.\.venv\Scripts\pytest.exe -v
```

## BigQuery & Cloud Storage Analytics

`src/cloud/gcp_warehouse.py` normalizes any match summary JSON into five day-partitioned (`DATE(ingested_at)`) and clustered BigQuery tables defined in [sql/bigquery_ddl_and_analytics.sql](sql/bigquery_ddl_and_analytics.sql):

| Table | Clustering Keys | Description |
|---|---|---|
| `matches` | `match_id` | One row per match run with metadata, possession, xG, line metrics, and mistake totals |
| `frame_telemetry` | `match_id` | Per-frame line heights, back-line widths, ball speed, possession, and cumulative xG |
| `shot_events` | `match_id, team_id` | Shot coordinates, speed, distance, goal angle, cone density, xG, and mistake summaries |
| `set_piece_events` | `match_id` | Corner/free-kick locations, 9.15m wall compliance, unmarked counts, and peak box gap area |
| `player_match_stats` | `match_id, team_id` | Distance, sprints, top speed, hull area, passing, shooting, xG, mistakes, and live ratings |

Four analytical SQL views are included:

1. `v_team_compactness_vs_xg`: Joins team-level average/min/max line height and back-line width (with pitch width occupancy ratio vs `68.0 m`) against shots and xG.
2. `v_shot_xg_calibration`: Buckets shots by distance zone (`0-11`, `11-18`, `18-25`, `25+ m`) and goal-angle band (`<18`, `18-30`, `30+ deg`) to audit on-target rate, xG, and defensive pressure.
3. `v_set_piece_defensive_exposure`: Summarizes free-kick 9.15m wall compliance rates, average/max unmarked attackers, peak gap area (`m^2`), and out-of-position counts.
4. `v_player_physical_and_error_summary`: Computes high-intensity distance share, mistakes per 100 touches, and within-match `DENSE_RANK()` rating order.

Optional GCP upload setup:

```powershell
# Uncomment google-cloud-bigquery and google-cloud-storage in requirements.txt, then install:
.\.venv\Scripts\python.exe -m pip install google-cloud-bigquery google-cloud-storage

# Authenticate Application Default Credentials
gcloud auth application-default login

# Export locally and load via optional GCS staging bucket into BigQuery
.\.venv\Scripts\python.exe main.py export-warehouse `
  --summary outputs/pl_4phase_summary.json `
  --out-dir outputs/warehouse `
  --project-id YOUR_GCP_PROJECT_ID `
  --dataset pl_tactical_warehouse `
  --bucket YOUR_GCS_BUCKET
```

## Engineering Trade-offs & Known Limitations

- **CPU vs CUDA throughput**: Dual YOLO inference (`yolo11n-seg.pt` + pitch pose model) runs substantially faster on CUDA GPUs than on CPU. `main.py live` mitigates CPU cost with frame-strided detection (`--detect-every 2`), configurable `--imgsz`, and velocity-based box shifting between detector frames, trading minor short-horizon lag for higher overlay FPS.
- **Single-camera occlusion bounds**: Broadcast footage is monocular. Tightly packed penalty-box crowds during corners obscure feet and the ball, causing temporary ID switches, occluded ball segments (partially bridged by Kalman interpolation), and noisy jersey color crops.
- **Broadcast camera cuts and non-wide angles**: Instant replays, crowd close-ups, and rapid pan cuts violate the planar pitch assumption. Homography validation guards reject degenerate transforms, and LK optical flow resets on pose keyframes, but non-tactical camera cuts temporarily pause accurate metric projection.
- **StatsBomb penalty sample size & missing freeze-frames**: Across the full 380-match open dataset, `91` penalties occur (`74` scored, `81.32%`), and StatsBomb omits `shot.freeze_frame` on `73` of them. Contextual imputation (`11.0 m`) and explicit missingness indicators preserve these shots cleanly, yielding a held-out test penalty mean xG of `0.7762` (close to StatsBomb's `0.7835`).
- **Domain shift & static covariates**: StatsBomb Open Data Premier League covers the 2015/16 season; modern shot locations (fewer low-value long shots) shift base rates relative to 2023-26 benchmarks. Dynamic variables such as shooter velocity, defensive closing speed, shot height, and goalkeeper dive reach are absent from 2D freeze-frames and are natural extensions from CV tracking.

## License

Released under the [MIT License](LICENSE).
