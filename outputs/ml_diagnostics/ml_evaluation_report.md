# Premier League Match Tracker - Expected Goals (xG) ML Evaluation Report

*Generated UTC: `2026-12-22T12:26:59.696311+00:00` | scikit-learn `1.7.2`*

## 1. Executive Summary & Recommendation

We trained, calibrated, and audited a Premier League Expected Goals (xG) pipeline across **9,908 real shots** from **380 matches** (data provenance: `statsbomb_open_data_pl_2015_16`). All preprocessing, imputation, model fitting, and probability calibration respected **strict match-level group isolation** (`GroupShuffleSplit` by `match_id`).

- **Selected Production Model**: `hgb_raw`
- **Held-out Test ROC-AUC**: `0.7842 [0.7442, 0.8215]` (vs Dummy `0.5`, Logistic Regression `0.7813`)
- **Held-out Test PR-AUC**: `0.3922 [0.3178, 0.4673]` (goal base rate `0.103`)
- **Held-out Test Brier Score**: `0.0773 [0.0668, 0.0878]` (lower is better; vs Dummy `0.09206`, LR `0.07731`)
- **Held-out Test Log-Loss**: `0.2725 [0.2410, 0.3045]` (lower is better; vs Dummy `0.33076`, LR `0.27292`)
- **Agreement vs StatsBomb xG**: Pearson `r = 0.8914`, MAE `0.03247`
- **Total Predicted xG vs Actual Goals (Test)**: `158.01` xG vs `160` goals (ratio `0.9876`)
- **Operational Footprint**: `143.6 KB` joblib bundle, `1.183 ms` per shot inference.

## 2. Data Audit, Schema & Missingness Handling

- **Raw records**: `9,908` shots across `380` matches (`0` potential duplicate rows flagged; retained as distinct match events unless invalid).
- **Dropped invalid rows**: `0` (target missing/invalid: `0`, core geometry missing: `0`, negative distance/count: `0`, out-of-bounds coords: `0`).
- **Clean dataset**: `9,908` shots, `988` goals (`9.97%` conversion rate).

### Raw Missingness Audit

| Column | Missing Count | Missing % | Handling Strategy |
|---|---:|---:|---|
| `closest_defender_m` | 73 | 0.74% | Retain + `closest_defender_missing` indicator; impute `11.0m` on Penalties, train non-penalty median otherwise |
| `gk_distance_m` | 86 | 0.87% | Retain + `gk_distance_missing` indicator; impute `11.0m` on Penalties, train non-penalty median otherwise |

**Why retain & contextually impute instead of dropping?** In StatsBomb Open Data, penalties routinely omit `shot.freeze_frame`, leaving `closest_defender_m` and `gk_distance_m` as `NaN`. Dropping those rows would discard nearly all penalties and destroy high-xG calibration. Adding binary missingness indicators plus domain-correct imputation (`11.0m` penalty spot-to-goal-line distance on penalties; training-split non-penalty median otherwise) preserves signal without introducing leakage.

### Missingness & Volume by Play Pattern (Clean Set)

| Play Pattern | Shots | `closest_defender_m` Missing | `gk_distance_m` Missing |
|---|---:|---:|---:|
| From Corner | 1669 | 0 | 5 |
| From Free Kick | 1830 | 0 | 1 |
| Open Play | 6307 | 0 | 7 |
| Other | 11 | 0 | 0 |
| Penalty | 91 | 73 | 73 |

## 3. Leakage-Free Split & Cross-Validation

| Split | Matches | Shots | Goals | Goal Rate |
|---|---:|---:|---:|---:|
| Train | 266 | 6896 | 681 | 9.88% |
| Validation | 57 | 1452 | 147 | 10.12% |
| Test | 57 | 1560 | 160 | 10.26% |

Match-ID overlap checks passed (`train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`). Medians, `StandardScaler`, and `OneHotEncoder` were fitted strictly on the **training** split. Post-hoc calibration (`CalibratedClassifierCV(..., method="isotonic")` and sigmoid comparison) was fitted strictly on the **validation** split.

### 5-Fold `GroupKFold` CV on Training Split (Pre-Calibration Stability)

| Model | ROC-AUC (mean ± std) | PR-AUC (mean ± std) | Brier Score (mean ± std) | Log-Loss (mean ± std) |
|---|---:|---:|---:|---:|
| `dummy_prior` | 0.5000 ± 0.0000 | 0.0988 ± 0.0052 | 0.08902 ± 0.00419 | 0.32242 ± 0.01157 |
| `logistic_regression` | 0.7942 ± 0.0141 | 0.4011 ± 0.0344 | 0.07395 ± 0.00516 | 0.26223 ± 0.01614 |
| `hgb_raw` | 0.7915 ± 0.0181 | 0.4037 ± 0.0300 | 0.07361 ± 0.00538 | 0.26221 ± 0.01718 |

## 4. Model Comparison - Held-Out Test Set (95% Bootstrap CIs, `n_boot=1000`)

| Model | ROC-AUC [95% CI] | PR-AUC [95% CI] | Brier Score [95% CI] | Log-Loss [95% CI] | ECE | Pearson r vs SB xG | MAE vs SB xG | xG / Goals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dummy_prior` | 0.5000 [0.5000, 0.5000] | 0.1026 [0.0872, 0.1180] | 0.0921 [0.0797, 0.1044] | 0.3308 [0.2967, 0.3648] | 0.0038 | None | None | 0.963 |
| `logistic_regression` | 0.7813 [0.7429, 0.8196] | 0.3924 [0.3183, 0.4645] | 0.0773 [0.0670, 0.0879] | 0.2729 [0.2422, 0.3040] | 0.0110 | 0.8845 | 0.03397 | 0.995 |
| `hgb_raw` | 0.7842 [0.7442, 0.8215] | 0.3922 [0.3178, 0.4673] | 0.0773 [0.0668, 0.0878] | 0.2725 [0.2410, 0.3045] | 0.0046 | 0.8914 | 0.03247 | 0.988 |
| `hgb_sigmoid_calibrated` | 0.7842 [0.7442, 0.8215] | 0.3922 [0.3178, 0.4673] | 0.0776 [0.0671, 0.0882] | 0.2731 [0.2410, 0.3067] | 0.0112 | 0.8927 | 0.03425 | 1.001 |
| `hgb_isotonic_calibrated` | 0.7794 [0.7405, 0.8174] | 0.3577 [0.2892, 0.4309] | 0.0785 [0.0679, 0.0891] | 0.2890 [0.2506, 0.3284] | 0.0161 | 0.8827 | 0.03738 | 0.997 |

### Validation Split Check (Calibration Method Selection)

| Model | Val Brier | Val Log-Loss | Val ECE | Val ROC-AUC |
|---|---:|---:|---:|---:|
| `dummy_prior` | 0.09100 | 0.32783 | 0.0025 | 0.5 |
| `logistic_regression` | 0.07155 | 0.25530 | 0.0122 | 0.8043 |
| `hgb_raw` | 0.07090 | 0.25239 | 0.0108 | 0.8162 |
| `hgb_sigmoid_calibrated` | 0.07063 | 0.25143 | 0.0082 | 0.8162 |
| `hgb_isotonic_calibrated` | 0.06888 | 0.24267 | 0.0000 | 0.8265 |

> **Calibration & Selection Note**: Selecting a post-hoc isotonic calibrator on the *same* validation split it was fitted on creates severe in-sample optimism bias (validation set here holds only `147` goals across `57` matches). Therefore, model selection uses **leak-free 5-fold `GroupKFold` CV Brier Score on the training split** (tie-break: CV Log-Loss), while validation-fitted isotonic and Platt sigmoid calibrators are still evaluated honestly on the held-out test set above.

## 5. Slice-Based Error Analysis (Held-Out Test Set)

### By Play Pattern

| Slice | Shots | Goals | Actual Rate | Mean Pred xG | Diff (Pred-Actual) | SB xG Mean | Brier | Log-Loss | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Open Play | 1013 | 95 | 0.0938 | 0.1023 | +0.0085 | 0.0995 | 0.07610 | 0.26525 | 0.7873 |
| From Corner | 245 | 22 | 0.0898 | 0.0796 | -0.0102 | 0.0913 | 0.07153 | 0.25951 | 0.7503 |
| From Free Kick | 285 | 30 | 0.1053 | 0.0812 | -0.0240 | 0.0757 | 0.08916 | 0.31432 | 0.7145 |
| Penalty | 15 | 13 | 0.8667 | 0.7762 | -0.0904 | 0.7835 | 0.03783 | 0.20515 | 1.0000 |
| Other | 2 | 0 | 0.0000 | 0.0579 | +0.0579 | 0.0498 | 0.00388 | 0.05990 | N/A |

### By Distance Zone

| Slice | Shots | Goals | Actual Rate | Mean Pred xG | Diff (Pred-Actual) | SB xG Mean | Brier | Log-Loss | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Inside Box (<=16.5m) | 824 | 133 | 0.1614 | 0.1588 | -0.0026 | 0.1566 | 0.11536 | 0.38370 | 0.7319 |
| Outside Box (>16.5m) | 736 | 27 | 0.0367 | 0.0369 | +0.0002 | 0.0373 | 0.03471 | 0.14794 | 0.7312 |

### By Body Part

| Slice | Shots | Goals | Actual Rate | Mean Pred xG | Diff (Pred-Actual) | SB xG Mean | Brier | Log-Loss | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Foot / Other (is_header=0) | 1302 | 126 | 0.0968 | 0.0974 | +0.0006 | 0.0983 | 0.07182 | 0.25564 | 0.7989 |
| Header (is_header=1) | 258 | 34 | 0.1318 | 0.1209 | -0.0109 | 0.1106 | 0.10502 | 0.35740 | 0.7074 |

## 6. Feature Interpretability (Permutation Importance on Test Log-Loss)

| Feature | Mean Δ Log-Loss Increase | Std |
|---|---:|---:|
| `num__goal_angle_deg` | +0.03208 | 0.00288 |
| `num__gk_distance_m` | +0.02115 | 0.00278 |
| `num__defenders_in_cone` | +0.01189 | 0.00190 |
| `num__closest_defender_m` | +0.01133 | 0.00177 |
| `bin__is_header` | +0.00163 | 0.00138 |
| `bin__gk_distance_missing` | +0.00051 | 0.00012 |
| `num__distance_m` | +0.00024 | 0.00053 |
| `cat__play_pattern_Open Play` | +0.00016 | 0.00052 |
| `cat__play_pattern_From Corner` | +0.00008 | 0.00024 |
| `bin__closest_defender_missing` | +0.00000 | 0.00000 |
| `cat__play_pattern_From Free Kick` | +0.00000 | 0.00001 |
| `cat__play_pattern_Penalty` | +0.00000 | 0.00000 |
| `cat__play_pattern_Other` | +0.00000 | 0.00000 |

## 7. Operational Trade-Offs

- **Bundle size**: `143.6 KB` (`data/models/pl_xg_model.joblib`)
- **Training time**: `18.73 s`
- **Single-shot inference latency**: `1.183 ms` (median across 100 calls)
- **Real-time viability**: ~1.18 ms per shot - invoked only on detected shot events (not every frame), adding negligible overhead to video pipelines.

## 8. Premier League Club Tactical Benchmarks & FPL Context

Top 8 clubs by goals/match across `2023-24, 2024-25, 2025-26` (`football_data_co_uk`):

| Club | Matches | Goals/M | Shots/M | SoT/M | Corners/M | Fouls/M | Shot Conv % | SoT % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Man City | 114 | 2.15 | 16.60 | 6.14 | 6.86 | 8.25 | 12.95% | 37.00% |
| Liverpool | 114 | 2.06 | 17.77 | 5.99 | 6.77 | 11.18 | 11.60% | 33.71% |
| Arsenal | 114 | 2.03 | 15.40 | 5.27 | 6.34 | 10.37 | 13.15% | 34.23% |
| Newcastle | 114 | 1.81 | 13.75 | 4.94 | 5.63 | 10.22 | 13.15% | 35.93% |
| Chelsea | 114 | 1.75 | 14.51 | 5.24 | 5.88 | 11.46 | 12.03% | 36.09% |
| Aston Villa | 114 | 1.67 | 12.99 | 4.65 | 5.83 | 10.51 | 12.83% | 35.79% |
| Tottenham | 114 | 1.63 | 13.29 | 4.82 | 6.02 | 11.70 | 12.28% | 36.24% |
| Brentford | 114 | 1.55 | 11.57 | 4.41 | 4.75 | 9.59 | 13.42% | 38.13% |

Top 8 FPL players by Expected Goal Involvements (`fpl_official_api`):

| Player | Club | Pos | Min | Goals | xG | Assists | xA | xGI |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Haaland | Man City | FWD | 1429 | 15 | 12.68 | 0 | 1.08 | 13.76 |
| Calvert-Lewin | Leeds | FWD | 1389 | 9 | 10.13 | 2 | 0.75 | 10.88 |
| B.Fernandes | Man Utd | MID | 1350 | 7 | 6.37 | 4 | 4.31 | 10.68 |
| Barry | Everton | FWD | 1332 | 7 | 9.35 | 2 | 0.51 | 9.86 |
| Mbeumo | Man Utd | MID | 1246 | 5 | 6.80 | 2 | 2.49 | 9.29 |
| Groß | Brighton | MID | 1420 | 6 | 4.57 | 6 | 4.29 | 8.86 |
| Isak | Liverpool | FWD | 1229 | 7 | 8.16 | 1 | 0.65 | 8.81 |
| Gibbs-White | Nott'm Forest | MID | 1350 | 3 | 5.12 | 4 | 3.67 | 8.79 |

## 9. Diagnostic Artifacts & Limitations

- [xg_calibration_and_roc.png](xg_calibration_and_roc.png) - ROC, Precision-Recall, and Reliability Calibration Curves
- [xg_spatial_pitch_surface.png](xg_spatial_pitch_surface.png) - Half-pitch xG probability contour surface with held-out test shots
- [pl_team_benchmarks.png](pl_team_benchmarks.png) - Premier League shots, SoT, conversion, corners, and fouls benchmarks
- [ml_metrics.json](ml_metrics.json) - Machine-readable full metrics, CIs, audit, and slices

**Key Limitations**:
1. Spatial freeze-frame training data originates from StatsBomb's open 2015/16 Premier League season; modern shot selection volume (fewer long shots, higher box density) shifts base rates modestly compared to 2023-26 matches.
2. Rare shot slices (penalties, direct free kicks) still have fewer events than open play across 380 matches, keeping CIs wider on those subsets.
3. Shooter velocity, defensive closing speed, shot height/impact speed, and exact goalkeeper dive reach are absent from static 2D freeze-frames; downstream CV telemetry can feed richer dynamic covariates in future iterations.
