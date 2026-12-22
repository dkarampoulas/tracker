-- BigQuery Standard SQL DDL and tactical analytics views for Premier League Match Tracker.
-- Replace <PROJECT_ID> with your GCP project ID before execution.

CREATE SCHEMA IF NOT EXISTS `<PROJECT_ID>.pl_tactical_warehouse`
OPTIONS (location = 'EU');

CREATE TABLE IF NOT EXISTS `<PROJECT_ID>.pl_tactical_warehouse.matches` (
  match_id STRING NOT NULL,
  ingested_at TIMESTAMP NOT NULL,
  source_video STRING,
  mode STRING,
  fps FLOAT64,
  width INT64,
  height INT64,
  total_source_frames INT64,
  output_frames INT64,
  duration_s FLOAT64,
  replay_events_inserted INT64,
  team_a_name STRING,
  team_b_name STRING,
  possession_a_pct FLOAT64,
  possession_b_pct FLOAT64,
  xg_a FLOAT64,
  xg_b FLOAT64,
  shots_total INT64,
  shots_on_target_total INT64,
  shots_off_target_total INT64,
  avg_line_height_m FLOAT64,
  avg_back_line_width_m FLOAT64,
  peak_ball_speed_kmh FLOAT64,
  set_pieces_detected INT64,
  total_mistakes INT64,
  xg_model_loaded BOOL
)
PARTITION BY DATE(ingested_at)
CLUSTER BY match_id;

CREATE TABLE IF NOT EXISTS `<PROJECT_ID>.pl_tactical_warehouse.frame_telemetry` (
  match_id STRING NOT NULL,
  ingested_at TIMESTAMP NOT NULL,
  frame_idx INT64 NOT NULL,
  timestamp_s FLOAT64,
  mode STRING,
  line_height_team_0_m FLOAT64,
  line_height_team_1_m FLOAT64,
  back_line_width_team_0_m FLOAT64,
  back_line_width_team_1_m FLOAT64,
  ball_speed_kmh FLOAT64,
  ball_speed_mps FLOAT64,
  possession_a_pct FLOAT64,
  possession_b_pct FLOAT64,
  xg_a FLOAT64,
  xg_b FLOAT64
)
PARTITION BY DATE(ingested_at)
CLUSTER BY match_id;

CREATE TABLE IF NOT EXISTS `<PROJECT_ID>.pl_tactical_warehouse.shot_events` (
  match_id STRING NOT NULL,
  ingested_at TIMESTAMP NOT NULL,
  shot_id INT64 NOT NULL,
  frame_idx INT64,
  timestamp_s FLOAT64,
  team_id INT64,
  shooter_id INT64,
  origin_x_m FLOAT64,
  origin_y_m FLOAT64,
  shot_speed_kmh FLOAT64,
  distance_m FLOAT64,
  goal_angle_deg FLOAT64,
  closest_defender_id INT64,
  closest_defender_m FLOAT64,
  defenders_in_cone INT64,
  on_target BOOL,
  xg FLOAT64,
  mistake_count INT64,
  mistake_types_csv STRING,
  mistake_summary_gr STRING
)
PARTITION BY DATE(ingested_at)
CLUSTER BY match_id, team_id;

CREATE TABLE IF NOT EXISTS `<PROJECT_ID>.pl_tactical_warehouse.set_piece_events` (
  match_id STRING NOT NULL,
  ingested_at TIMESTAMP NOT NULL,
  event_id INT64 NOT NULL,
  frame_idx INT64,
  timestamp_s FLOAT64,
  set_piece_type STRING,
  attacking_team INT64,
  taker_id INT64,
  ball_x_m FLOAT64,
  ball_y_m FLOAT64,
  ball_to_goal_m FLOAT64,
  wall_distance_m FLOAT64,
  wall_compliant_915m BOOL,
  unmarked_count INT64,
  defensive_gap_count INT64,
  max_gap_area_m2 FLOAT64,
  out_of_position_count INT64,
  mistake_count INT64
)
PARTITION BY DATE(ingested_at)
CLUSTER BY match_id;

CREATE TABLE IF NOT EXISTS `<PROJECT_ID>.pl_tactical_warehouse.player_match_stats` (
  match_id STRING NOT NULL,
  ingested_at TIMESTAMP NOT NULL,
  track_id INT64 NOT NULL,
  team_id INT64,
  display_name STRING,
  total_distance_m FLOAT64,
  high_intensity_m FLOAT64,
  sprint_count INT64,
  top_speed_kmh FLOAT64,
  area_covered_m2 FLOAT64,
  touches INT64,
  passes_attempted INT64,
  passes_completed INT64,
  pass_accuracy_pct FLOAT64,
  shots_total INT64,
  shots_on_target INT64,
  shots_off_target INT64,
  shot_accuracy_pct FLOAT64,
  xg_total FLOAT64,
  interceptions INT64,
  mistakes_total INT64,
  live_rating FLOAT64
)
PARTITION BY DATE(ingested_at)
CLUSTER BY match_id, team_id;

CREATE OR REPLACE VIEW `<PROJECT_ID>.pl_tactical_warehouse.v_team_compactness_vs_xg` AS
WITH team_frames AS (
  SELECT
    match_id,
    0 AS team_id,
    line_height_team_0_m AS line_height_m,
    back_line_width_team_0_m AS back_line_width_m,
    ball_speed_kmh
  FROM `<PROJECT_ID>.pl_tactical_warehouse.frame_telemetry`
  UNION ALL
  SELECT
    match_id,
    1 AS team_id,
    line_height_team_1_m AS line_height_m,
    back_line_width_team_1_m AS back_line_width_m,
    ball_speed_kmh
  FROM `<PROJECT_ID>.pl_tactical_warehouse.frame_telemetry`
),
frame_agg AS (
  SELECT
    match_id,
    team_id,
    COUNT(*) AS sample_frames,
    ROUND(AVG(line_height_m), 2) AS avg_line_height_m,
    ROUND(MIN(line_height_m), 2) AS min_line_height_m,
    ROUND(MAX(line_height_m), 2) AS max_line_height_m,
    ROUND(AVG(back_line_width_m), 2) AS avg_back_line_width_m,
    ROUND(MAX(back_line_width_m), 2) AS max_back_line_width_m,
    ROUND(AVG(ball_speed_kmh), 2) AS avg_ball_speed_kmh
  FROM team_frames
  WHERE line_height_m IS NOT NULL OR back_line_width_m IS NOT NULL
  GROUP BY match_id, team_id
),
shot_agg AS (
  SELECT
    match_id,
    team_id,
    COUNT(*) AS shots_for,
    SUM(IF(on_target, 1, 0)) AS shots_on_target_for,
    ROUND(SUM(xg), 3) AS total_xg_for
  FROM `<PROJECT_ID>.pl_tactical_warehouse.shot_events`
  GROUP BY match_id, team_id
)
SELECT
  m.match_id,
  fa.team_id,
  IF(fa.team_id = 0, m.team_a_name, m.team_b_name) AS team_name,
  IF(fa.team_id = 0, m.possession_a_pct, m.possession_b_pct) AS possession_pct,
  IF(fa.team_id = 0, m.xg_a, m.xg_b) AS team_xg,
  IF(fa.team_id = 0, m.xg_b, m.xg_a) AS opponent_xg,
  COALESCE(sa.shots_for, 0) AS shots_for,
  COALESCE(sa.shots_on_target_for, 0) AS shots_on_target_for,
  COALESCE(sa.total_xg_for, 0.0) AS event_xg_sum,
  fa.sample_frames,
  fa.avg_line_height_m,
  fa.min_line_height_m,
  fa.max_line_height_m,
  fa.avg_back_line_width_m,
  fa.max_back_line_width_m,
  ROUND(SAFE_DIVIDE(fa.avg_back_line_width_m, 68.0), 3) AS pitch_width_occupancy_ratio,
  fa.avg_ball_speed_kmh
FROM frame_agg fa
JOIN `<PROJECT_ID>.pl_tactical_warehouse.matches` m
  ON fa.match_id = m.match_id
LEFT JOIN shot_agg sa
  ON fa.match_id = sa.match_id
 AND fa.team_id = sa.team_id;

CREATE OR REPLACE VIEW `<PROJECT_ID>.pl_tactical_warehouse.v_shot_xg_calibration` AS
SELECT
  match_id,
  team_id,
  CASE
    WHEN distance_m < 11.0 THEN '00_to_11m_close'
    WHEN distance_m < 18.0 THEN '11_to_18m_box'
    WHEN distance_m < 25.0 THEN '18_to_25m_edge'
    ELSE '25m_plus_long'
  END AS distance_band,
  CASE
    WHEN goal_angle_deg >= 30.0 THEN 'wide_angle_30_plus'
    WHEN goal_angle_deg >= 18.0 THEN 'mid_angle_18_to_30'
    ELSE 'narrow_angle_lt_18'
  END AS angle_band,
  COUNT(*) AS shots,
  SUM(IF(on_target, 1, 0)) AS shots_on_target,
  ROUND(SAFE_DIVIDE(SUM(IF(on_target, 1, 0)), COUNT(*)), 3) AS on_target_rate,
  ROUND(SUM(xg), 3) AS sum_xg,
  ROUND(AVG(xg), 3) AS avg_xg,
  ROUND(AVG(shot_speed_kmh), 2) AS avg_shot_speed_kmh,
  ROUND(AVG(closest_defender_m), 2) AS avg_closest_defender_m,
  ROUND(AVG(defenders_in_cone), 2) AS avg_defenders_in_cone,
  ROUND(AVG(mistake_count), 2) AS avg_defensive_mistakes_per_shot
FROM `<PROJECT_ID>.pl_tactical_warehouse.shot_events`
GROUP BY match_id, team_id, distance_band, angle_band;

CREATE OR REPLACE VIEW `<PROJECT_ID>.pl_tactical_warehouse.v_set_piece_defensive_exposure` AS
SELECT
  match_id,
  set_piece_type,
  attacking_team,
  COUNT(*) AS set_piece_count,
  ROUND(AVG(ball_to_goal_m), 2) AS avg_ball_to_goal_m,
  ROUND(AVG(wall_distance_m), 2) AS avg_wall_distance_m,
  ROUND(
    SAFE_DIVIDE(
      SUM(IF(wall_compliant_915m IS TRUE, 1, 0)),
      NULLIF(SUM(IF(wall_compliant_915m IS NOT NULL, 1, 0)), 0)
    ),
    3
  ) AS wall_compliance_915m_rate,
  ROUND(AVG(unmarked_count), 2) AS avg_unmarked_attackers,
  MAX(unmarked_count) AS max_unmarked_attackers,
  ROUND(AVG(defensive_gap_count), 2) AS avg_defensive_gaps,
  ROUND(MAX(max_gap_area_m2), 2) AS peak_gap_area_m2,
  ROUND(AVG(out_of_position_count), 2) AS avg_out_of_position_defenders,
  SUM(mistake_count) AS total_set_piece_mistakes
FROM `<PROJECT_ID>.pl_tactical_warehouse.set_piece_events`
GROUP BY match_id, set_piece_type, attacking_team;

CREATE OR REPLACE VIEW `<PROJECT_ID>.pl_tactical_warehouse.v_player_physical_and_error_summary` AS
SELECT
  p.match_id,
  p.track_id,
  p.team_id,
  CASE
    WHEN p.team_id = 0 THEN m.team_a_name
    WHEN p.team_id = 1 THEN m.team_b_name
    ELSE 'REF'
  END AS team_name,
  p.display_name,
  ROUND(p.total_distance_m, 2) AS total_distance_m,
  ROUND(p.high_intensity_m, 2) AS high_intensity_m,
  ROUND(SAFE_DIVIDE(p.high_intensity_m, NULLIF(p.total_distance_m, 0.0)), 3) AS high_intensity_share,
  p.sprint_count,
  ROUND(p.top_speed_kmh, 2) AS top_speed_kmh,
  ROUND(p.area_covered_m2, 2) AS area_covered_m2,
  p.touches,
  p.passes_attempted,
  p.passes_completed,
  ROUND(p.pass_accuracy_pct, 1) AS pass_accuracy_pct,
  p.shots_total,
  p.shots_on_target,
  p.shots_off_target,
  ROUND(p.shot_accuracy_pct, 1) AS shot_accuracy_pct,
  ROUND(p.xg_total, 3) AS xg_total,
  p.interceptions,
  p.mistakes_total,
  ROUND(SAFE_DIVIDE(p.mistakes_total * 100.0, NULLIF(p.touches, 0)), 2) AS mistakes_per_100_touches,
  ROUND(p.live_rating, 2) AS live_rating,
  DENSE_RANK() OVER (PARTITION BY p.match_id ORDER BY p.live_rating DESC, p.mistakes_total ASC) AS match_rating_rank
FROM `<PROJECT_ID>.pl_tactical_warehouse.player_match_stats` p
JOIN `<PROJECT_ID>.pl_tactical_warehouse.matches` m
  ON p.match_id = m.match_id;
