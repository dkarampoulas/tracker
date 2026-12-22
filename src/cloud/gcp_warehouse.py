"""Normalized BigQuery/GCS warehouse exporter for Premier League tactical match summaries."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_TABLE_SCHEMAS: dict[str, list[dict[str, str]]] = {
    "matches": [
        {"name": "match_id", "type": "STRING", "mode": "REQUIRED"},
        {"name": "ingested_at", "type": "TIMESTAMP", "mode": "REQUIRED"},
        {"name": "source_video", "type": "STRING", "mode": "NULLABLE"},
        {"name": "mode", "type": "STRING", "mode": "NULLABLE"},
        {"name": "fps", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "width", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "height", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "total_source_frames", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "output_frames", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "duration_s", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "replay_events_inserted", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "team_a_name", "type": "STRING", "mode": "NULLABLE"},
        {"name": "team_b_name", "type": "STRING", "mode": "NULLABLE"},
        {"name": "possession_a_pct", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "possession_b_pct", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "xg_a", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "xg_b", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "shots_total", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "shots_on_target_total", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "shots_off_target_total", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "avg_line_height_m", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "avg_back_line_width_m", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "peak_ball_speed_kmh", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "set_pieces_detected", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "total_mistakes", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "xg_model_loaded", "type": "BOOLEAN", "mode": "NULLABLE"},
    ],
    "frame_telemetry": [
        {"name": "match_id", "type": "STRING", "mode": "REQUIRED"},
        {"name": "ingested_at", "type": "TIMESTAMP", "mode": "REQUIRED"},
        {"name": "frame_idx", "type": "INTEGER", "mode": "REQUIRED"},
        {"name": "timestamp_s", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "mode", "type": "STRING", "mode": "NULLABLE"},
        {"name": "line_height_team_0_m", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "line_height_team_1_m", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "back_line_width_team_0_m", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "back_line_width_team_1_m", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "ball_speed_kmh", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "ball_speed_mps", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "possession_a_pct", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "possession_b_pct", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "xg_a", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "xg_b", "type": "FLOAT", "mode": "NULLABLE"},
    ],
    "shot_events": [
        {"name": "match_id", "type": "STRING", "mode": "REQUIRED"},
        {"name": "ingested_at", "type": "TIMESTAMP", "mode": "REQUIRED"},
        {"name": "shot_id", "type": "INTEGER", "mode": "REQUIRED"},
        {"name": "frame_idx", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "timestamp_s", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "team_id", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "shooter_id", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "origin_x_m", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "origin_y_m", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "shot_speed_kmh", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "distance_m", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "goal_angle_deg", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "closest_defender_id", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "closest_defender_m", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "defenders_in_cone", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "on_target", "type": "BOOLEAN", "mode": "NULLABLE"},
        {"name": "xg", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "mistake_count", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "mistake_types_csv", "type": "STRING", "mode": "NULLABLE"},
        {"name": "mistake_summary", "type": "STRING", "mode": "NULLABLE"},
    ],
    "set_piece_events": [
        {"name": "match_id", "type": "STRING", "mode": "REQUIRED"},
        {"name": "ingested_at", "type": "TIMESTAMP", "mode": "REQUIRED"},
        {"name": "event_id", "type": "INTEGER", "mode": "REQUIRED"},
        {"name": "frame_idx", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "timestamp_s", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "set_piece_type", "type": "STRING", "mode": "NULLABLE"},
        {"name": "attacking_team", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "taker_id", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "ball_x_m", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "ball_y_m", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "ball_to_goal_m", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "wall_distance_m", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "wall_compliant_915m", "type": "BOOLEAN", "mode": "NULLABLE"},
        {"name": "unmarked_count", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "defensive_gap_count", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "max_gap_area_m2", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "out_of_position_count", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "mistake_count", "type": "INTEGER", "mode": "NULLABLE"},
    ],
    "player_match_stats": [
        {"name": "match_id", "type": "STRING", "mode": "REQUIRED"},
        {"name": "ingested_at", "type": "TIMESTAMP", "mode": "REQUIRED"},
        {"name": "track_id", "type": "INTEGER", "mode": "REQUIRED"},
        {"name": "team_id", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "display_name", "type": "STRING", "mode": "NULLABLE"},
        {"name": "total_distance_m", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "high_intensity_m", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "sprint_count", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "top_speed_kmh", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "area_covered_m2", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "touches", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "passes_attempted", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "passes_completed", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "pass_accuracy_pct", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "shots_total", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "shots_on_target", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "shots_off_target", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "shot_accuracy_pct", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "xg_total", "type": "FLOAT", "mode": "NULLABLE"},
        {"name": "interceptions", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "mistakes_total", "type": "INTEGER", "mode": "NULLABLE"},
        {"name": "live_rating", "type": "FLOAT", "mode": "NULLABLE"},
    ],
}

_CLUSTERING_FIELDS: dict[str, list[str]] = {
    "matches": ["match_id"],
    "frame_telemetry": ["match_id"],
    "shot_events": ["match_id", "team_id"],
    "set_piece_events": ["match_id"],
    "player_match_stats": ["match_id", "team_id"],
}


def _opt_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _opt_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _opt_bool(value: Any) -> bool | None:
    if value is None:
        return None
    return bool(value)


def _pair_sum_int(value: Any) -> int:
    if isinstance(value, (list, tuple)):
        return int(sum(int(v) for v in value))
    if value is None:
        return 0
    return int(value)


def _sanitize_match_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_")
    return cleaned or "match"


def _write_ndjson(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")


class MatchWarehouseExporter:
    """Exports normalized match JSON summaries to BigQuery-ready NDJSON and loads them into GCP."""

    TABLE_NAMES: tuple[str, ...] = (
        "matches",
        "frame_telemetry",
        "shot_events",
        "set_piece_events",
        "player_match_stats",
    )

    def export_local_ndjson(
        self,
        summary_json_path: str | Path,
        out_dir: str | Path = "outputs/warehouse",
        match_id: str | None = None,
    ) -> dict[str, Path]:
        """Convert a match summary JSON into 5 normalized NDJSON files plus schemas.json."""
        sum_path = Path(summary_json_path)
        if not sum_path.exists():
            raise FileNotFoundError(f"Summary JSON not found: {sum_path}")

        with open(sum_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

        meta: dict[str, Any] = summary.get("metadata", {}) or {}
        kpis: dict[str, Any] = summary.get("kpis", {}) or {}
        team_names: dict[str, Any] = meta.get("team_names", {}) or {}

        now_utc = datetime.now(timezone.utc)
        ingested_at = now_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        if match_id is None:
            video_stem = Path(str(meta.get("video_path", sum_path.stem))).stem
            resolved_match_id = _sanitize_match_id(f"{video_stem}_{now_utc.strftime('%Y%m%d_%H%M%S')}")
        else:
            resolved_match_id = _sanitize_match_id(match_id)

        poss = kpis.get("possession_pct") or [None, None]
        cum_xg = kpis.get("cumulative_xg") or [None, None]

        matches_rows = [
            {
                "match_id": resolved_match_id,
                "ingested_at": ingested_at,
                "source_video": meta.get("video_path"),
                "mode": meta.get("mode"),
                "fps": _opt_float(meta.get("fps")),
                "width": _opt_int(meta.get("width")),
                "height": _opt_int(meta.get("height")),
                "total_source_frames": _opt_int(meta.get("total_source_frames")),
                "output_frames": _opt_int(meta.get("output_frames")),
                "duration_s": _opt_float(meta.get("duration_s")),
                "replay_events_inserted": _opt_int(meta.get("replay_events_inserted")),
                "team_a_name": str(team_names.get("0", "ARS")),
                "team_b_name": str(team_names.get("1", "MCI")),
                "possession_a_pct": _opt_float(poss[0] if len(poss) > 0 else None),
                "possession_b_pct": _opt_float(poss[1] if len(poss) > 1 else None),
                "xg_a": _opt_float(cum_xg[0] if len(cum_xg) > 0 else None),
                "xg_b": _opt_float(cum_xg[1] if len(cum_xg) > 1 else None),
                "shots_total": _opt_int(kpis.get("shots_total", len(summary.get("shots", [])))),
                "shots_on_target_total": _pair_sum_int(kpis.get("shots_on_target")),
                "shots_off_target_total": _pair_sum_int(kpis.get("shots_off_target")),
                "avg_line_height_m": _opt_float(kpis.get("avg_line_height_m")),
                "avg_back_line_width_m": _opt_float(kpis.get("avg_back_line_width_m")),
                "peak_ball_speed_kmh": _opt_float(kpis.get("peak_ball_speed_kmh")),
                "set_pieces_detected": _opt_int(kpis.get("set_pieces_detected", len(summary.get("set_pieces", [])))),
                "total_mistakes": _opt_int(kpis.get("total_mistakes")),
                "xg_model_loaded": _opt_bool(meta.get("xg_model_loaded")),
            }
        ]

        frame_rows: list[dict[str, Any]] = []
        for fr in summary.get("frame_series", []) or []:
            frame_rows.append(
                {
                    "match_id": resolved_match_id,
                    "ingested_at": ingested_at,
                    "frame_idx": int(fr["frame_idx"]),
                    "timestamp_s": _opt_float(fr.get("timestamp_s")),
                    "mode": fr.get("mode"),
                    "line_height_team_0_m": _opt_float(fr.get("line_height_team_0_m")),
                    "line_height_team_1_m": _opt_float(fr.get("line_height_team_1_m")),
                    "back_line_width_team_0_m": _opt_float(fr.get("back_line_width_team_0_m")),
                    "back_line_width_team_1_m": _opt_float(fr.get("back_line_width_team_1_m")),
                    "ball_speed_kmh": _opt_float(fr.get("ball_speed_kmh")),
                    "ball_speed_mps": _opt_float(fr.get("ball_speed_mps")),
                    "possession_a_pct": _opt_float(fr.get("possession_a_pct")),
                    "possession_b_pct": _opt_float(fr.get("possession_b_pct")),
                    "xg_a": _opt_float(fr.get("xg_a")),
                    "xg_b": _opt_float(fr.get("xg_b")),
                }
            )

        shot_rows: list[dict[str, Any]] = []
        for sh in summary.get("shots", []) or []:
            origin = sh.get("origin_m") or [None, None]
            mistakes = sh.get("mistakes") or []
            mistake_types = [str(m.get("mistake_type", "")) for m in mistakes if m.get("mistake_type")]
            mistake_summaries: list[str] = []
            for m in mistakes:
                m_title = m.get("title") or m.get("title_gr", "")
                m_desc = m.get("description") or m.get("description_gr", "")
                m_text = str(m_desc or m_title or "")
                if m_text:
                    mistake_summaries.append(m_text)
            shot_rows.append(
                {
                    "match_id": resolved_match_id,
                    "ingested_at": ingested_at,
                    "shot_id": int(sh["shot_id"]),
                    "frame_idx": _opt_int(sh.get("frame_idx")),
                    "timestamp_s": _opt_float(sh.get("timestamp_s")),
                    "team_id": _opt_int(sh.get("team_id")),
                    "shooter_id": _opt_int(sh.get("shooter_id")),
                    "origin_x_m": _opt_float(origin[0] if len(origin) > 0 else None),
                    "origin_y_m": _opt_float(origin[1] if len(origin) > 1 else None),
                    "shot_speed_kmh": _opt_float(sh.get("shot_speed_kmh")),
                    "distance_m": _opt_float(sh.get("distance_m")),
                    "goal_angle_deg": _opt_float(sh.get("goal_angle_deg")),
                    "closest_defender_id": _opt_int(sh.get("closest_defender_id")),
                    "closest_defender_m": _opt_float(sh.get("closest_defender_m")),
                    "defenders_in_cone": _opt_int(sh.get("defenders_in_cone")),
                    "on_target": _opt_bool(sh.get("on_target")),
                    "xg": _opt_float(sh.get("xg")),
                    "mistake_count": len(mistakes),
                    "mistake_types_csv": ",".join(mistake_types),
                    "mistake_summary": " | ".join(mistake_summaries),
                }
            )

        set_piece_rows: list[dict[str, Any]] = []
        for sp in summary.get("set_pieces", []) or []:
            ball_xy = sp.get("ball_xy_m") or [None, None]
            unmarked = sp.get("unmarked_attackers") or []
            gaps = sp.get("defensive_gaps") or []
            oop = sp.get("out_of_position_defenders") or []
            mistakes = sp.get("mistakes") or []
            max_gap = max(
                (float(g.get("area_m2", g.get("area", 0.0))) for g in gaps),
                default=0.0,
            )
            set_piece_rows.append(
                {
                    "match_id": resolved_match_id,
                    "ingested_at": ingested_at,
                    "event_id": int(sp["event_id"]),
                    "frame_idx": _opt_int(sp.get("frame_idx")),
                    "timestamp_s": _opt_float(sp.get("timestamp_s")),
                    "set_piece_type": sp.get("set_piece_type"),
                    "attacking_team": _opt_int(sp.get("attacking_team")),
                    "taker_id": _opt_int(sp.get("taker_id")),
                    "ball_x_m": _opt_float(ball_xy[0] if len(ball_xy) > 0 else None),
                    "ball_y_m": _opt_float(ball_xy[1] if len(ball_xy) > 1 else None),
                    "ball_to_goal_m": _opt_float(sp.get("ball_to_goal_m")),
                    "wall_distance_m": _opt_float(sp.get("wall_distance_m")),
                    "wall_compliant_915m": _opt_bool(sp.get("wall_compliant_915m")),
                    "unmarked_count": len(unmarked),
                    "defensive_gap_count": len(gaps),
                    "max_gap_area_m2": round(max_gap, 3),
                    "out_of_position_count": len(oop),
                    "mistake_count": len(mistakes),
                }
            )

        player_rows: list[dict[str, Any]] = []
        for pl in summary.get("players", []) or []:
            player_rows.append(
                {
                    "match_id": resolved_match_id,
                    "ingested_at": ingested_at,
                    "track_id": int(pl["track_id"]),
                    "team_id": _opt_int(pl.get("team_id")),
                    "display_name": pl.get("display_name"),
                    "total_distance_m": _opt_float(pl.get("total_distance_m")),
                    "high_intensity_m": _opt_float(pl.get("high_intensity_m")),
                    "sprint_count": _opt_int(pl.get("sprint_count")),
                    "top_speed_kmh": _opt_float(pl.get("top_speed_kmh")),
                    "area_covered_m2": _opt_float(pl.get("area_covered_m2")),
                    "touches": _opt_int(pl.get("touches")),
                    "passes_attempted": _opt_int(pl.get("passes_attempted")),
                    "passes_completed": _opt_int(pl.get("passes_completed")),
                    "pass_accuracy_pct": _opt_float(pl.get("pass_accuracy_pct")),
                    "shots_total": _opt_int(pl.get("shots_total")),
                    "shots_on_target": _opt_int(pl.get("shots_on_target")),
                    "shots_off_target": _opt_int(pl.get("shots_off_target")),
                    "shot_accuracy_pct": _opt_float(pl.get("shot_accuracy_pct")),
                    "xg_total": _opt_float(pl.get("xg_total")),
                    "interceptions": _opt_int(pl.get("interceptions")),
                    "mistakes_total": _opt_int(pl.get("mistakes_total")),
                    "live_rating": _opt_float(pl.get("live_rating")),
                }
            )

        table_rows: dict[str, list[dict[str, Any]]] = {
            "matches": matches_rows,
            "frame_telemetry": frame_rows,
            "shot_events": shot_rows,
            "set_piece_events": set_piece_rows,
            "player_match_stats": player_rows,
        }

        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        output_paths: dict[str, Path] = {}
        for table_name in self.TABLE_NAMES:
            ndjson_path = target_dir / f"{table_name}.ndjson"
            _write_ndjson(ndjson_path, table_rows[table_name])
            output_paths[table_name] = ndjson_path

        schemas_path = target_dir / "schemas.json"
        with open(schemas_path, "w", encoding="utf-8") as f:
            json.dump(_TABLE_SCHEMAS, f, ensure_ascii=False, indent=2)
        output_paths["schemas"] = schemas_path

        return output_paths

    def push_to_gcp(
        self,
        ndjson_paths: dict[str, Path],
        project_id: str,
        dataset_id: str = "pl_tactical_warehouse",
        bucket_name: str | None = None,
        location: str = "EU",
    ) -> dict[str, Any]:
        """Upload optional NDJSON artifacts to GCS and append into partitioned BigQuery tables."""
        try:
            from google.cloud import bigquery, storage
        except ImportError as exc:
            raise RuntimeError(
                "Missing Google Cloud client packages. Install with: "
                "pip install google-cloud-bigquery google-cloud-storage"
            ) from exc

        try:
            bq_client = bigquery.Client(project=project_id, location=location)
            gcs_client = storage.Client(project=project_id) if bucket_name else None
        except Exception as exc:
            raise RuntimeError(
                "Failed to initialize Google Cloud clients. Verify Application Default Credentials "
                "via `gcloud auth application-default login` or GOOGLE_APPLICATION_CREDENTIALS."
            ) from exc

        dataset_ref = f"{project_id}.{dataset_id}"
        dataset = bigquery.Dataset(dataset_ref)
        dataset.location = location
        bq_client.create_dataset(dataset, exists_ok=True)

        bucket = gcs_client.bucket(bucket_name) if (gcs_client and bucket_name) else None
        tables_result: dict[str, dict[str, Any]] = {}
        total_rows = 0

        for table_name in self.TABLE_NAMES:
            if table_name not in ndjson_paths:
                continue
            file_path = Path(ndjson_paths[table_name])
            if not file_path.exists():
                raise FileNotFoundError(f"NDJSON file for table '{table_name}' not found: {file_path}")

            bq_schema = [
                bigquery.SchemaField(col["name"], col["type"], mode=col["mode"])
                for col in _TABLE_SCHEMAS[table_name]
            ]
            table_id = f"{project_id}.{dataset_id}.{table_name}"
            clustering = _CLUSTERING_FIELDS[table_name]

            table_obj = bigquery.Table(table_id, schema=bq_schema)
            table_obj.time_partitioning = bigquery.TimePartitioning(
                type_=bigquery.TimePartitioningType.DAY,
                field="ingested_at",
            )
            table_obj.clustering_fields = clustering
            bq_client.create_table(table_obj, exists_ok=True)

            if file_path.stat().st_size == 0:
                tables_result[table_name] = {
                    "table_id": table_id,
                    "output_rows": 0,
                    "source": str(file_path),
                }
                continue

            job_config = bigquery.LoadJobConfig(
                schema=bq_schema,
                source_format=bigquery.SourceFormat.NEWLINE_DELIMITED_JSON,
                write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
                autodetect=False,
                time_partitioning=bigquery.TimePartitioning(
                    type_=bigquery.TimePartitioningType.DAY,
                    field="ingested_at",
                ),
                clustering_fields=clustering,
            )

            if bucket is not None and bucket_name is not None:
                blob_name = f"pl_tracker/{table_name}/{file_path.name}"
                blob = bucket.blob(blob_name)
                blob.upload_from_filename(str(file_path), content_type="application/x-ndjson")
                source_uri = f"gs://{bucket_name}/{blob_name}"
                load_job = bq_client.load_table_from_uri(source_uri, table_id, job_config=job_config)
                source_ref = source_uri
            else:
                with open(file_path, "rb") as f:
                    load_job = bq_client.load_table_from_file(f, table_id, job_config=job_config)
                source_ref = str(file_path)

            load_job.result()
            rows_loaded = int(load_job.output_rows or 0)
            total_rows += rows_loaded
            tables_result[table_name] = {
                "table_id": table_id,
                "output_rows": rows_loaded,
                "source": source_ref,
            }
            logger.info("Loaded %d rows into %s from %s", rows_loaded, table_id, source_ref)

        return {
            "project_id": project_id,
            "dataset_id": dataset_id,
            "location": location,
            "bucket_name": bucket_name,
            "total_rows_loaded": total_rows,
            "tables": tables_result,
        }
