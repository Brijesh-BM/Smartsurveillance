from __future__ import annotations

import csv
import io
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from detector import config

DRISHTI_DB_PATH = config.HISTORY_DIR / "drishti_events.db"


class DrishtiDatabase:
    """SQLite time-series store for Drishti web dashboard plate and object events."""

    def __init__(self, db_path: Path = DRISHTI_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS plate_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    track_key TEXT NOT NULL,
                    plate_text TEXT NOT NULL,
                    display_text TEXT NOT NULL,
                    state_name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    valid_format INTEGER NOT NULL DEFAULT 0,
                    confidence REAL NOT NULL DEFAULT 0.0,
                    reads INTEGER NOT NULL DEFAULT 1,
                    in_zone INTEGER NOT NULL DEFAULT 1,
                    source_name TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    video_time TEXT NOT NULL,
                    crop_url TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    verification TEXT NOT NULL DEFAULT '',
                    UNIQUE(session_id, track_key)
                )
                """
            )
            # Databases made before the "verification" column existed: add it, keep every row.
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(plate_events)")}
            if "verification" not in columns:
                conn.execute("ALTER TABLE plate_events ADD COLUMN verification TEXT NOT NULL DEFAULT ''")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_plate_updated ON plate_events(updated_at DESC)"
            )
            conn.commit()

    def upsert_event(
        self,
        *,
        session_id: str,
        track_key: str,
        plate_text: str,
        display_text: str,
        state_name: str,
        category: str,
        valid_format: bool,
        confidence: float,
        reads: int,
        in_zone: bool,
        source_name: str,
        source_type: str,
        video_time: str,
        crop_url: str,
        verification: str = "",
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO plate_events (
                    session_id, track_key, plate_text, display_text, state_name,
                    category, valid_format, confidence, reads, in_zone,
                    source_name, source_type, video_time, crop_url,
                    created_at, updated_at, verification
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, track_key) DO UPDATE SET
                    plate_text = excluded.plate_text,
                    display_text = excluded.display_text,
                    state_name = excluded.state_name,
                    valid_format = excluded.valid_format,
                    verification = excluded.verification,
                    confidence = MAX(plate_events.confidence, excluded.confidence),
                    reads = excluded.reads,
                    in_zone = excluded.in_zone,
                    video_time = excluded.video_time,
                    crop_url = CASE
                        WHEN excluded.crop_url != '' THEN excluded.crop_url
                        ELSE plate_events.crop_url
                    END,
                    updated_at = excluded.updated_at
                """,
                (
                    session_id,
                    track_key,
                    plate_text,
                    display_text,
                    state_name,
                    category,
                    1 if valid_format else 0,
                    round(confidence, 4),
                    reads,
                    1 if in_zone else 0,
                    source_name,
                    source_type,
                    video_time,
                    crop_url,
                    now_iso,
                    now_iso,
                    verification,
                ),
            )
            conn.commit()

    def list_events(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        search: str | None = None,
        valid_only: bool | None = None,
        verified_only: bool | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        clauses: list[str] = []
        params: list[Any] = []
        if verified_only is True:
            clauses.append("verification = 'verified'")
        if valid_only is True:
            clauses.append("valid_format = 1")
        elif valid_only is False:
            clauses.append("valid_format = 0")
        if search:
            clauses.append(
                "(LOWER(display_text) LIKE ? OR LOWER(state_name) LIKE ? OR LOWER(source_name) LIKE ? OR LOWER(category) LIKE ?)"
            )
            term = f"%{search.lower()}%"
            params.extend([term, term, term, term])
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, self._connect() as conn:
            total = int(
                conn.execute(
                    f"SELECT COUNT(*) AS cnt FROM plate_events {where_sql}", params
                ).fetchone()["cnt"]
            )
            rows = conn.execute(
                f"""
                SELECT * FROM plate_events
                {where_sql}
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()
        return [dict(r) for r in rows], total

    def get_analytics(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            summary = dict(
                conn.execute(
                    """
                    SELECT
                        COUNT(*) AS unique_items,
                        COALESCE(SUM(reads), 0) AS total_reads,
                        SUM(CASE WHEN valid_format = 1 THEN 1 ELSE 0 END) AS valid_count,
                        SUM(CASE WHEN in_zone = 1 THEN 1 ELSE 0 END) AS zone_count,
                        COALESCE(AVG(confidence), 0.0) AS avg_confidence
                    FROM plate_events
                    """
                ).fetchone()
            )
            by_state = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT state_name, COUNT(*) AS cnt
                    FROM plate_events
                    GROUP BY state_name
                    ORDER BY cnt DESC
                    LIMIT 10
                    """
                ).fetchall()
            ]
            timeline = [
                dict(r)
                for r in reversed(
                    conn.execute(
                        """
                        SELECT
                            substr(created_at, 1, 16) AS bucket,
                            SUM(CASE WHEN valid_format = 1 THEN 1 ELSE 0 END) AS valid,
                            SUM(CASE WHEN valid_format = 0 THEN 1 ELSE 0 END) AS other
                        FROM plate_events
                        GROUP BY bucket
                        ORDER BY bucket DESC
                        LIMIT 20
                        """
                    ).fetchall()
                )
            ]
        unique = int(summary.get("unique_items") or 0)
        valid = int(summary.get("valid_count") or 0)
        return {
            "unique_items": unique,
            "total_reads": int(summary.get("total_reads") or 0),
            "valid_count": valid,
            "valid_pct": round((valid / unique) * 100, 1) if unique else 0.0,
            "zone_count": int(summary.get("zone_count") or 0),
            "avg_confidence": round(float(summary.get("avg_confidence") or 0.0) * 100, 1),
            "by_state": by_state,
            "timeline": timeline,
        }

    def export_csv(self) -> str:
        rows, _ = self.list_events(limit=50000)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id",
                "session_id",
                "track_key",
                "plate_text",
                "display_text",
                "state_name",
                "category",
                "valid_format",
                "verification",
                "confidence",
                "reads",
                "in_zone",
                "source_name",
                "source_type",
                "video_time",
                "created_at",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r["id"],
                    r["session_id"],
                    r["track_key"],
                    r["plate_text"],
                    r["display_text"],
                    r["state_name"],
                    r["category"],
                    "true" if r["valid_format"] else "false",
                    r.get("verification", ""),
                    f"{r['confidence']:.4f}",
                    r["reads"],
                    "true" if r["in_zone"] else "false",
                    r["source_name"],
                    r["source_type"],
                    r["video_time"],
                    r["created_at"],
                ]
            )
        return buf.getvalue()

    def clear(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM plate_events")
            conn.commit()
