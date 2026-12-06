"""Saves detection sessions in an SQLite database (detection_history/history.db)."""

import sqlite3
from contextlib import closing

from . import config
from .errors import DetectionError

# The order here is also the column order of the CSV export.
COLUMNS = {
    "session_id": "TEXT PRIMARY KEY",
    "detection_type": "TEXT NOT NULL CHECK (detection_type IN ('Image', 'Video', 'Webcam'))",
    "source_name": "TEXT NOT NULL",
    "source_path": "TEXT",
    "date": "TEXT NOT NULL",
    "start_time": "TEXT NOT NULL",
    "end_time": "TEXT",
    "session_seconds": "REAL",
    "processing_seconds": "REAL",
    "video_duration_seconds": "REAL",
    "frames_processed": "INTEGER NOT NULL DEFAULT 0",
    "tracking": "INTEGER NOT NULL CHECK (tracking IN (0, 1))",
    "total_car_detections": "INTEGER NOT NULL DEFAULT 0",
    "total_person_detections": "INTEGER NOT NULL DEFAULT 0",
    # NULL (empty) whenever tracking was off.
    "unique_car_count": "INTEGER CHECK (tracking = 1 OR unique_car_count IS NULL)",
    "unique_person_count": "INTEGER CHECK (tracking = 1 OR unique_person_count IS NULL)",
    "unique_car_ids": "TEXT",
    "unique_person_ids": "TEXT",
    "confidence_threshold": "REAL",
    "output_file": "TEXT",
    "report_file": "TEXT",
    "status": "TEXT NOT NULL CHECK (status IN ('Completed', 'Stopped', 'Failed'))",
    "message": "TEXT",
    "detector": "TEXT",  # which detector(s) ran; empty for sessions before this existed
}

# One row per tracked vehicle (vehicle analytics with --track).
VEHICLE_COLUMNS = {
    "session_id": "TEXT NOT NULL",
    "track_id": "INTEGER NOT NULL",
    "category": "TEXT",
    "frames_seen": "INTEGER",
    "first_seen_s": "REAL",
    "last_seen_s": "REAL",
    "dwell_s": "REAL",
    "direction": "TEXT",
    "line_crossings": "TEXT",
    "colour": "TEXT",
    "colour_quality": "REAL",
    "plate_text": "TEXT",
    "plate_status": "TEXT",
    "plate_score": "REAL",
    "plate_readings": "INTEGER",
    "make_model": "TEXT",
    "confirmed": "INTEGER",        # seen long enough to be counted
    "same_vehicle_as": "INTEGER",  # track ID with the same plate (ID broke)
}


def database_path():
    return config.HISTORY_DIR / "history.db"


def _connect():
    config.HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path(), timeout=5)
    connection.row_factory = sqlite3.Row
    columns = ", ".join(f"{name} {kind}" for name, kind in COLUMNS.items())
    vehicle_columns = ", ".join(f"{name} {kind}" for name, kind in VEHICLE_COLUMNS.items())
    try:
        connection.execute(f"CREATE TABLE IF NOT EXISTS sessions ({columns})")
        # Databases made by an older version lack newer columns: add them.
        existing = {row[1] for row in connection.execute("PRAGMA table_info(sessions)")}
        for name, kind in COLUMNS.items():
            if name not in existing:
                connection.execute(f"ALTER TABLE sessions ADD COLUMN {name} {kind}")
        connection.execute(f"CREATE TABLE IF NOT EXISTS vehicles ({vehicle_columns}, "
                           "PRIMARY KEY (session_id, track_id))")
        existing = {row[1] for row in connection.execute("PRAGMA table_info(vehicles)")}
        for name, kind in VEHICLE_COLUMNS.items():
            if name not in existing:
                connection.execute(f"ALTER TABLE vehicles ADD COLUMN {name} {kind}")
        connection.commit()
    except sqlite3.Error:
        connection.close()
        raise
    return connection


def save_vehicles(session_id, vehicles):
    names = ", ".join(VEHICLE_COLUMNS)
    marks = ", ".join("?" for _ in VEHICLE_COLUMNS)
    rows = []
    for v in vehicles:
        row = {**v, "session_id": session_id,
               "line_crossings": ",".join(v.get("line_crossings") or []) or None,
               "confirmed": None if v.get("confirmed") is None else int(v["confirmed"])}
        rows.append([row.get(name) for name in VEHICLE_COLUMNS])
    with closing(_connect()) as connection, connection:
        connection.executemany(
            f"INSERT OR REPLACE INTO vehicles ({names}) VALUES ({marks})", rows)


def find_vehicles(session_id=None, plate=None, track_id=None, on_date=None, detection_type=None):
    """Tracked vehicles with their session's source and date, newest first."""
    rules, values = [], []
    if session_id is not None:
        rules.append("v.session_id = ?"); values.append(session_id)
    if plate:
        # Spaces and dashes ignored: "MH 02 AB" finds "MH02AB1234".
        rules.append("v.plate_text LIKE ?")
        values.append("%" + "".join(ch for ch in plate.upper() if ch.isalnum()) + "%")
    if track_id is not None:
        rules.append("v.track_id = ?"); values.append(track_id)
    if on_date is not None:
        rules.append("s.date = ?"); values.append(str(on_date))
    if detection_type is not None:
        rules.append("s.detection_type = ?"); values.append(detection_type)
    where = "WHERE " + " AND ".join(rules) if rules else ""
    return _read(
        "SELECT v.*, s.source_name, s.start_time FROM vehicles v "
        f"JOIN sessions s ON s.session_id = v.session_id {where} "
        "ORDER BY s.start_time DESC, v.track_id", values)


def save(record):
    """Insert the session, or update it if it is already stored."""
    names = ", ".join(COLUMNS)
    marks = ", ".join("?" for _ in COLUMNS)
    values = [record.get(name) for name in COLUMNS]
    with closing(_connect()) as connection, connection:
        connection.execute(f"INSERT OR REPLACE INTO sessions ({names}) VALUES ({marks})", values)


def _read(sql, values=()):
    try:
        with closing(_connect()) as connection:
            return [dict(row) for row in connection.execute(sql, values)]
    except (sqlite3.Error, OSError) as error:
        raise DetectionError(f"Could not read {database_path()}: {error}") from error


def find_sessions(on_date=None, from_date=None, to_date=None, detection_type=None):
    """Sessions matching every given filter, newest first."""
    rules, values = [], []
    for rule, value in (
        ("date = ?", on_date),
        ("date >= ?", from_date),
        ("date <= ?", to_date),
        ("detection_type = ?", detection_type),
    ):
        if value is not None:
            rules.append(rule)
            values.append(str(value))
    where = "WHERE " + " AND ".join(rules) if rules else ""
    return _read(f"SELECT * FROM sessions {where} ORDER BY start_time DESC", values)


def get_session(session_id):
    """Find one session by its ID, by the start of its ID, or 'latest'."""
    if session_id.lower() == "latest":
        rows = _read("SELECT * FROM sessions ORDER BY start_time DESC LIMIT 1")
    else:
        rows = _read("SELECT * FROM sessions WHERE session_id = ?", (session_id,)) or _read(
            "SELECT * FROM sessions WHERE substr(session_id, 1, ?) = ?",
            (len(session_id), session_id),
        )
    if not rows:
        raise DetectionError(f"No session found for: {session_id}")
    if len(rows) > 1:
        raise DetectionError(f"{len(rows)} sessions start with '{session_id}'. Type more of the ID.")
    return rows[0]
