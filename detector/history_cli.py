"""The 'history' commands: list, show and export."""

from datetime import datetime

from . import config, history, reports


def _cell(value):
    return "-" if value is None else str(value)


def list_sessions(filters):
    sessions = history.find_sessions(**filters)
    if not sessions:
        print("No sessions found.")
        return
    layout = "{:<23} {:<7} {:<9} {:<19} {:>9} {:>6} {:>7} {:>9} {:>12}  {}"
    print(layout.format("SESSION ID", "TYPE", "STATUS", "START", "PROC. (s)", "CARS",
                        "PERSONS", "UNIQ.CARS", "UNIQ.PERSONS", "SOURCE"))
    for row in sessions:
        print(layout.format(
            row["session_id"], row["detection_type"], row["status"],
            row["start_time"][:19].replace("T", " "), _cell(row["processing_seconds"]),
            row["total_car_detections"], row["total_person_detections"],
            _cell(row["unique_car_count"]), _cell(row["unique_person_count"]),
            row["source_name"],
        ))
    print(f"\n{len(sessions)} session(s). For videos and webcam, CARS and PERSONS are frame "
          "detections.\n'-' under UNIQ. means tracking was off.")


def show_session(session_id):
    row = history.get_session(session_id)
    for name, value in row.items():
        if name == "tracking":
            value = "ByteTrack" if value else "off"
        elif name.startswith("unique_") and value is None:
            value = "not available (tracking was off)"
        print(f"{name.replace('_', ' '):<25} {_cell(value)}")


def list_vehicles(session=None, plate=None, track_id=None, on_date=None, detection_type=None):
    session_id = history.get_session(session)["session_id"] if session else None
    rows = history.find_vehicles(session_id, plate, track_id, on_date, detection_type)
    if not rows:
        print("No tracked vehicles found.")
        return
    layout = "{:<23} {:>5} {:<10} {:<8} {:>7} {:<22} {:<12} {:<11} {}"
    print(layout.format("SESSION ID", "ID", "CATEGORY", "COLOUR", "DWELL s", "DIRECTION",
                        "PLATE", "PLATE STAT.", "SOURCE"))
    for r in rows:
        print(layout.format(r["session_id"], r["track_id"], r["category"] or "-",
                            r["colour"] or "Unknown", _cell(r["dwell_s"]), r["direction"] or "-",
                            r["plate_text"] or "-", r["plate_status"] or "-", r["source_name"]))
    print(f"\n{len(rows)} vehicle(s). DWELL = time in view. DIRECTION = movement in the image.")


def export_csv(filters, path=None):
    sessions = history.find_sessions(**filters)
    if not sessions:
        print("No sessions found, nothing exported.")
        return
    if path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = config.HISTORY_DIR / "reports" / f"history_{stamp}.csv"
    reports.write_csv(sessions, path)
    print(f"Exported {len(sessions)} session(s) to {path}")
