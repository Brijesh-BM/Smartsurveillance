"""Writes JSON reports and CSV exports."""

import csv
import json

from . import config, history
from .errors import DetectionError


def write_json_report(record, analytics=None, vehicles=None):
    """Save one session as a JSON report and return the file path."""
    folder = config.HISTORY_DIR / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{record['session_id']}.json"

    is_image = record["detection_type"] == "Image"
    if record["tracking"]:
        unique = {
            "car_count": record["unique_car_count"],
            "person_count": record["unique_person_count"],
            "car_ids": json.loads(record["unique_car_ids"]),
            "person_ids": json.loads(record["unique_person_ids"]),
            "note": "One per tracking ID. An object that disappears for too long gets a new ID.",
        }
    else:
        unique = None  # never claim unique objects without tracking

    report = {
        "session_id": record["session_id"],
        "status": record["status"],
        "message": record["message"],
        "detection_type": record["detection_type"],
        "source_name": record["source_name"],
        "source_path": record["source_path"],
        "timing": {
            "date": record["date"],
            "start_time": record["start_time"],
            "end_time": record["end_time"],
            "session_seconds": record["session_seconds"],
            "processing_seconds": record["processing_seconds"],
            "original_video_seconds": record["video_duration_seconds"],
        },
        "frames_processed": record["frames_processed"],
        "detections": {
            "meaning": "objects in the image" if is_image
                       else "boxes added up over all frames (not unique objects)",
            "car": record["total_car_detections"],
            "person": record["total_person_detections"],
        },
        "tracking": "ByteTrack" if record["tracking"] else None,
        "unique_objects": unique,
        "confidence_threshold": record["confidence_threshold"],
        "output_file": record["output_file"],
        "detector": record.get("detector") or "carperson",
    }
    if analytics is not None:
        report["vehicle_analytics"] = analytics
        report["vehicles"] = vehicles or []
        report["notes"] = [
            "Vehicle colour is a rule-based OpenCV estimate, not a trained classifier.",
            "Plate text passing the Indian format check does not prove a plate is genuine.",
            "Plate detector was not trained on an Indian plate dataset.",
            "Direction is movement in the image, not a compass or road direction.",
        ]
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def write_csv(sessions, path):
    """Export sessions to CSV. utf-8-sig makes Excel show all characters."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Mode "x" refuses to overwrite an existing file.
        with open(path, "x", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(history.COLUMNS))
            writer.writeheader()
            writer.writerows(sessions)
    except FileExistsError:
        raise DetectionError(f"File already exists, choose another name: {path}") from None
    except OSError as error:
        raise DetectionError(f"Could not write {path}: {error}") from error
