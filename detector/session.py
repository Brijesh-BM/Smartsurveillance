"""One detection session: timing, counts, status, and saving it to history."""

import json
import sqlite3
import sys
import time
import uuid
from datetime import datetime

from . import history, reports
from .stats import SessionStats

CHECKPOINT_SECONDS = 5
UNFINISHED = "Session did not finish (still running, or the program was closed)."


def local_now():
    """Local system time with its UTC offset."""
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


class DetectionSession:
    """Use it with 'with'. However the block ends, the session is recorded:

    normal end -> Completed (or Stopped after stop()), Ctrl+C -> Stopped,
    any error -> Failed.
    """

    def __init__(self, detection_type, source_name, source_path=None,
                 tracking=False, confidence=None):
        self.start_time = local_now()
        self._started = time.perf_counter()
        stamp = datetime.fromisoformat(self.start_time).strftime("%Y%m%d-%H%M%S")
        self.session_id = f"{stamp}-{uuid.uuid4().hex[:6]}"
        self.detection_type = detection_type
        self.source_name = source_name
        self.source_path = source_path
        self.tracking = tracking
        self.confidence = confidence
        self.stats = SessionStats(tracking)
        self.detector = "carperson"
        self.analytics_source = None   # VehicleAnalytics in vehicle modes

        self.video_duration = None
        self.output_file = None
        self.report_file = None
        # Saved as Failed first, so a killed program still leaves a record.
        self.status = "Failed"
        self.message = UNFINISHED
        self.end_time = None
        self._session_seconds = None
        self._note = None
        self._stopped = False
        self._processing_started = None
        self._processing_seconds = None
        self._last_checkpoint = self._started

    # -------------------------------------------------- used while running

    def start_processing(self):
        self._processing_started = time.perf_counter()

    def end_processing(self):
        if self._processing_started is not None and self._processing_seconds is None:
            self._processing_seconds = time.perf_counter() - self._processing_started

    def add_frame(self, detections):
        self.stats.add_frame(detections)
        now = time.perf_counter()
        if now - self._last_checkpoint >= CHECKPOINT_SECONDS:
            self._last_checkpoint = now
            self._save()

    def stop(self, message):
        """Mark the session as ended early by the user."""
        self._stopped = True
        self._note = message

    def note(self, message):
        self._note = message

    # ------------------------------------------------------- start and end

    def __enter__(self):
        self._save()
        return self

    def __exit__(self, error_type, error, traceback):
        interrupted = error_type is not None and issubclass(error_type, KeyboardInterrupt)
        if error_type is None:
            self.status = "Stopped" if self._stopped else "Completed"
            self.message = self._note
        elif interrupted:
            self.status, self.message = "Stopped", "Interrupted with Ctrl+C."
        else:
            self.status = "Failed"
            self.message = str(error) or error_type.__name__

        self.end_processing()
        self.end_time = local_now()
        self._session_seconds = time.perf_counter() - self._started

        vehicles = analytics = None
        if self.analytics_source is not None:
            analytics = self.analytics_source.summary()
            vehicles = self.analytics_source.counted_vehicles()[0] if self.tracking else []
        if self.status != "Failed":
            try:
                self.report_file = str(reports.write_json_report(
                    self.record(), analytics=analytics, vehicles=vehicles))
            except OSError as problem:
                print(f"WARNING: report not saved: {problem}", file=sys.stderr)
        self._save()
        if vehicles:
            try:
                history.save_vehicles(self.session_id, vehicles)
            except (sqlite3.Error, OSError) as problem:
                print(f"WARNING: vehicles not saved to history: {problem}", file=sys.stderr)
        return interrupted  # Ctrl+C is handled here; errors continue to main.py

    def record(self):
        """All values stored in the history database."""
        car_ids = self.stats.unique_ids("Car")
        person_ids = self.stats.unique_ids("Person")
        processing = self._processing_seconds
        if processing is None and self._processing_started is not None:
            processing = time.perf_counter() - self._processing_started
        return {
            "session_id": self.session_id,
            "detection_type": self.detection_type,
            "source_name": self.source_name,
            "source_path": self.source_path,
            "date": self.start_time[:10],
            "start_time": self.start_time,
            "end_time": self.end_time,
            "session_seconds": _rounded(self._session_seconds),
            "processing_seconds": _rounded(processing),
            "video_duration_seconds": _rounded(self.video_duration),
            "frames_processed": self.stats.frames,
            "tracking": int(self.tracking),
            "total_car_detections": self.stats.total("Car"),
            "total_person_detections": self.stats.total("Person"),
            "unique_car_count": None if car_ids is None else len(car_ids),
            "unique_person_count": None if person_ids is None else len(person_ids),
            "unique_car_ids": None if car_ids is None else json.dumps(car_ids),
            "unique_person_ids": None if person_ids is None else json.dumps(person_ids),
            "confidence_threshold": self.confidence,
            "output_file": self.output_file,
            "report_file": self.report_file,
            "status": self.status,
            "message": self.message,
            "detector": self.detector,
        }

    def _save(self):
        # A history problem must never stop the detection itself.
        try:
            history.save(self.record())
        except (sqlite3.Error, OSError) as problem:
            print(f"WARNING: history not saved: {problem}", file=sys.stderr)

    def print_summary(self):
        record = self.record()
        print(f"\nSession {self.session_id}: {self.status}")
        if self.message and self.status != "Failed":  # main.py prints errors
            print(f"  {self.message}")
        kind = "Objects" if self.detection_type == "Image" else "Frame detections"
        print(f"  {kind}: Car {record['total_car_detections']}, "
              f"Person {record['total_person_detections']}")
        if self.tracking:
            print(f"  Unique tracked objects: Car {record['unique_car_count']}, "
                  f"Person {record['unique_person_count']}")
        if self.analytics_source is not None:
            summary = self.analytics_source.summary()
            print(f"  Vehicle frame detections: {summary['frame_detections_by_category']}")
            if summary["unique_vehicles_by_category"] is not None:
                print(f"  Counted vehicles (confirmed, one per plate): "
                      f"{summary['unique_vehicles_by_category']}")
                print(f"  Raw track IDs: {summary['track_ids_by_category']}")
            print(f"  Colours: {summary['colours']}")
            print(f"  Plates: {summary['plates_read']} read, "
                  f"{summary['plates_unreadable']} unreadable")
            if summary["line_crossings"] is not None:
                print(f"  Counting line crossings: {summary['line_crossings']}")
            plates = [v for v in self.analytics_source.vehicles() if v["plate_status"] == "Read"]
            if plates:
                print("  Plates read: " + ", ".join(
                    f"ID {v['track_id']} {v['plate_text']}" for v in plates))
            tracks = summary.get("plate_tracks")
            if tracks is not None:
                read = [t for t in tracks if t["status"] == "Read"]
                print(f"  Plate tracks: {len(tracks)} plates followed, {len(read)} read, "
                      f"{sum(t['vehicle_track_id'] is not None for t in tracks)} linked to a vehicle")
                for t in read:
                    owner = f"vehicle ID {t['vehicle_track_id']}" if t["vehicle_track_id"] else "no vehicle"
                    print(f"    P{t['plate_id']} {t['text']} ({owner}, "
                          f"{t['first_seen_s']}-{t['last_seen_s']} s, {t['readings']} readings)")
        if record["processing_seconds"] is not None:
            print(f"  Processing time: {record['processing_seconds']:.2f} s")
        print(f"  Output: {self.output_file or '-'}")
        print(f"  Report: {self.report_file or '-'}")


def _rounded(value):
    return None if value is None else round(value, 3)
