"""Per-vehicle analytics from tracked detections.

Reliable with the current project (implemented):
  * counting unique vehicles per category (only with tracking)
  * frame detections per category
  * colour statistics (from vehicle_color estimates)
  * time in view ("dwell") per tracked vehicle, from frame numbers and fps
  * direction of movement IN THE IMAGE (left/right/up/down the frame)
  * entry/exit counts across a user-given counting line
  * search by tracking ID or plate (through the history database)

Not implemented: speed in km/h. Pixels per frame cannot be turned into
real distance without camera calibration (perspective / homography) and at
least one known real-world distance in the scene.
"""

from collections import Counter, defaultdict

import numpy as np

from . import config

VEHICLES = ("Car", "Bus", "Truck", "Motorcycle", "Bicycle")
MIN_MOVE = 0.05  # share of the frame diagonal; less movement = "unclear"


def _side(point, line):
    """Which side of the counting line a point is on: +1, -1 or 0."""
    (x1, y1), (x2, y2) = line
    value = (x2 - x1) * (point[1] - y1) - (y2 - y1) * (point[0] - x1)
    return int(np.sign(value))


class VehicleAnalytics:
    def __init__(self, frame_rate, tracking, count_line=None):
        self.frame_rate = frame_rate
        self.tracking = tracking
        self.count_line = count_line  # (x1, y1, x2, y2) as fractions, or None
        self.frame_number = 0
        self.frame_size = None
        self.plate_tracker = None  # set by the pipeline when plates are tracked
        self.frame_detections = Counter()
        self.untracked_colours = Counter()
        self.untracked_plates = Counter()  # plate status counts without tracking
        self._tracks = defaultdict(lambda: {
            "classes": Counter(), "first": None, "last": None,
            "start": None, "end": None, "side": 0, "crossings": [],
            "colour": None, "plate": None, "make_model": None,
        })

    def update(self, frame, detections):
        self.frame_number += 1
        height, width = frame.shape[:2]
        self.frame_size = (width, height)
        line = None
        if self.count_line:
            x1, y1, x2, y2 = self.count_line
            line = ((x1 * width, y1 * height), (x2 * width, y2 * height))
        for detection in detections:
            if detection.class_name not in VEHICLES:
                continue
            self.frame_detections[detection.class_name] += 1
            if detection.track_id is None:
                if detection.colour is not None:
                    self.untracked_colours[detection.colour.name] += 1
                if detection.plate_summary is not None:
                    self.untracked_plates[detection.plate_summary["status"]] += 1
                continue
            x1, y1, x2, y2 = detection.box
            centre = ((x1 + x2) / 2, (y1 + y2) / 2)
            track = self._tracks[detection.track_id]
            track["classes"][detection.class_name] += 1
            if track["first"] is None:
                track["first"], track["start"] = self.frame_number, centre
            track["last"], track["end"] = self.frame_number, centre
            track["colour"] = detection.colour or track["colour"]
            track["plate"] = getattr(detection, "plate_summary", None) or track["plate"]
            track["make_model"] = detection.make_model or track["make_model"]
            if line:
                side = _side(centre, line)
                if side and track["side"] and side != track["side"]:
                    track["crossings"].append("A->B" if side > 0 else "B->A")
                if side:
                    track["side"] = side

    def _direction(self, start, end):
        dx, dy = end[0] - start[0], end[1] - start[1]
        diagonal = float(np.hypot(*self.frame_size))
        if np.hypot(dx, dy) < MIN_MOVE * diagonal:
            return "unclear (little movement)"
        if abs(dx) >= abs(dy):
            return "moving right" if dx > 0 else "moving left"
        return "moving down the frame" if dy > 0 else "moving up the frame"

    def vehicles(self):
        """One record per tracked vehicle."""
        records = []
        for track_id, t in sorted(self._tracks.items()):
            category = t["classes"].most_common(1)[0][0]
            colour, plate = t["colour"], t["plate"] or {}
            records.append({
                "track_id": track_id,
                "category": category,
                "frames_seen": sum(t["classes"].values()),
                "first_seen_s": round((t["first"] - 1) / self.frame_rate, 2),
                "last_seen_s": round((t["last"] - 1) / self.frame_rate, 2),
                "dwell_s": round((t["last"] - t["first"] + 1) / self.frame_rate, 2),
                "direction": self._direction(t["start"], t["end"]),
                "line_crossings": t["crossings"],
                "colour": colour.name if colour else None,
                "colour_quality": colour.quality if colour else None,
                "plate_text": plate.get("text"),
                "plate_status": plate.get("status", "Not seen"),
                "plate_score": plate.get("score"),
                "plate_readings": plate.get("readings", 0),
                "make_model": t["make_model"].label if t["make_model"] else None,
            })
        return records

    def counted_vehicles(self):
        """Vehicles that count as real, distinct vehicles.

        * confirmed: seen for at least VEHICLE_MIN_SECONDS (and 3 frames), so
          one-off flickers and broken track pieces are not counted;
        * one vehicle per plate: if two track IDs read the same plate text,
          they are the same vehicle (its ID broke) and count once.
        Each record gets "confirmed" and "same_vehicle_as" fields.
        """
        records = self.vehicles()
        min_frames = max(3, round(config.VEHICLE_MIN_SECONDS * self.frame_rate))
        first_with_plate = {}
        counted = []
        for r in records:
            r["confirmed"] = r["frames_seen"] >= min_frames
            r["same_vehicle_as"] = None
            if r["plate_status"] == "Read":
                if r["plate_text"] in first_with_plate:
                    r["same_vehicle_as"] = first_with_plate[r["plate_text"]]
                    continue
                first_with_plate[r["plate_text"]] = r["track_id"]
                counted.append(r)  # a read plate also confirms the vehicle
            elif r["confirmed"]:
                counted.append(r)
        return records, counted

    def summary(self):
        records, counted = self.counted_vehicles() if self.tracking else ([], [])
        crossings = Counter(c for r in records for c in r["line_crossings"])
        return {
            "frame_detections_by_category": dict(self.frame_detections),
            "unique_vehicles_by_category": (
                dict(Counter(r["category"] for r in counted)) if self.tracking else None),
            "track_ids_by_category": (
                dict(Counter(r["category"] for r in records)) if self.tracking else None),
            "colours": (dict(Counter(r["colour"] or "Unknown" for r in counted))
                        if self.tracking else dict(self.untracked_colours)),
            "plates_read": (sum(r["plate_status"] == "Read" for r in records)
                            if self.tracking else self.untracked_plates["Read"]),
            "plates_unreadable": (sum(r["plate_status"] == "Unreadable" for r in records)
                                  if self.tracking else self.untracked_plates["Unreadable"]),
            "plate_tracks": (self.plate_tracker.records(self.frame_rate)
                             if self.plate_tracker is not None else None),
            "count_line": self.count_line,
            "line_crossings": dict(crossings) if self.count_line else None,
            "speed_kmh": "not available: needs camera calibration and a known distance",
        }
