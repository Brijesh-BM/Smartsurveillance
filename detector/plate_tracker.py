"""Tracks number plates over time, separately from vehicles.

Each plate gets its own ID (shown as P1, P2, ...) from a second ByteTrack.
Per plate track we keep:
  * the vehicle it belongs to, decided by votes over many frames: in each
    frame the plate votes for the smallest vehicle box that contains it, so a
    single wrong frame (e.g. a big truck box around an auto) cannot win;
  * all OCR readings, combined into one answer (see PlateVotes);
  * OCR is only re-run when the plate is seen larger/sharper than before.

Plates whose vehicle was not detected (often auto-rickshaws) are still
tracked and read.
"""

from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config


@dataclass
class PlateTrack:
    plate_id: int
    box: tuple = (0, 0, 0, 0)
    confidence: float = 0.0          # plate DETECTOR confidence, latest frame
    first_frame: int = 0
    last_frame: int = 0
    owner_votes: Counter = field(default_factory=Counter)  # vehicle track id -> frames
    votes: object = None             # PlateVotes (OCR readings)
    best_quality: float = 0.0        # quality of the best crop read so far
    last_ocr_frame: int = -10**9

    def owner(self):
        """The vehicle this plate belongs to, if the evidence is clear."""
        if not self.owner_votes:
            return None
        vehicle, count = self.owner_votes.most_common(1)[0]
        total = sum(self.owner_votes.values())
        if count >= config.PLATE_OWNER_MIN_FRAMES and count / total >= 0.6:
            return vehicle
        return None


def crop_quality(crop):
    """Bigger and sharper crops read better: height x edge sharpness."""
    if crop is None or crop.size == 0:
        return 0.0
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(grey, cv2.CV_64F).var()
    return crop.shape[0] * np.sqrt(max(sharpness, 0.0))


class PlateTracker:
    def __init__(self, frame_rate, reader, votes_class, moving_camera=False):
        from .tracker import build_tracker, tracker_settings

        self.reader = reader
        self.votes_class = votes_class
        self.tracks = {}
        # Plates are small and move with their vehicle: a looser match and the
        # same time-based memory as the vehicle tracker.
        self.tracker = build_tracker(tracker_settings(
            config.PLATE_CONFIDENCE, config.PLATE_TRACK_LOW_CONFIDENCE,
            max(1, round(config.TRACK_BUFFER_SECONDS * frame_rate)),
            config.PLATE_MATCH_THRESHOLD, moving_camera))

    def update(self, frame, frame_number, plate_boxes, vehicles):
        """plate_boxes: [(xyxy, conf)]; vehicles: tracked vehicle Detections.

        Returns the plate tracks visible in this frame.
        """
        from ultralytics.engine.results import Boxes

        data = np.array([[*b, c, 0] for b, c in plate_boxes], dtype=np.float32).reshape(-1, 6)
        rows = self.tracker.update(Boxes(data, frame.shape[:2]).numpy(), frame)
        visible = []
        for r in rows:
            plate_id = int(r[4])
            track = self.tracks.get(plate_id)
            if track is None:
                track = self.tracks[plate_id] = PlateTrack(
                    plate_id, first_frame=frame_number, votes=self.votes_class())
            track.box = tuple(int(v) for v in r[:4])  # smoothed box, for drawing
            track.confidence = float(r[5])
            track.last_frame = frame_number
            self._vote_owner(track, vehicles)
            # OCR uses the detector's own box from THIS frame (the smoothed
            # box can be a few pixels off and cut characters), and only a
            # confident detection.
            detected_box, detected_conf = plate_boxes[int(r[7])]
            if detected_conf >= config.PLATE_CONFIDENCE:
                self._maybe_read(frame, frame_number, track, detected_box)
            visible.append(track)
        return visible

    def _vote_owner(self, track, vehicles):
        x1, y1, x2, y2 = track.box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        inside = [v for v in vehicles if v.track_id is not None
                  and v.box[0] <= cx <= v.box[2] and v.box[1] <= cy <= v.box[3]]
        if inside:
            nearest = min(inside, key=lambda v: (v.box[2] - v.box[0]) * (v.box[3] - v.box[1]))
            track.owner_votes[nearest.track_id] += 1

    def _maybe_read(self, frame, frame_number, track, box):
        if self.reader is None or track.votes.locked():
            return
        if len(track.votes.readings) >= config.PLATE_MAX_READINGS:
            return
        if frame_number - track.last_ocr_frame < config.PLATE_OCR_EVERY_FRAMES:
            return
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in box)
        crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
        if crop.size == 0 or crop.shape[0] < config.PLATE_MIN_HEIGHT:
            return
        quality = crop_quality(crop)
        # First a few readings at different moments; after that, spend OCR
        # time only when the view is clearly better than the best so far.
        if (len(track.votes.readings) >= config.PLATE_MIN_READINGS
                and quality < track.best_quality * config.PLATE_BETTER_VIEW):
            return
        track.votes.add(self.reader.read(crop), frame_number)
        track.best_quality = max(track.best_quality, quality)
        track.last_ocr_frame = frame_number

    def plates_of(self, vehicle_id):
        """The best-read plate track owned by this vehicle (or None)."""
        owned = [t for t in self.tracks.values() if t.owner() == vehicle_id]
        if not owned:
            return None
        return max(owned, key=lambda t: (t.votes.summary()["status"] == "Read",
                                         t.votes.best()[1], len(t.votes.readings)))

    def records(self, frame_rate):
        """One record per plate track, for reports."""
        out = []
        for t in sorted(self.tracks.values(), key=lambda t: t.plate_id):
            summary = t.votes.summary()
            out.append({
                "plate_id": t.plate_id, "vehicle_track_id": t.owner(),
                "text": summary["text"], "status": summary["status"],
                "score": summary["score"], "readings": summary["readings"],
                # every OCR attempt: (raw OCR text, fitted plate text, OCR confidence)
                "reading_details": [(r.raw, r.text, round(r.ocr_confidence, 2))
                                    for r in t.votes.readings],
                "first_seen_s": round((t.first_frame - 1) / frame_rate, 2),
                "last_seen_s": round((t.last_frame - 1) / frame_rate, 2),
            })
        return out
