"""Runs the vehicle modules together for one frame:

    frame -> vehicle detector (COCO) [+ car/person model in "combined" mode]
          -> merge (drop duplicate cars) -> ByteTrack (IDs)
          -> per vehicle: colour, make/model (if a model exists)
          -> plate detector -> attach plate to its vehicle -> OCR on the crop
          -> analytics

detect(frame) returns Detection objects, like the other detectors, so the
image/video/webcam code does not change.
"""

from collections import Counter

import numpy as np

from . import config
from .model import Detection, in_ignore_zone
from .vehicle_analytics import VEHICLES, VehicleAnalytics
from .vehicle_color import UNKNOWN, estimate_colour
from .vehicle_detector import box_iou

CLASSES = ["Person", "Car", "Bus", "Truck", "Motorcycle", "Bicycle"]


def _position_votes(readings, position, weight):
    """Weighted votes for the character at one position of the plate text."""
    votes = Counter()
    for r in readings:
        votes[r.text[position]] += weight(r)
    return votes


class PlateVotes:
    """All OCR readings of one tracked vehicle's plate, and the best answer.

    Readings of the same text add up their quality, so one blurry reading can
    never replace a text that was read clearly or several times.
    """

    def __init__(self):
        self.readings = []      # PlateReading objects
        self.frames = []        # frame number of each reading
        self.last_frame = -10**9

    def add(self, reading, frame_number):
        self.readings.append(reading)
        self.frames.append(frame_number)
        self.last_frame = frame_number

    def _independent_agreement(self, text):
        """How many readings of `text` were taken at clearly different moments.

        Two readings a few frames apart see almost the same picture and tend
        to repeat the same mistake, so they count as one.
        """
        count, last = 0, None
        for reading, frame in zip(self.readings, self.frames):
            if reading.text == text and (last is None or frame - last >= config.PLATE_INDEPENDENT_FRAMES):
                count, last = count + 1, frame
        return count

    @staticmethod
    def _weight(reading):
        return reading.ocr_confidence * (1 - 0.3 * reading.corrections)

    def best(self):
        """Character-by-character vote over all valid readings.

        Readings of the most common length vote at every position, weighted
        by OCR confidence; e.g. 23BH9715D, 23BH9715D, 23BH9715F -> 23BH9715D.
        Returns (text, score) where score sums the weights of the readings
        that agree with the voted text exactly.
        """
        valid = [r for r in self.readings if r.valid_format]
        if not valid:
            return None, 0.0
        by_length = Counter()
        for r in valid:
            by_length[len(r.text)] += self._weight(r)
        length = by_length.most_common(1)[0][0]
        group = [r for r in valid if len(r.text) == length]
        voted = "".join(_position_votes(group, i, self._weight).most_common(1)[0][0]
                        for i in range(length))
        from .plate_ocr import fit_indian_format

        text, corrections = fit_indian_format(voted)
        if not text or corrections:
            # The vote produced something that is not a clean plate: fall back
            # to the strongest single text.
            scores = Counter()
            for r in valid:
                scores[r.text] += self._weight(r)
            text = scores.most_common(1)[0][0]
        score = sum(self._weight(r) for r in valid if r.text == text)
        return text, score

    def summary(self):
        text, score = self.best()
        agreeing = self._independent_agreement(text) if text else 0
        strongest = max((r for r in self.readings if r.text == text),
                        key=lambda r: r.ocr_confidence, default=None)
        # Accept only text confirmed by 2+ readings, or one very clear reading.
        confirmed = agreeing >= 2 or (
            strongest is not None and strongest.ocr_confidence >= config.PLATE_SINGLE_READ_CONFIDENCE
            and strongest.corrections == 0)
        # Best reading so far, shown live as "not yet confirmed" (never stored
        # as the result unless confirmed).
        candidate = text
        if text and confirmed and score >= config.PLATE_ACCEPT_SCORE:
            status = "Read"
        elif self.readings:
            status, text = "Unreadable", None
        else:
            status, text = "Not seen", None
        return {"text": text, "status": status, "score": round(score, 2),
                "readings": len(self.readings), "agreeing": agreeing,
                "candidate": None if status == "Read" else candidate}

    def locked(self):
        """Stop reading once a text was confirmed by repeated readings."""
        summary = self.summary()
        return summary["status"] == "Read" and summary["agreeing"] >= 2


class SampledVotes:
    """Colour or make/model estimates for one track, sampled now and then."""

    def __init__(self):
        self.scores = Counter()
        self.samples = 0
        self.last_frame = -10**9
        self.best_result = None

    def add(self, result, frame_number, label, weight):
        self.samples += 1
        self.last_frame = frame_number
        if label != UNKNOWN and weight > 0:
            self.scores[label] += weight
            if self.best_result is None or self.scores[label] >= self.scores[self.best_result_label]:
                self.best_result, self.best_result_label = result, label

    def due(self, frame_number, every, max_samples):
        return self.samples < max_samples and frame_number - self.last_frame >= every


class VehiclePipeline:
    def __init__(self, mode, vehicle_detector, confidence, frame_rate, tracking,
                 car_person=None, plate_detector=None, plate_reader=None,
                 make_model=None, ignore_zones=(), count_line=None, moving_camera=False):
        self.mode = mode                      # "vehicles" or "combined"
        self.vehicles = vehicle_detector
        self.car_person = car_person          # used in "combined" mode
        self.plates = plate_detector
        self.reader = plate_reader
        self.make_model = make_model
        self.confidence = confidence
        self.tracking = tracking
        self.ignore_zones = list(ignore_zones)
        self.frame_number = 0
        self.analytics = VehicleAnalytics(frame_rate, tracking, count_line)
        self.plate_tracker = None
        if tracking and plate_detector is not None:
            from .plate_tracker import PlateTracker

            # Plates get their own IDs and readings, linked to vehicles by votes.
            self.plate_tracker = PlateTracker(frame_rate, plate_reader, PlateVotes, moving_camera)
            self.analytics.plate_tracker = self.plate_tracker
        self._colour, self._makes, self._plates = {}, {}, {}
        self.buffer_frames = max(1, round(config.TRACK_BUFFER_SECONDS * frame_rate))
        self.low_confidence = min(config.TRACK_LOW_CONFIDENCE, confidence / 2)
        if tracking:
            from .tracker import build_tracker, tracker_settings

            self.tracker = build_tracker(tracker_settings(
                confidence, self.low_confidence, self.buffer_frames,
                config.TRACK_MATCH_THRESHOLD, moving_camera))

    # ------------------------------------------------------------ detection

    def _raw_boxes(self, frame):
        """All candidate boxes (xyxy, conf, class index) from the detector(s)."""
        threshold = self.low_confidence if self.tracking else self.confidence
        xyxy, conf, names = self.vehicles.detect_raw(frame, threshold)
        boxes = [(b, c, CLASSES.index(n)) for b, c, n in zip(xyxy, conf, names)]
        if self.mode == "combined":
            result = self.car_person.model.predict(
                frame, conf=threshold, imgsz=self.car_person.image_size,
                augment=self.car_person.augment, device=config.DEVICE, verbose=False,
            )[0]
            vehicle_xyxy = np.array([b for b, _, _ in boxes]).reshape(-1, 4)
            for d in self.car_person.to_detections(result):
                box = np.array(d.box, dtype=float)
                # A car found by both models is kept once (from the COCO model).
                if d.class_name == "Car" and box_iou(box[None], vehicle_xyxy).max(initial=0) >= 0.5:
                    continue
                boxes.append((box, d.confidence, CLASSES.index(d.class_name)))
        height, width = frame.shape[:2]
        return [b for b in boxes if not in_ignore_zone(b[0], width, height, self.ignore_zones)]

    def _to_detections(self, frame, boxes):
        if not self.tracking:
            return [Detection(c, CLASSES[c], float(s), tuple(int(v) for v in b))
                    for b, s, c in boxes]
        from ultralytics.engine.results import Boxes

        data = np.array([[*b, s, c] for b, s, c in boxes], dtype=np.float32).reshape(-1, 6)
        tracks = self.tracker.update(Boxes(data, frame.shape[:2]).numpy(), frame)
        return [Detection(int(r[6]), CLASSES[int(r[6])], float(r[5]),
                          tuple(int(v) for v in r[:4]), track_id=int(r[4]))
                for r in tracks]

    # ------------------------------------------------------------- per vehicle

    def _crop(self, frame, box):
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = box
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        return frame[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else None

    def _add_colour(self, frame, d):
        if d.track_id is None:
            result = estimate_colour(self._crop(frame, d.box), d.class_name)
            d.colour = result if result.name != UNKNOWN else None
            return
        votes = self._colour.setdefault(d.track_id, SampledVotes())
        if votes.due(self.frame_number, config.COLOUR_EVERY_FRAMES, config.COLOUR_SAMPLES):
            result = estimate_colour(self._crop(frame, d.box), d.class_name)
            votes.add(result, self.frame_number, result.name, result.quality)
        d.colour = votes.best_result

    def _add_make_model(self, frame, d):
        if self.make_model is None or d.class_name not in ("Car", "Bus", "Truck"):
            return
        key = d.track_id if d.track_id is not None else object()
        votes = self._makes.setdefault(key, SampledVotes())
        if votes.due(self.frame_number, config.COLOUR_EVERY_FRAMES, 3):
            crop = self._crop(frame, d.box)
            if crop is not None and min(crop.shape[:2]) >= 32:
                result = self.make_model.classify(crop)
                if result.confidence >= config.CLASSIFIER_MIN_CONFIDENCE:
                    votes.add(result, self.frame_number, result.label, result.confidence)
        d.make_model = votes.best_result

    # ------------------------------------------------------------------ plates

    def _track_plates(self, frame, detections):
        """Video with tracking: follow every plate with its own ID (P1, P2...)."""
        vehicles = [d for d in detections if d.class_name in VEHICLES]
        found = self.plates.detect(frame, config.PLATE_TRACK_LOW_CONFIDENCE)
        visible = self.plate_tracker.update(
            frame, self.frame_number, [(p.box, p.confidence) for p in found], vehicles)
        for v in vehicles:
            track = self.plate_tracker.plates_of(v.track_id)
            if track is not None:
                v.plate_summary = {**track.votes.summary(), "plate_id": track.plate_id}
        plates = []
        for t in visible:
            summary = t.votes.summary()
            # track_id stays None: plate IDs are separate from vehicle IDs.
            plates.append(Detection(-1, "Plate", t.confidence, t.box, plate={
                "box": t.box, "confidence": t.confidence, "plate_id": t.plate_id,
                "text": summary["text"], "status": summary["status"], "owner": t.owner(),
                "candidate": summary["candidate"],
            }))
        # On-screen list of every plate confirmed so far (stays after the
        # vehicle has left). Drawn by draw_detections; not counted anywhere.
        read = [(t.plate_id, t.votes.summary()["text"], t.owner())
                for t in self.plate_tracker.tracks.values()
                if t.votes.summary()["status"] == "Read"]
        if read:
            lines = ["PLATES READ"] + [
                f"{text}  (P{pid}" + (f", vehicle ID {owner})" if owner else ")")
                for pid, text, owner in read[-config.PLATE_PANEL_LINES:]]
            plates.append(Detection(-1, "Overlay", 1.0, (0, 0, 0, 0), plate={"lines": lines}))
        return plates

    def _add_plates(self, frame, detections):
        """Find plates, attach each to the vehicle that contains it, read it."""
        if self.plate_tracker is not None:
            return self._track_plates(frame, detections)
        vehicles = [d for d in detections if d.class_name in VEHICLES]
        plate_frame = self.tracking is False or self.frame_number % config.PLATE_EVERY_FRAMES == 1
        loose = []
        if plate_frame:
            for plate in self.plates.detect(frame):
                x1, y1, x2, y2 = plate.box
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                owners = [v for v in vehicles
                          if v.box[0] <= cx <= v.box[2] and v.box[1] <= cy <= v.box[3]]
                if not owners:
                    loose.append(plate)
                    continue
                # A plate inside several boxes belongs to the smallest (nearest) one.
                owner = min(owners, key=lambda v: (v.box[2] - v.box[0]) * (v.box[3] - v.box[1]))
                if owner.plate is None or plate.confidence > owner.plate["confidence"]:
                    owner.plate = {"box": plate.box, "confidence": plate.confidence}
        for v in vehicles:
            if self.reader is not None:
                self._read_plate(frame, v)
        # Plates not inside any detected vehicle (e.g. autos COCO missed).
        extra = []
        for plate in loose:
            info = {"box": plate.box, "confidence": plate.confidence}
            if self.reader is not None and not self.tracking:
                reading = self.reader.read(self._crop(frame, plate.box))
                info["text"] = reading.text if reading.valid_format else None
            extra.append(Detection(-1, "Plate", plate.confidence, plate.box, plate=info))
        return extra

    def _read_plate(self, frame, v):
        if v.track_id is None:  # single image or no tracking: read this crop once
            if v.plate is not None:
                reading = self.reader.read(self._crop(frame, v.plate["box"]))
                votes = PlateVotes()
                votes.add(reading, self.frame_number)
                v.plate_summary = votes.summary()
            return
        votes = self._plates.setdefault(v.track_id, PlateVotes())
        if (v.plate is not None and not votes.locked()
                and len(votes.readings) < config.PLATE_MAX_READINGS
                and self.frame_number - votes.last_frame >= config.PLATE_OCR_EVERY_FRAMES):
            votes.add(self.reader.read(self._crop(frame, v.plate["box"])), self.frame_number)
        if votes.readings:
            v.plate_summary = votes.summary()

    # ------------------------------------------------------------------- frame

    def detect(self, frame):
        self.frame_number += 1
        detections = self._to_detections(frame, self._raw_boxes(frame))
        for d in detections:
            if d.class_name in VEHICLES:
                self._add_colour(frame, d)
                self._add_make_model(frame, d)
        extra = self._add_plates(frame, detections) if self.plates is not None else []
        self.analytics.update(frame, detections)
        return detections + extra
