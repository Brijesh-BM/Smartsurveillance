"""Loads the trained model, runs it on a frame, and draws the results."""

import os
from collections import Counter
from dataclasses import dataclass

# Must be set before ultralytics is imported: never auto-install packages and
# never reach the internet (so no pretrained model can be downloaded).
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_OFFLINE", "true")

import cv2

from . import config
from .errors import DetectionError


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    box: tuple  # (x1, y1, x2, y2) in pixels
    track_id: int | None = None  # only set when tracking is on
    classification: object = None  # a classifier.Classification, only with --classify
    # Vehicle analytics only (--detector vehicles/combined):
    colour: object = None          # vehicle_color.ColourResult
    plate: dict | None = None      # plate found in this frame: box + detector confidence
    plate_summary: dict | None = None  # best OCR result so far for this vehicle
    make_model: object = None      # classifier.Classification from a make/model model


def in_ignore_zone(box, width, height, zones):
    """True if at least half of the box lies inside one of the zones.

    Zones are (x1, y1, x2, y2) as fractions 0-1 of the frame.
    """
    x1, y1, x2, y2 = box
    area = max(1, (x2 - x1) * (y2 - y1))
    for zx1, zy1, zx2, zy2 in zones:
        overlap_w = min(x2, zx2 * width) - max(x1, zx1 * width)
        overlap_h = min(y2, zy2 * height) - max(y1, zy1 * height)
        if overlap_w > 0 and overlap_h > 0 and overlap_w * overlap_h >= 0.5 * area:
            return True
    return False


class CarPersonDetector:
    def __init__(self, model_path=config.MODEL_PATH, confidence=config.CONFIDENCE,
                 accurate=False, ignore_zones=()):
        # Check this ourselves: given a missing file, ultralytics may try to
        # download a model with that name.
        if not model_path.is_file():
            raise DetectionError(
                f"Model file not found: {model_path}\n"
                "Put car_person_best.pt in the project folder, or pass --model PATH."
            )
        if model_path.suffix.lower() != ".pt":
            raise DetectionError(f"Model must be a .pt file: {model_path}")

        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise DetectionError(
                "ultralytics could not be imported. Use the project's venv and run:\n"
                "    python -m pip install -r requirements.txt\n"
                f"Details: {error}"
            ) from error

        try:
            self.model = YOLO(str(model_path), task="detect")
            self.names = config.CLASS_NAMES or self.model.names
        except Exception as error:
            raise DetectionError(
                f"Could not load the model (is the file damaged?): {model_path}\n"
                f"Details: {error}"
            ) from error

        self.confidence = confidence
        # Settings for every model call (the tracker uses them too).
        self.image_size = config.ACCURATE_IMAGE_SIZE if accurate else config.IMAGE_SIZE
        self.augment = config.ACCURATE_AUGMENT if accurate else False
        # Areas (x1, y1, x2, y2 as fractions 0-1 of the frame) whose detections
        # are thrown away, e.g. people printed on a billboard.
        self.ignore_zones = list(ignore_zones)

    def detect(self, frame):
        """Return a list of Detection objects for one image (a BGR array)."""
        result = self.model.predict(
            frame,
            conf=self.confidence,
            imgsz=self.image_size,
            augment=self.augment,
            device=config.DEVICE,
            verbose=False,
        )[0]

        return self.to_detections(result)

    def to_detections(self, result):
        """Convert an ultralytics result to a list of Detection objects."""
        height, width = result.orig_shape
        detections = []
        for box in result.boxes:
            class_id = int(box.cls[0])
            pixels = tuple(int(value) for value in box.xyxy[0].tolist())
            if self._ignored(pixels, width, height):
                continue
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=self.names[class_id],
                    confidence=float(box.conf[0]),
                    box=pixels,
                    track_id=None if box.id is None else int(box.id[0]),
                )
            )
        return detections

    def _ignored(self, box, width, height):
        return in_ignore_zone(box, width, height, self.ignore_zones)


def _vehicle_label(detection, label):
    """Add colour, make/model and plate text to a vehicle's label."""
    if detection.class_name == "Plate":
        plate = detection.plate or {}
        name = f"P{plate['plate_id']}" if "plate_id" in plate else "Plate"
        if plate.get("text"):
            return f"{name} {plate['text']}"           # confirmed
        if plate.get("candidate"):
            return f"{name} ~{plate['candidate']}"     # best so far, not confirmed
        if plate.get("status") == "Unreadable":
            return f"{name} ?"
        return f"{name} {detection.confidence:.2f}"
    if detection.colour is not None:
        label += f" | {detection.colour.name}"
    if detection.make_model is not None:
        label += f" | {detection.make_model.label}"
    summary = detection.plate_summary
    if summary is not None:
        if summary["status"] == "Read":
            label += f" | {summary['text']}"
        elif summary.get("candidate"):
            label += f" | ~{summary['candidate']}"
        else:
            label += " | plate ?"
    return label


def _plate_colour(detection):
    """Green = confirmed, orange = best reading so far, red = not readable."""
    plate = detection.plate or {}
    if plate.get("text"):
        return config.PLATE_CONFIRMED_COLOR
    if plate.get("candidate"):
        return config.PLATE_CANDIDATE_COLOR
    return config.PLATE_COLOR


def _draw_panel(output, lines, scale, thickness):
    """List of confirmed plates in the top-left corner."""
    line_height = int(32 * scale) + 8
    width = max(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0]
                for line in lines) + 20
    cv2.rectangle(output, (0, 0), (width, line_height * len(lines) + 10), (0, 0, 0), cv2.FILLED)
    for i, line in enumerate(lines):
        colour = (255, 255, 255) if i == 0 else config.PLATE_CONFIRMED_COLOR
        cv2.putText(output, line, (10, line_height * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, colour, thickness, cv2.LINE_AA)


def _draw_plate_box(output, box, scale, thickness, colour=None, tag=True):
    """Thick plate box (and a 'PLATE' tag), so plates are visible in 4K video."""
    colour = colour or config.PLATE_COLOR
    x1, y1, x2, y2 = box
    cv2.rectangle(output, (x1, y1), (x2, y2), colour, thickness * 3)
    if tag:
        cv2.putText(output, "PLATE", (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale * 0.8, colour, thickness * 2, cv2.LINE_AA)


def draw_detections(frame, detections):
    """Return a copy of the frame with boxes, class names and scores."""
    output = frame.copy()
    height, width = output.shape[:2]
    scale = max(0.5, min(height, width) / 1200)
    thickness = max(1, round(scale * 2))

    for detection in detections:
        if detection.class_name == "Overlay":  # the "PLATES READ" panel
            _draw_panel(output, detection.plate["lines"], scale, thickness)
            continue
        x1, y1, x2, y2 = detection.box
        color = config.CLASS_COLORS.get(detection.class_name, config.DEFAULT_COLOR)
        if detection.class_name == "Plate":
            color = _plate_colour(detection)
        label = f"{detection.class_name} {detection.confidence:.2f}"
        if detection.track_id is not None:
            label = f"ID {detection.track_id} {label}"
        if detection.classification is not None:
            # e.g. "ID 5 | Person | Cleaner | 0.87" (the score is the classifier's)
            parts = [f"ID {detection.track_id}"] if detection.track_id is not None else []
            parts += [detection.class_name, detection.classification.label,
                      f"{detection.classification.confidence:.2f}"]
            label = " | ".join(parts)
        label = _vehicle_label(detection, label)
        if detection.plate is not None:
            # Tracked plates are their own detection with a label; image-mode
            # plates are drawn inside their vehicle with a small tag.
            _draw_plate_box(output, detection.plate["box"], scale, thickness, color,
                            tag=detection.class_name != "Plate")

        cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)

        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
        )
        # Keep the label inside the picture.
        text_x = max(0, min(x1, width - text_w))
        text_y = max(y1 - baseline, text_h + baseline)
        cv2.rectangle(
            output,
            (text_x, text_y - text_h - baseline),
            (text_x + text_w, text_y + baseline),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            output, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX,
            scale, (255, 255, 255), thickness, cv2.LINE_AA,
        )
    return output


def summarize(detections):
    """Example: 'Car: 2, Person: 1'."""
    counts = Counter(d.class_name for d in detections if d.class_name != "Overlay")
    if not counts:
        return "no objects detected"
    return ", ".join(f"{name}: {count}" for name, count in sorted(counts.items()))
