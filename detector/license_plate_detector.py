"""Finds number plates in a frame with a separate YOLO plate model.

Weights: models/plates/alpr_26n.pt from Hugging Face
"ishaqinu/yolo26n-license-plate-detection" (YOLO26n, AGPL-3.0), trained on the
Roboflow "License Plate Recognition" dataset (10,125 images, mixed countries).
It was NOT trained on an Indian plate dataset. On tt3.mp4 (Mumbai) it finds
many Indian plates but misses some; fine-tune on Indian plates for real use.
"""

from dataclasses import dataclass

from . import config
from .errors import DetectionError
from .safe_load import check_checkpoint


@dataclass
class PlateBox:
    box: tuple          # (x1, y1, x2, y2) pixels in the full frame
    confidence: float   # plate DETECTOR confidence (not OCR confidence)


class PlateDetector:
    def __init__(self, weights=config.PLATE_MODEL_PATH):
        if not weights.is_file():
            raise DetectionError(
                f"Plate model not found: {weights}\n"
                "See README 'Vehicle analytics' for where to download it."
            )
        check_checkpoint(weights)
        from ultralytics import YOLO

        self.model = YOLO(str(weights), task="detect")
        self.name = weights.stem

    def detect(self, frame, confidence=None):
        """confidence: lowest score kept (the plate tracker also uses weak boxes)."""
        from .vehicle_detector import input_size

        result = self.model.predict(
            frame, conf=confidence or config.PLATE_CONFIDENCE,
            imgsz=input_size(frame, config.PLATE_IMAGE_SIZE),
            device=config.DEVICE, verbose=False,
        )[0]
        return [PlateBox(tuple(int(v) for v in xyxy), float(conf))
                for xyxy, conf in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())]
