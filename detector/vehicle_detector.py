"""Second detector: an official Ultralytics YOLO26 model trained on COCO.

COCO has the classes bicycle, car, motorcycle, bus and truck. It has no
auto-rickshaw class: autos are usually boxed as car or truck, or missed.
The custom car_person_best.pt model is not touched.
"""

import os

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_OFFLINE", "true")

import numpy as np

from . import config
from .errors import DetectionError
from .safe_load import check_checkpoint

# COCO class number -> our name
COCO_VEHICLES = {1: "Bicycle", 2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}


class VehicleDetector:
    def __init__(self, accurate=False):
        weights = config.VEHICLE_MODEL_ACCURATE if accurate else config.VEHICLE_MODEL
        if not weights.is_file():
            raise DetectionError(
                f"Vehicle model not found: {weights}\n"
                "See README 'Vehicle analytics' for where to download it."
            )
        check_checkpoint(weights)
        from ultralytics import YOLO

        self.model = YOLO(str(weights), task="detect")
        names = self.model.names
        if any(names.get(k, "").lower() != v.lower() for k, v in COCO_VEHICLES.items()):
            raise DetectionError(f"{weights} is not a COCO model (class names differ).")
        self.name = weights.stem
        self.image_size = config.VEHICLE_IMAGE_SIZE

    def detect_raw(self, frame, confidence):
        """Vehicle boxes as arrays: xyxy (N x 4), conf (N), class names (N)."""
        result = self.model.predict(
            frame, conf=confidence, imgsz=input_size(frame, self.image_size),
            classes=list(COCO_VEHICLES),
            # One box per vehicle: without this an SUV/van the model cannot
            # decide on got BOTH a "Car" and a "Truck" box (and two track IDs).
            agnostic_nms=True,
            device=config.DEVICE, verbose=False,
        )[0]
        boxes = result.boxes
        names = [COCO_VEHICLES[int(c)] for c in boxes.cls.tolist()]
        return boxes.xyxy.numpy(), boxes.conf.numpy(), names


def input_size(frame, largest):
    """Model input size: `largest`, but never bigger than the frame itself.

    Enlarging a small frame (e.g. a 640x480 webcam to 1280) adds no detail,
    only work. Rounded up to a multiple of 32, as YOLO needs.
    """
    side = max(frame.shape[:2])
    return min(largest, -(-side // 32) * 32)


def box_iou(a, b):
    """IoU between every box in a (N x 4) and b (M x 4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)
