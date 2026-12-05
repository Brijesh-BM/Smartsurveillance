"""MobileNetV3 image classifier for person crops (e.g. Cleaner / Peon / Other).

This file knows nothing about YOLO, tracking or videos. It only answers:
"given this picture of one person, which class is it, and how sure are you?"

Weights file format (a dict saved with torch.save):
    {
        "architecture": "mobilenet_v3_large" or "mobilenet_v3_small",
        "class_names":  ["Cleaner", "Other", "Peon"],   # index order of the output
        "image_size":   224,
        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
        "state_dict":   model.state_dict(),
    }
The training script must use the same preprocess() as below.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from . import config
from .errors import DetectionError

ARCHITECTURES = ("mobilenet_v3_large", "mobilenet_v3_small")
REQUIRED_KEYS = ("architecture", "class_names", "image_size", "mean", "std", "state_dict")


@dataclass
class Classification:
    label: str
    confidence: float  # probability of `label`, 0..1


def preprocess(crop_bgr, image_size, mean, std):
    """Turn an OpenCV crop (H x W x 3, BGR, 0-255) into a model input array.

    1. BGR -> RGB (torchvision models are trained on RGB).
    2. Pad to a square with grey, so a tall person is not squashed.
    3. Resize to image_size x image_size.
    4. Scale 0-255 to 0-1, then normalise with mean/std.
    5. H x W x C -> C x H x W, the order PyTorch expects.
    """
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    side = max(height, width)
    top = (side - height) // 2
    left = (side - width) // 2
    square = cv2.copyMakeBorder(
        rgb, top, side - height - top, left, side - width - left,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    resized = cv2.resize(square, (image_size, image_size), interpolation=cv2.INTER_AREA)
    scaled = resized.astype(np.float32) / 255.0
    normalised = (scaled - np.array(mean, np.float32)) / np.array(std, np.float32)
    return normalised.transpose(2, 0, 1)


class PersonClassifier:
    def __init__(self, weights_path=config.CLASSIFIER_PATH):
        if not weights_path.is_file():
            raise DetectionError(
                f"No trained person classifier found at: {weights_path}\n"
                "Person classification (Cleaner / Peon / Other) cannot run yet. A MobileNetV3\n"
                "must first be trained on labelled person crops. See the README section\n"
                "'Person classification'. Run without --classify to detect and track only."
            )

        import torch
        from torchvision import models

        try:
            # weights_only=True: only tensors and plain values are loaded, never code.
            checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
        except Exception as error:
            raise DetectionError(
                f"Could not read the classifier file: {weights_path}\nDetails: {error}"
            ) from error

        missing = [key for key in REQUIRED_KEYS if key not in checkpoint]
        if missing:
            raise DetectionError(f"Classifier file is missing: {', '.join(missing)}")
        if checkpoint["architecture"] not in ARCHITECTURES:
            raise DetectionError(
                f"Unknown classifier architecture '{checkpoint['architecture']}'. "
                f"Expected one of: {', '.join(ARCHITECTURES)}"
            )

        self.class_names = list(checkpoint["class_names"])
        self.image_size = int(checkpoint["image_size"])
        self.mean = checkpoint["mean"]
        self.std = checkpoint["std"]
        self.architecture = checkpoint["architecture"]

        # Build an empty network of the right shape, then fill it with the
        # trained numbers. weights=None: nothing is downloaded.
        build = getattr(models, self.architecture)
        self.model = build(weights=None, num_classes=len(self.class_names))
        try:
            self.model.load_state_dict(checkpoint["state_dict"])
        except RuntimeError as error:
            raise DetectionError(
                "The classifier weights do not match the architecture or class list.\n"
                f"Details: {error}"
            ) from error
        self.model.eval()  # inference mode: no dropout, fixed batch-norm
        self._torch = torch

    def predict_probabilities(self, crop_bgr):
        """Probability of every class, in class_names order."""
        array = preprocess(crop_bgr, self.image_size, self.mean, self.std)
        batch = self._torch.from_numpy(array).unsqueeze(0)  # add batch dimension
        with self._torch.inference_mode():
            logits = self.model(batch)
            probabilities = self._torch.softmax(logits, dim=1)[0]
        return probabilities.numpy()

    def classify(self, crop_bgr):
        return self.to_classification(self.predict_probabilities(crop_bgr))

    def to_classification(self, probabilities):
        best = int(np.argmax(probabilities))
        return Classification(self.class_names[best], float(probabilities[best]))
