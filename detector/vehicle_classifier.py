"""Vehicle make / model recognition (e.g. "Tata Nexon") - INTERFACE ONLY.

Vehicle *type* (Car, Bus, Truck...) comes from the COCO detector. Make and
model are a different, much finer task. No verified model for Indian makes
and models (Maruti Suzuki, Tata, Mahindra, Hyundai India...) was found, and
public sets such as Stanford Cars contain 2012-era US/European models.
So this module only defines how a trained model will plug in later.

Expected weights file (models/make_model.pt), same format as the person
classifier (see detector/classifier.py):
    {"architecture": "mobilenet_v3_large", "class_names": ["Tata Nexon", ...],
     "image_size": 224, "mean": [...], "std": [...], "state_dict": ...}
"""

from . import config
from .classifier import PersonClassifier
from .errors import DetectionError


class MakeModelClassifier(PersonClassifier):
    """Same loading and preprocessing as the MobileNetV3 person classifier."""

    def __init__(self, weights_path=config.MAKE_MODEL_PATH):
        if not weights_path.is_file():
            raise DetectionError(
                f"No trained make/model classifier at: {weights_path}\n"
                "Make/model recognition cannot run yet: it needs a model trained on "
                "labelled crops of Indian vehicles (see README)."
            )
        super().__init__(weights_path)
