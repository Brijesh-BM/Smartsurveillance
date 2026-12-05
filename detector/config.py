"""All the settings you are likely to change live here."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "car_person_best.pt"
OUTPUT_DIR = PROJECT_DIR / "outputs"         # images/, videos/ and webcam/ inside
HISTORY_DIR = PROJECT_DIR / "detection_history"  # history.db and reports/ inside

DEVICE = "cpu"          # no NVIDIA GPU / CUDA needed
IMAGE_SIZE = 640        # same size the model was trained with

# "Accurate" mode (always for images, --accurate for video/webcam): bigger input
# plus test-time augmentation (the model also looks at flipped/rescaled copies).
# On the validation images: Person mAP50 0.489 -> 0.557, recall 0.48 -> 0.59,
# Car unchanged (mAP50-95 0.823 -> 0.822), but about 5x slower on this CPU.
ACCURATE_IMAGE_SIZE = 960
ACCURATE_AUGMENT = True
CONFIDENCE = 0.25       # detections below this score are hidden

# Tracking (ByteTrack)
TRACK_LOW_CONFIDENCE = 0.1   # weaker boxes may still continue an existing ID
# Seconds a lost object keeps its ID. ByteTrack counts frames, so this is
# converted with the source's frame rate (2 s = 50 frames at 25 fps).
TRACK_BUFFER_SECONDS = 2.0
WEBCAM_PROCESSING_FPS = 15   # webcam frames processed per second (measured 14-20 here)
WEBCAM_ACCURATE_FPS = 4      # the same with --accurate (measured 3.7 here)
# Matching cost limit (1 - overlap x score). 0.9 = looser than Ultralytics' 0.8:
# on tt1.mp4 person IDs fell 148 -> 110 and re-numbered people 57 -> 18.
# Lower it (0.85, 0.8) if IDs jump between people in your footage.
TRACK_MATCH_THRESHOLD = 0.9

WEBCAM_VIDEO_FPS = 15        # frame rate of recorded webcam videos

# Person classification (MobileNetV3), used only with --classify.
# The weights file must be trained on your own labelled person crops; it also
# stores the class names (e.g. Cleaner, Peon, Other). See README.
CLASSIFIER_PATH = PROJECT_DIR / "models" / "person_classifier.pt"
CLASSIFY_CLASS = "Person"         # only boxes of this class are classified
CLASSIFIER_MIN_CROP = 32          # pixels; smaller crops are not classified
CLASSIFIER_MIN_CONFIDENCE = 0.5   # below this, the plain Person label is shown
CLASSIFY_EVERY_FRAMES = 10        # tracking: classify an ID at most this often
CLASSIFY_MAX_PER_TRACK = 5        # tracking: then keep reusing the average

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv"}

# The names stored inside car_person_best.pt (0=Car, 1=Person) are swapped:
# on the validation images, id 0 boxes were people and id 1 boxes were cars in
# 2,494 of 2,501 matches. So the correct names are set here and the .pt file is
# left unchanged. If you use a retrained model with correct names, set this to
# None to use the names stored in the model.
CLASS_NAMES = {0: "Person", 1: "Car"}

# Box colours in OpenCV's Blue-Green-Red order.
CLASS_COLORS = {
    "Car": (255, 140, 0),     # blue
    "Person": (0, 200, 0),    # green
}
DEFAULT_COLOR = (0, 0, 255)
