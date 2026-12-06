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

# ---------------------------------------------------------------- vehicles
# Used with --detector vehicles / combined. Official Ultralytics COCO models
# (github.com/ultralytics/assets releases v8.4.0).
VEHICLE_MODEL = PROJECT_DIR / "models" / "vehicles" / "yolo26n.pt"           # default
VEHICLE_MODEL_ACCURATE = PROJECT_DIR / "models" / "vehicles" / "yolo26s.pt"  # --accurate
VEHICLE_IMAGE_SIZE = 1280   # small/distant vehicles: n found 82 vs 55 vehicles at 640 on tt3

# Number plates. alpr_26n_india.pt = ishaqinu/yolo26n-license-plate-detection
# fine-tuned with tools/train_plate_detector.py on 376 Indian truck photos
# (witvix dataset, CC-BY-NC-4.0: NON-COMMERCIAL use only). Held-out test photos:
# recall 0.80 -> 0.97, precision 0.86 -> 0.99. The original is alpr_26n.pt.
PLATE_MODEL_PATH = PROJECT_DIR / "models" / "plates" / "alpr_26n_india.pt"
PLATE_CONFIDENCE = 0.3
PLATE_IMAGE_SIZE = 1280      # whole frame; 640 missed most plates in 4K video
PLATE_EVERY_FRAMES = 3       # video WITHOUT tracking: look for plates every 3rd frame
PLATE_OCR_EVERY_FRAMES = 3   # read a tracked plate at most this often (sooner confirmation)
PLATE_MAX_READINGS = 10      # then stop reading that plate
# Plate tracking (video/webcam with --track): plates are detected every frame
# and get their own IDs (P1, P2, ...).
PLATE_TRACK_LOW_CONFIDENCE = 0.1  # weak plate boxes may continue an existing plate ID
PLATE_MATCH_THRESHOLD = 0.9       # same meaning as TRACK_MATCH_THRESHOLD
PLATE_OWNER_MIN_FRAMES = 3        # frames a plate must sit inside a vehicle to belong to it
PLATE_MIN_READINGS = 3            # always read a plate at least this many times...
PLATE_BETTER_VIEW = 1.15          # ...then only if the crop is 15% better (size x sharpness)
PLATE_ACCEPT_SCORE = 0.5     # summed OCR quality needed to report a text
PLATE_SINGLE_READ_CONFIDENCE = 0.8  # one reading alone counts only if this sure
PLATE_INDEPENDENT_FRAMES = 10       # agreeing readings must be this many frames apart
                                    # (3 frames apart they repeated the same misread in tests)

VEHICLE_MIN_SECONDS = 0.25   # a tracked vehicle must be seen this long to be counted
COLOUR_EVERY_FRAMES = 10    # estimate a tracked vehicle's colour this often
COLOUR_SAMPLES = 5           # ...up to this many times, then reuse the vote

MAKE_MODEL_PATH = PROJECT_DIR / "models" / "make_model.pt"  # not available yet

# Number-plate reading (EasyOCR)
EASYOCR_DIR = PROJECT_DIR / "models" / "easyocr"
PLATE_OCR_HEIGHT = 100         # plate crops are resized to this height before OCR
PLATE_MIN_HEIGHT = 12          # crops smaller than this (pixels) are not read
# Max character fixes per reading to fit a format. 2 is safe only because a
# plate is reported when 2+ readings agree (or one clear reading needs 0 fixes).
PLATE_MAX_CORRECTIONS = 2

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
    "Bus": (0, 140, 255),     # orange
    "Truck": (128, 0, 128),   # purple
    "Motorcycle": (255, 255, 0),  # cyan
    "Bicycle": (0, 128, 128),     # olive
    "Plate": (0, 0, 220),         # red
}
PLATE_COLOR = (0, 0, 220)              # red: plate seen, nothing readable yet
PLATE_CANDIDATE_COLOR = (0, 140, 255)  # orange: "~TEXT" best reading, not confirmed
PLATE_CONFIRMED_COLOR = (0, 200, 0)    # green: confirmed by repeated readings
PLATE_PANEL_LINES = 8                  # confirmed plates listed in the corner panel
DEFAULT_COLOR = (0, 0, 255)
