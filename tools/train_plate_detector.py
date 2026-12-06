"""Fine-tune the number-plate detector on Indian plates (runs on the CPU).

Dataset: datasets/indian_truck_plates  (Hugging Face "witvix/indian-truck-
license-plates-sample", 470 photos / 589 plates, CC-BY-NC-4.0: the trained
model may only be used NON-COMMERCIALLY). Mostly trucks, buses and vans.

Steps:
  1. split the photos 80/10/10 into train / val / test (fixed seed; one photo
     per vehicle, so no vehicle is in two splits)
  2. measure the current model on the test photos ("before")
  3. fine-tune, starting from the current plate model
  4. measure the new model on the same test photos ("after")

Usage (from the project folder):
    python tools/train_plate_detector.py --epochs 40
    python tools/train_plate_detector.py --evaluate-only
"""

import argparse
import os
import random
import shutil
import sys
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from detector.safe_load import check_checkpoint  # noqa: E402

DATA = PROJECT / "datasets" / "indian_truck_plates"
SPLIT = PROJECT / "datasets" / "plates_split"
START = PROJECT / "models" / "plates" / "alpr_26n.pt"
RESULT = PROJECT / "models" / "plates" / "alpr_26n_india.pt"
RUNS = PROJECT / "models" / "plates" / "training_runs"


def make_split(seed=0):
    """Write image lists for train/val/test and a YOLO data file."""
    images = sorted((DATA / "images").glob("*.jpg"))
    images = [p for p in images if (DATA / "labels" / f"{p.stem}.txt").exists()]
    random.Random(seed).shuffle(images)
    n_test = n_val = round(len(images) * 0.10)
    parts = {"test": images[:n_test], "val": images[n_test:n_test + n_val],
             "train": images[n_test + n_val:]}
    SPLIT.mkdir(parents=True, exist_ok=True)
    for name, files in parts.items():
        # YOLO finds each label by swapping /images/ for /labels/ in the path.
        (SPLIT / f"{name}.txt").write_text("\n".join(str(p) for p in files) + "\n")
    data_file = SPLIT / "plates.yaml"
    data_file.write_text(
        f"path: {SPLIT.as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
        "names:\n  0: License_Plate\n"
    )
    print("Split:", {k: len(v) for k, v in parts.items()}, "photos")
    return data_file


def no_font_download():
    # Ultralytics tries to download a font for plots; we draw no plots.
    import ultralytics.data.utils as data_utils

    data_utils.check_font = lambda *args, **kwargs: None


def evaluate(weights, data_file, label):
    from ultralytics import YOLO

    metrics = YOLO(str(weights)).val(
        data=str(data_file), split="test", imgsz=640, batch=8, device="cpu",
        workers=0, plots=False, verbose=False, project=str(RUNS), name="eval", exist_ok=True,
    )
    box = metrics.box
    print(f"{label:<8} test photos: precision {box.mp:.3f}  recall {box.mr:.3f}  "
          f"mAP50 {box.map50:.3f}  mAP50-95 {box.map:.3f}")
    return box


def train(data_file, epochs, batch):
    from ultralytics import YOLO

    model = YOLO(str(START))
    model.train(
        data=str(data_file), epochs=epochs, imgsz=640, batch=batch, device="cpu",
        workers=0, patience=10, plots=False, project=str(RUNS), name="india",
        exist_ok=True, seed=0, deterministic=True,
        # Extra augmentation for tilted / angled plates:
        degrees=10, shear=3, perspective=0.0005,
    )
    best = RUNS / "india" / "weights" / "best.pt"
    shutil.copyfile(best, RESULT)
    print("Saved:", RESULT)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    if not (DATA / "images").is_dir():
        sys.exit(f"Dataset not found: {DATA}")
    check_checkpoint(START)
    no_font_download()
    data_file = make_split()
    evaluate(START, data_file, "BEFORE")
    if RESULT.exists():
        evaluate(RESULT, data_file, "AFTER")
    if args.evaluate_only:
        return
    train(data_file, args.epochs, args.batch)
    evaluate(RESULT, data_file, "AFTER")


if __name__ == "__main__":
    main()
