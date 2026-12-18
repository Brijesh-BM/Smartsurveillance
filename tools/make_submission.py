"""Build a zip of the project for submission / sharing.

Includes code, docs, tests, the models that are used, and samples/.
Leaves out venv/ (rebuild it with the README), outputs/ and detection_history/
(your own runs), datasets/ (re-downloadable) and duplicate/unused models.

    python tools/make_submission.py            (the full zip)
    python tools/make_submission.py --extras   (only the big files, for GitHub Releases)
Creates ../CarPersonDetection_submission_<date>.zip next to the project folder.
"""

import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent

# Files git does not track but the project needs.
EXTRA = [
    "car_person_best.pt",
    "models/vehicles/yolo26n.pt",
    "models/vehicles/yolo26s.pt",
    "models/plates/alpr_26n_india.pt",
    "models/plates/alpr_26n.pt",
    "models/easyocr/craft_mlt_25k.pth",
    "models/easyocr/english_g2.pth",
]
EXTRA_FOLDERS = ["samples"]
ALREADY_COMPRESSED = {".mp4", ".avif", ".jpg", ".png", ".zip"}


def tracked_files():
    """Files under git version control (code, docs, tests, tools)."""
    result = subprocess.run(["git", "ls-files"], cwd=PROJECT, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit("git ls-files failed: is this the project folder with its .git?")
    return [line for line in result.stdout.splitlines() if line]


# The big files that are not in the git repository. `--extras` zips only these,
# for the GitHub "Releases" page.
BIG_EXTRAS = [
    "samples/tt.mp4",
    "samples/tt3.mp4",
    "samples/traffic.avif",
    "models/vehicles/yolo26s.pt",
    "models/plates/alpr_26n.pt",
    "models/easyocr/craft_mlt_25k.pth",
    "models/easyocr/english_g2.pth",
]


def make_extras_zip():
    target = PROJECT.parent / f"{PROJECT.name}_samples_and_models.zip"
    missing = [f for f in BIG_EXTRAS if not (PROJECT / f).is_file()]
    if missing:
        sys.exit("Missing files:\n  " + "\n  ".join(missing))
    with zipfile.ZipFile(target, "w") as archive:
        for name in BIG_EXTRAS:
            method = (zipfile.ZIP_STORED if Path(name).suffix.lower() in ALREADY_COMPRESSED
                      else zipfile.ZIP_DEFLATED)
            archive.write(PROJECT / name, name, compress_type=method)   # unzip over the project
    print(f"Created {target} ({len(BIG_EXTRAS)} files, {target.stat().st_size / 1e6:.0f} MB)")


def main():
    if "--extras" in sys.argv:
        return make_extras_zip()
    files = list(tracked_files()) + EXTRA
    for folder in EXTRA_FOLDERS:
        files += [str(p.relative_to(PROJECT).as_posix())
                  for p in sorted((PROJECT / folder).rglob("*")) if p.is_file()]
    files = list(dict.fromkeys(files))   # a file listed twice would be zipped twice
    missing = [f for f in files if not (PROJECT / f).is_file()]
    if missing:
        sys.exit("Missing files, not creating the zip:\n  " + "\n  ".join(missing))

    stamp = datetime.now().strftime("%Y%m%d")
    target = PROJECT.parent / f"{PROJECT.name}_submission_{stamp}.zip"
    with zipfile.ZipFile(target, "w") as archive:
        for name in files:
            method = (zipfile.ZIP_STORED if Path(name).suffix.lower() in ALREADY_COMPRESSED
                      else zipfile.ZIP_DEFLATED)
            archive.write(PROJECT / name, f"{PROJECT.name}/{name}", compress_type=method)
    size = target.stat().st_size / 1e6
    print(f"Created {target} ({len(files)} files, {size:.0f} MB)")


if __name__ == "__main__":
    main()
