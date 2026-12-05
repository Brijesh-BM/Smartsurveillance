"""Car + Person detection, tracking and history.

Examples:
    python main.py image samples/sample_car.jpg
    python main.py video path/to/video.mp4 --track
    python main.py webcam --track
    python main.py history list
"""

import argparse
import re
import sys
from datetime import date
from pathlib import Path

from detector import config
from detector.errors import DetectionError


def confidence_value(text):
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a number between 0 and 1")
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError("must be greater than 0 and at most 1")
    return value


def camera_number(text):
    if not text.isdecimal():
        raise argparse.ArgumentTypeError("must be a whole number such as 0 or 1")
    return int(text)


def zone_value(text):
    try:
        values = [float(part) for part in text.split(",")]
    except ValueError:
        values = []
    if (len(values) != 4 or not all(0 <= v <= 1 for v in values)
            or values[0] >= values[2] or values[1] >= values[3]):
        raise argparse.ArgumentTypeError(
            "must be x1,y1,x2,y2 as fractions of the frame, e.g. 0.25,0.33,0.38,0.58")
    return tuple(values)


def date_value(text):
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a date like 2026-11-30")


def webcam_name(text):
    if not text.strip():
        raise argparse.ArgumentTypeError("must not be empty")
    return text.strip()


def parse_arguments():
    parser = argparse.ArgumentParser(description="Detect and track cars and people (CPU).")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--conf", type=confidence_value, default=config.CONFIDENCE,
                        help=f"minimum confidence (default {config.CONFIDENCE})")
    common.add_argument("--model", type=Path, default=config.MODEL_PATH,
                        help="path to the .pt model file")
    common.add_argument("--classify", action="store_true",
                        help="classify each person with the trained MobileNetV3 "
                             "(needs models/person_classifier.pt)")
    common.add_argument("--ignore-zone", action="append", type=zone_value, default=[],
                        metavar="X1,Y1,X2,Y2",
                        help="ignore detections in this area (fractions 0-1 of the frame); "
                             "can be given several times")
    common.add_argument("--accurate", action="store_true",
                        help="bigger input + test-time augmentation: finds more people, "
                             "about 5x slower (always on for images)")

    tracking = argparse.ArgumentParser(add_help=False)
    tracking.add_argument("--track", action="store_true",
                          help="track objects and give them IDs (ByteTrack)")

    modes = parser.add_subparsers(dest="mode", required=True)

    image = modes.add_parser("image", parents=[common], help="detect in an image file")
    image.add_argument("path", type=Path)
    image.add_argument("--no-show", action="store_true", help="only save, open no window")

    video = modes.add_parser("video", parents=[common, tracking],
                             help="detect or track in a video file")
    video.add_argument("path", type=Path)
    video.add_argument("--no-show", action="store_true", help="only save, open no window")

    webcam = modes.add_parser("webcam", parents=[common, tracking],
                              help="detect or track live from a webcam")
    webcam.add_argument("--camera", type=camera_number, default=0,
                        help="camera number (default 0)")
    webcam.add_argument("--name", type=webcam_name, help="name for this webcam session")

    history = modes.add_parser("history", help="look at previous sessions")
    actions = history.add_subparsers(dest="action", required=True)

    filters = argparse.ArgumentParser(add_help=False)
    filters.add_argument("--date", type=date_value, help="only this day, e.g. 2026-11-30")
    filters.add_argument("--from", dest="from_date", type=date_value, help="from this day on")
    filters.add_argument("--to", dest="to_date", type=date_value, help="up to this day")
    filters.add_argument("--type", type=str.capitalize, choices=["Image", "Video", "Webcam"],
                         help="only this detection type")

    actions.add_parser("list", parents=[filters], help="list sessions")
    show = actions.add_parser("show", help="show all details of one session")
    show.add_argument("session_id", help="session ID, the start of one, or 'latest'")
    export = actions.add_parser("export", parents=[filters], help="export sessions to CSV")
    export.add_argument("--output", type=Path, help="CSV file to create")

    return parser.parse_args()


# ---------------------------------------------------------------- history

def run_history(args):
    from detector import history_cli

    if args.action == "show":
        history_cli.show_session(args.session_id)
        return
    filters = {
        "on_date": args.date,
        "from_date": args.from_date,
        "to_date": args.to_date,
        "detection_type": args.type,
    }
    if args.action == "list":
        history_cli.list_sessions(filters)
    else:
        history_cli.export_csv(filters, args.output)


# -------------------------------------------------------------- detection

def create_session(args):
    from detector.session import DetectionSession

    if args.mode == "webcam":
        return DetectionSession("Webcam", args.name or f"Webcam {args.camera}",
                                tracking=args.track, confidence=args.conf)
    return DetectionSession(
        args.mode.capitalize(), args.path.name, str(args.path.absolute()),
        tracking=args.mode == "video" and args.track, confidence=args.conf,
    )


def run_detection(args):
    session = create_session(args)
    annotated = None
    try:
        with session:
            annotated = detect(args, session)
    finally:
        session.print_summary()
    # Shown after the session ends, so viewing time is not counted.
    if annotated is not None and not args.no_show:
        from detector import sources

        sources.show_image(annotated)


def detect(args, session):
    # Imported here so a missing package gives a friendly message.
    try:
        from detector import sources
        from detector.model import CarPersonDetector
        from detector.tracker import ObjectTracker
    except ImportError as error:
        raise DetectionError(
            f"A required package is missing ({error}). Activate the venv and run:\n"
            "    python -m pip install -r requirements.txt"
        ) from error

    # Report a bad input file before spending time loading the model.
    if args.mode == "image":
        sources.check_input_file(args.path, config.IMAGE_EXTENSIONS, "Image")
    elif args.mode == "video":
        sources.check_input_file(args.path, config.VIDEO_EXTENSIONS, "Video")

    classifier = None
    if args.classify:
        # Loaded first, so a missing classifier is reported straight away.
        from detector.classifier import PersonClassifier

        classifier = PersonClassifier()
        print(f"Person classifier loaded: {classifier.architecture}, "
              f"classes {', '.join(classifier.class_names)}")

    print("Loading model on CPU...")
    # Images always use accurate mode: one picture, so speed does not matter.
    accurate = args.accurate or args.mode == "image"
    detector = CarPersonDetector(args.model, args.conf, accurate, args.ignore_zone)
    if accurate:
        print(f"Accurate mode: input {detector.image_size} px with test-time augmentation.")
    if args.ignore_zone:
        print(f"Ignoring detections in {len(args.ignore_zone)} zone(s).")
    if session.tracking:
        if args.mode == "video":
            frame_rate = sources.video_frame_rate(args.path)
        elif accurate:
            frame_rate = config.WEBCAM_ACCURATE_FPS
        else:
            frame_rate = config.WEBCAM_PROCESSING_FPS
        detector = ObjectTracker(detector, frame_rate)
        print(f"Tracking with ByteTrack (lost objects kept {config.TRACK_BUFFER_SECONDS:g} s "
              f"= {detector.buffer_frames} frames at {frame_rate:g} fps).")
    if classifier is not None:
        from detector.person_classification import ClassifyingDetector

        # Runs after tracking, so each track ID can reuse its classification.
        detector = ClassifyingDetector(detector, classifier)

    if args.mode == "image":
        return sources.detect_image(session, detector, args.path)
    if args.mode == "video":
        sources.detect_video(session, detector, args.path, show=not args.no_show)
    else:
        # Keep only characters that are safe in a Windows file name.
        stem = re.sub(r"[^\w-]+", "_", session.source_name)[:80]
        sources.detect_webcam(session, detector, args.camera, stem)
    return None


def main():
    # Never crash while printing unusual characters in file names.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")

    args = parse_arguments()
    try:
        for folder in ("images", "videos", "webcam"):
            (config.OUTPUT_DIR / folder).mkdir(parents=True, exist_ok=True)
        (config.HISTORY_DIR / "reports").mkdir(parents=True, exist_ok=True)

        if args.mode == "history":
            run_history(args)
        else:
            run_detection(args)
    except (DetectionError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped by user.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
