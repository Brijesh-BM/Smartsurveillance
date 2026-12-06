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


def line_value(text):
    try:
        values = [float(part) for part in text.split(",")]
    except ValueError:
        values = []
    if (len(values) != 4 or not all(0 <= v <= 1 for v in values)
            or (values[0], values[1]) == (values[2], values[3])):
        raise argparse.ArgumentTypeError(
            "must be x1,y1,x2,y2: two different points as fractions of the frame, "
            "e.g. 0,0.7,1,0.7 for a horizontal line")
    return tuple(values)


def width_value(text):
    if not text.isdecimal() or not 320 <= int(text) <= 7680:
        raise argparse.ArgumentTypeError("must be a width in pixels between 320 and 7680")
    return int(text)


def step_value(text):
    if not text.isdecimal() or not 1 <= int(text) <= 10:
        raise argparse.ArgumentTypeError("must be a whole number from 1 to 10")
    return int(text)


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
    # Parked features (need training data first, see README "Future work"):
    # kept working for when a model exists, but hidden from --help.
    common.add_argument("--classify", action="store_true", help=argparse.SUPPRESS)
    common.add_argument("--ignore-zone", action="append", type=zone_value, default=[],
                        metavar="X1,Y1,X2,Y2",
                        help="ignore detections in this area (fractions 0-1 of the frame); "
                             "can be given several times")
    common.add_argument("--accurate", action="store_true",
                        help="bigger input + test-time augmentation: finds more people, "
                             "about 5x slower (always on for images); with vehicles: "
                             "uses the larger yolo26s model")
    common.add_argument("--detector", choices=["carperson", "vehicles", "combined"],
                        default="carperson",
                        help="carperson: your trained Car/Person model (default); "
                             "vehicles: COCO model for car/bus/truck/motorcycle/bicycle; "
                             "combined: both (persons from your model, vehicles from COCO)")
    common.add_argument("--plates", action="store_true",
                        help="vehicles/combined: find number plates and read them (EasyOCR)")
    common.add_argument("--make-model", action="store_true", help=argparse.SUPPRESS)

    tracking = argparse.ArgumentParser(add_help=False)
    tracking.add_argument("--track", action="store_true",
                          help="track objects and give them IDs (ByteTrack)")
    tracking.add_argument("--moving-camera", action="store_true",
                          help="with --track: the camera moves (handheld, dashcam); "
                               "compensates camera motion (BoT-SORT + optical flow)")
    tracking.add_argument("--count-line", type=line_value, metavar="X1,Y1,X2,Y2",
                          help="vehicles/combined with --track: count vehicles crossing "
                               "this line (fractions 0-1 of the frame)")

    modes = parser.add_subparsers(dest="mode", required=True)

    image = modes.add_parser("image", parents=[common], help="detect in an image file")
    image.add_argument("path", type=Path)
    image.add_argument("--no-show", action="store_true", help="only save, open no window")

    video = modes.add_parser("video", parents=[common, tracking],
                             help="detect or track in a video file")
    video.add_argument("path", type=Path)
    video.add_argument("--no-show", action="store_true", help="only save, open no window")
    video.add_argument("--max-width", type=width_value,
                       help="shrink frames to this width first, e.g. 1920 for 4K video (faster)")
    video.add_argument("--frame-step", type=step_value, default=1,
                       help="process every Nth frame, e.g. 2 (faster; output keeps real speed)")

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
    vehicles = actions.add_parser("vehicles", parents=[filters],
                                  help="list tracked vehicles; search by plate or ID")
    vehicles.add_argument("--session", help="only this session (ID, start of ID, or 'latest')")
    vehicles.add_argument("--plate", help="plate text to search for (part of it is enough)")
    vehicles.add_argument("--track-id", type=int, help="tracking ID to search for")

    args = parser.parse_args()
    if args.mode != "history":
        if args.detector == "carperson" and (args.plates or args.make_model):
            parser.error("--plates and --make-model need --detector vehicles or combined")
        if getattr(args, "count_line", None) and not (args.track and args.detector != "carperson"):
            parser.error("--count-line needs --track and --detector vehicles or combined")
        if getattr(args, "moving_camera", False) and not args.track:
            parser.error("--moving-camera needs --track")
        if getattr(args, "max_width", None) and args.plates:
            # Measured on tt3.mp4: at 1920 px plates are read at half resolution and
            # a wrong plate (23BH9215D for 23BH9715D) was confirmed.
            parser.error("--max-width cannot be used with --plates: smaller frames "
                         "cause wrong plate readings. Use --frame-step to go faster.")
    return args


# ---------------------------------------------------------------- history

def run_history(args):
    from detector import history_cli

    if args.action == "show":
        history_cli.show_session(args.session_id)
        return
    if args.action == "vehicles":
        history_cli.list_vehicles(args.session, args.plate, args.track_id,
                                  args.date, args.type)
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
        session = DetectionSession("Webcam", args.name or f"Webcam {args.camera}",
                                   tracking=args.track, confidence=args.conf)
    else:
        session = DetectionSession(
            args.mode.capitalize(), args.path.name, str(args.path.absolute()),
            tracking=args.mode == "video" and args.track, confidence=args.conf,
        )
    session.detector = args.detector
    return session


def source_frame_rate(args, accurate):
    from detector import sources

    if args.mode == "video":
        # Trackers count processed frames, so skipped frames lower the rate.
        return sources.video_frame_rate(args.path) / args.frame_step
    if args.mode == "webcam":
        return config.WEBCAM_ACCURATE_FPS if accurate else config.WEBCAM_PROCESSING_FPS
    return 1.0  # a single image


def build_vehicle_pipeline(args, session, accurate):
    """Load the vehicle modules chosen on the command line."""
    from detector.vehicle_detector import VehicleDetector
    from detector.vehicle_pipeline import VehiclePipeline

    make_model = plate_detector = plate_reader = None
    if args.make_model:
        from detector.vehicle_classifier import MakeModelClassifier

        make_model = MakeModelClassifier()  # fails clearly: no trained model yet
    print("Loading vehicle model on CPU...")
    vehicles = VehicleDetector(accurate)
    car_person = None
    if args.detector == "combined":
        from detector.model import CarPersonDetector

        car_person = CarPersonDetector(args.model, args.conf, accurate or args.mode == "image")
    if args.plates:
        from detector.license_plate_detector import PlateDetector
        from detector.plate_ocr import PlateReader

        plate_detector = PlateDetector()
        if args.mode != "image" and not session.tracking:
            print("Note: plates are found but not read without --track "
                  "(readings are combined per tracked vehicle).")
        else:
            plate_reader = PlateReader()
    frame_rate = source_frame_rate(args, accurate)
    pipeline = VehiclePipeline(
        args.detector, vehicles, args.conf, frame_rate, session.tracking,
        car_person=car_person, plate_detector=plate_detector, plate_reader=plate_reader,
        make_model=make_model, ignore_zones=args.ignore_zone,
        count_line=getattr(args, "count_line", None),
        moving_camera=getattr(args, "moving_camera", False),
    )
    parts = [f"vehicles: {vehicles.name} (COCO) at {vehicles.image_size} px"]
    if car_person:
        parts.append(f"persons: {args.model.name}")
    if plate_detector:
        parts.append(f"plates: {plate_detector.name}" + (" + EasyOCR" if plate_reader else ""))
    session.detector = f"{args.detector} ({'; '.join(parts)})"
    print("Detector:", session.detector)
    if session.tracking:
        print(f"Tracking with ByteTrack (lost objects kept {config.TRACK_BUFFER_SECONDS:g} s "
              f"= {pipeline.buffer_frames} frames at {frame_rate:g} fps).")
    session.analytics_source = pipeline.analytics
    return pipeline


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

    if args.detector != "carperson":
        detector = build_vehicle_pipeline(args, session, args.accurate)
        if classifier is not None:
            from detector.person_classification import ClassifyingDetector

            detector = ClassifyingDetector(detector, classifier)
        return run_source(args, session, detector)

    print("Loading model on CPU...")
    # Images always use accurate mode: one picture, so speed does not matter.
    accurate = args.accurate or args.mode == "image"
    detector = CarPersonDetector(args.model, args.conf, accurate, args.ignore_zone)
    if accurate:
        print(f"Accurate mode: input {detector.image_size} px with test-time augmentation.")
    if args.ignore_zone:
        print(f"Ignoring detections in {len(args.ignore_zone)} zone(s).")
    if session.tracking:
        frame_rate = source_frame_rate(args, accurate)
        detector = ObjectTracker(detector, frame_rate, args.moving_camera)
        print(f"Tracking with ByteTrack (lost objects kept {config.TRACK_BUFFER_SECONDS:g} s "
              f"= {detector.buffer_frames} frames at {frame_rate:g} fps).")
    if classifier is not None:
        from detector.person_classification import ClassifyingDetector

        # Runs after tracking, so each track ID can reuse its classification.
        detector = ClassifyingDetector(detector, classifier)
    return run_source(args, session, detector)


def run_source(args, session, detector):
    from detector import sources

    if args.mode == "image":
        return sources.detect_image(session, detector, args.path)
    if args.mode == "video":
        sources.detect_video(session, detector, args.path, show=not args.no_show,
                             max_width=args.max_width, frame_step=args.frame_step)
    else:
        # Keep only characters that are safe in a Windows file name.
        stem = re.sub(r"[^\w-]+", "_", session.source_name)[:80]
        sources.detect_webcam(session, detector, args.camera, stem)
    return None


def main():
    # Never crash while printing unusual characters in file names.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # not when output is captured (tools/check_project.py)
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
