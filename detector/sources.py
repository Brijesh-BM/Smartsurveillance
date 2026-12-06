"""The three detection modes: image file, video file and live webcam.

Each mode gets a DetectionSession and fills it with counts and timing.
"""

import time
from datetime import datetime

import cv2
import numpy as np

from . import config
from .errors import DetectionError
from .model import draw_detections, summarize

QUIT_KEYS = {ord("q"), ord("Q"), 27}  # 27 = Esc


# ---------------------------------------------------------------- helpers

def check_input_file(path, allowed_extensions, kind):
    if not path.exists():
        raise DetectionError(f"{kind} file not found: {path}")
    if not path.is_file():
        raise DetectionError(f"Expected a file but got a folder: {path}")
    if path.suffix.lower() not in allowed_extensions:
        allowed = ", ".join(sorted(allowed_extensions))
        raise DetectionError(
            f"Unsupported {kind.lower()} type '{path.suffix}'. Supported: {allowed}"
        )


def new_output_path(folder_name, stem, label, suffix):
    """Example: outputs/videos/street_20261130_143210_tracked.mp4 (never overwrites)."""
    folder = config.OUTPUT_DIR / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = folder / f"{stem}_{stamp}_{label}{suffix}"
    number = 2
    while path.exists():
        path = folder / f"{stem}_{stamp}_{label}_{number}{suffix}"
        number += 1
    return path


def frame_rate_of(capture):
    """(frames per second, known?) Some files do not store a usable rate; then 25."""
    fps = capture.get(cv2.CAP_PROP_FPS)
    if 1 <= fps <= 240:
        return fps, True
    return 25.0, False


def video_frame_rate(path):
    capture = cv2.VideoCapture(str(path))
    try:
        return frame_rate_of(capture)[0]
    finally:
        capture.release()


def open_writer(path, fps, frame):
    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise DetectionError(f"Could not create the output video: {path}")
    return writer


def window_closed(title):
    try:
        return cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def user_wants_to_quit(title):
    return (cv2.waitKey(1) & 0xFF) in QUIT_KEYS or window_closed(title)


def open_window(title):
    # WINDOW_NORMAL lets large pictures fit on the screen.
    cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)


def fit_window(title, frame, max_width=1280, max_height=720):
    height, width = frame.shape[:2]
    factor = min(max_width / width, max_height / height, 1)
    cv2.resizeWindow(title, max(1, int(width * factor)), max(1, int(height * factor)))


# ------------------------------------------------------------------ image

def detect_image(session, detector, path):
    """Detect, save the result, and return the annotated image."""
    check_input_file(path, config.IMAGE_EXTENSIONS, "Image")
    session.start_processing()

    # fromfile + imdecode also works for paths with non-English characters.
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise DetectionError(f"This file is not a readable image: {path}")

    detections = detector.detect(image)
    annotated = draw_detections(image, detections)

    encoded_ok, encoded = cv2.imencode(".jpg", annotated)
    if not encoded_ok:
        raise DetectionError("The result image could not be encoded.")
    output_path = new_output_path("images", path.stem, "detected", ".jpg")
    encoded.tofile(output_path)

    session.output_file = str(output_path)
    session.add_frame(detections)
    session.end_processing()

    print(f"Result: {summarize(detections)}")
    for detection in detections:
        print(f"  {detection.class_name:<8} {detection.confidence:.2f}  box={detection.box}")
    return annotated


def show_image(annotated):
    title = "Image detection - press any key to close"
    open_window(title)
    fit_window(title, annotated)
    cv2.imshow(title, annotated)
    while cv2.waitKey(50) == -1 and not window_closed(title):
        pass
    cv2.destroyAllWindows()


# ------------------------------------------------------------------ video

def shrink(frame, max_width):
    """Resize a frame to at most max_width pixels wide (keeps its shape)."""
    if not max_width or frame.shape[1] <= max_width:
        return frame
    height = round(frame.shape[0] * max_width / frame.shape[1])
    return cv2.resize(frame, (max_width, height), interpolation=cv2.INTER_AREA)


def next_frame(capture, frame_step):
    """Read the next frame to process, skipping frame_step - 1 frames."""
    for _ in range(frame_step - 1):
        if not capture.grab():
            return False, None
    return capture.read()


def detect_video(session, detector, path, show=True, max_width=None, frame_step=1):
    """detector is a CarPersonDetector, or an ObjectTracker for tracking.

    max_width / frame_step make long or 4K videos faster: frames are shrunk
    and only every frame_step-th frame is processed. The output video keeps
    real-time speed (its frame rate is divided by frame_step).
    """
    check_input_file(path, config.VIDEO_EXTENSIONS, "Video")
    session.start_processing()

    capture = cv2.VideoCapture(str(path))
    writer = None
    count = 0
    try:
        ok, frame = capture.read() if capture.isOpened() else (False, None)
        if not ok:
            raise DetectionError(f"This file is not a readable video: {path}")
        frame = shrink(frame, max_width)

        fps, fps_known = frame_rate_of(capture)
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps_known and total > 0:
            session.video_duration = total / fps

        label = "tracked" if session.tracking else "detected"
        output_path = new_output_path("videos", path.stem, label, ".mp4")
        writer = open_writer(output_path, fps / frame_step, frame)

        title = "Video detection - press q to stop"
        if show:
            open_window(title)
            fit_window(title, frame)
            print("Press q or Esc in the video window to stop early.")

        stopped = False
        while ok:
            detections = detector.detect(frame)
            annotated = draw_detections(frame, detections)
            writer.write(annotated)
            session.add_frame(detections)
            count += 1

            if count % 30 == 0:
                progress = f"{count}/{total}" if total > 0 else str(count)
                print(f"Frame {progress}: {summarize(detections)}")
            if show:
                cv2.imshow(title, annotated)
                if user_wants_to_quit(title):
                    stopped = True
                    break
            ok, frame = next_frame(capture, frame_step)
            if ok:
                frame = shrink(frame, max_width)

        if stopped:
            session.stop("Stopped by user in the video window.")
        else:
            if session.video_duration is None and fps_known:
                session.video_duration = count * frame_step / fps
            if total > 0 and count * frame_step < total * 0.95:
                session.note(f"Only {count * frame_step} of about {total} frames could be read; "
                             "the video may be damaged.")
    finally:
        # Runs after errors and Ctrl+C too, so the saved part stays playable.
        capture.release()
        if writer is not None:
            writer.release()
            if count:
                session.output_file = str(output_path)
        if show:
            cv2.destroyAllWindows()
        session.end_processing()


# ----------------------------------------------------------------- webcam

def open_webcam(index):
    """Try DirectShow first (starts fast on Windows), then Media Foundation."""
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        capture = cv2.VideoCapture(index, backend)
        if capture.isOpened() and capture.read()[0]:
            return capture
        capture.release()
    raise DetectionError(
        f"Webcam {index} is not available. Please check that:\n"
        "  - the webcam is connected and its privacy shutter is open\n"
        "  - no other app (Teams, Zoom, Camera) is using it\n"
        "  - Settings > Privacy & security > Camera allows desktop apps\n"
        "  - the camera number is right (try --camera 1)"
    )


class RealTimeRecorder:
    """Records at a fixed frame rate although detection speed changes.

    Frames are repeated or skipped so the video plays at real-life speed.
    """

    def __init__(self, path, fps):
        self.path = path
        self.fps = fps
        self.written = 0
        self._writer = None
        self._start = None

    def write(self, frame):
        now = time.perf_counter()
        if self._writer is None:
            self._writer = open_writer(self.path, self.fps, frame)
            self._start = now
        due = int((now - self._start) * self.fps) + 1 - self.written
        if due > self.fps * 2:  # long pause (e.g. laptop asleep): do not fill it
            self._start += (due - 1) / self.fps
            due = 1
        for _ in range(due):
            self._writer.write(frame)
            self.written += 1

    def release(self):
        if self._writer is not None:
            self._writer.release()


def detect_webcam(session, detector, index=0, file_stem="webcam"):
    capture = open_webcam(index)
    label = "tracked" if session.tracking else "detected"
    recorder = None
    smooth_fps = 0.0
    try:
        recorder = RealTimeRecorder(
            new_output_path("webcam", file_stem, label, ".mp4"), config.WEBCAM_VIDEO_FPS
        )
        title = "Webcam detection - press q to quit"
        open_window(title)
        print("Webcam started and recording. Press q or Esc in the webcam window to quit.")

        failed_reads = 0
        session.start_processing()
        previous = time.perf_counter()
        while True:
            ok, frame = capture.read()
            if not ok:
                failed_reads += 1
                if failed_reads >= 30:
                    raise DetectionError("The webcam stopped sending pictures.")
                time.sleep(0.03)
                continue
            failed_reads = 0

            detections = detector.detect(frame)
            annotated = draw_detections(frame, detections)

            now = time.perf_counter()
            current_fps = 1 / max(now - previous, 1e-6)
            previous = now
            smooth_fps = 0.9 * smooth_fps + 0.1 * current_fps if smooth_fps else current_fps
            cv2.putText(
                annotated, f"FPS: {smooth_fps:.1f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA,
            )

            recorder.write(annotated)
            session.add_frame(detections)
            cv2.imshow(title, annotated)
            if user_wants_to_quit(title):
                break
    finally:
        # Runs after errors and Ctrl+C too, so the recording stays playable.
        capture.release()
        if recorder is not None:
            recorder.release()
            if recorder.written:
                session.output_file = str(recorder.path)
        cv2.destroyAllWindows()
        session.end_processing()
    print(f"Webcam closed. Last speed: {smooth_fps:.1f} frames per second.")
