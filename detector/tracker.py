"""Object tracking with ByteTrack: gives each car and person an ID number."""

import tempfile
from pathlib import Path

from . import config
from .errors import DetectionError


class ObjectTracker:
    """Wraps the detector and remembers objects from one frame to the next.

    Create a new ObjectTracker for every video or webcam session, so IDs
    start again at 1.
    """

    def __init__(self, detector, frame_rate):
        try:
            import lap  # noqa: F401  (ByteTrack needs this package)
        except ImportError as error:
            raise DetectionError(
                "Tracking needs the 'lap' package. Run:\n"
                "    python -m pip install -r requirements.txt"
            ) from error

        self.detector = detector
        # How many frames a lost object is remembered: the same time span
        # whatever the frame rate of the video or webcam.
        self.buffer_frames = max(1, round(config.TRACK_BUFFER_SECONDS * frame_rate))

        # ByteTrack starts an ID from a confident box (--conf), and may keep an
        # existing ID alive with a weaker box (low threshold).
        confidence = detector.confidence
        self.low_confidence = min(config.TRACK_LOW_CONFIDENCE, confidence / 2)
        settings = {
            "tracker_type": "bytetrack",
            "track_high_thresh": confidence,
            "track_low_thresh": self.low_confidence,
            "new_track_thresh": confidence,
            "track_buffer": self.buffer_frames,
            "match_thresh": config.TRACK_MATCH_THRESHOLD,
            "fuse_score": True,
        }
        # Ultralytics reads tracker settings from a YAML file, so write one to
        # a temporary folder (deleted automatically).
        self._folder = tempfile.TemporaryDirectory(prefix="bytetrack_")
        self._yaml = Path(self._folder.name) / "bytetrack.yaml"
        lines = [f"{key}: {value}" for key, value in settings.items()]
        self._yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._first_frame = True

    def detect(self, frame):
        """Like CarPersonDetector.detect, but every Detection has a track_id."""
        result = self.detector.model.track(
            frame,
            persist=not self._first_frame,  # False on frame 1 = start fresh
            tracker=str(self._yaml),
            conf=self.low_confidence,
            imgsz=self.detector.image_size,
            augment=self.detector.augment,
            device=config.DEVICE,
            verbose=False,
        )[0]
        self._first_frame = False
        # Boxes without an ID are not confirmed as real objects yet.
        detections = self.detector.to_detections(result)
        return [detection for detection in detections if detection.track_id is not None]
