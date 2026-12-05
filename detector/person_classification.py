"""Connects the person classifier to YOLO detections (and tracking IDs).

Flow per frame:
    frame -> YOLO (+ ByteTrack) -> Person boxes -> crop -> MobileNetV3
                                    Car boxes   -> unchanged

With tracking, a person is not classified in every frame. Each track ID is
classified a few times, spread over time, and the averaged answer is reused.
"""

from . import config


def crop_box(frame, box, min_size=config.CLASSIFIER_MIN_CROP):
    """Cut a box out of the frame. Returns None if the crop is unusable.

    Boxes can reach outside the picture (especially smoothed tracking
    boxes), so the coordinates are clamped to the image first.
    """
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 - x1 < min_size or y2 - y1 < min_size:
        return None  # empty, inverted, or too small to recognise anything
    return frame[y1:y2, x1:x2]


class TrackVotes:
    """Average class probabilities collected for one track ID."""

    def __init__(self):
        self.total = None
        self.count = 0
        self.last_frame = -10**9   # frame number of the last classification
        self.last_seen = 0         # frame number the ID was last on screen

    def add(self, probabilities, frame_number):
        self.total = probabilities.copy() if self.total is None else self.total + probabilities
        self.count += 1
        self.last_frame = frame_number

    def average(self):
        return self.total / self.count


class ClassifyingDetector:
    """Wraps a detector (or tracker) and adds person classifications.

    It has the same detect(frame) method, so the image, video and webcam
    code does not need to know whether classification is on.
    """

    def __init__(self, detector, classifier):
        self.detector = detector
        self.classifier = classifier
        self.frame_number = 0
        self._votes = {}  # track id -> TrackVotes

    def detect(self, frame):
        detections = self.detector.detect(frame)
        self.frame_number += 1
        for detection in detections:
            if detection.class_name != config.CLASSIFY_CLASS:
                continue  # cars are never sent to the classifier
            if detection.track_id is None:
                detection.classification = self._classify_now(frame, detection)
            else:
                detection.classification = self._classify_track(frame, detection)
        self._forget_old_tracks()
        return detections

    def _classify_now(self, frame, detection):
        """Without tracking: classify this box on its own."""
        crop = crop_box(frame, detection.box)
        if crop is None:
            return None
        return self._shown_if_confident(self.classifier.predict_probabilities(crop))

    def _classify_track(self, frame, detection):
        """With tracking: classify now and then, and reuse the average."""
        votes = self._votes.setdefault(detection.track_id, TrackVotes())
        votes.last_seen = self.frame_number
        due = (votes.count < config.CLASSIFY_MAX_PER_TRACK
               and self.frame_number - votes.last_frame >= config.CLASSIFY_EVERY_FRAMES)
        if due:
            crop = crop_box(frame, detection.box)
            if crop is not None:
                votes.add(self.classifier.predict_probabilities(crop), self.frame_number)
        if votes.count == 0:
            return None
        return self._shown_if_confident(votes.average())

    def _shown_if_confident(self, probabilities):
        result = self.classifier.to_classification(probabilities)
        if result.confidence < config.CLASSIFIER_MIN_CONFIDENCE:
            return None  # unsure: show the plain Person label
        return result

    def _forget_old_tracks(self):
        """Free memory for IDs that have not been seen for a while."""
        buffer_frames = getattr(self.detector, "buffer_frames", 30)
        limit = self.frame_number - buffer_frames * 4
        for track_id in [k for k, v in self._votes.items() if v.last_seen < limit]:
            del self._votes[track_id]
