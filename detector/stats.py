"""Counts detections during one session."""

from collections import Counter, defaultdict


class SessionStats:
    """Keeps two different kinds of numbers apart:

    * frame detections: every box in every frame. One car visible in 100
      frames adds 100.
    * unique objects: one per tracking ID. Only exists when tracking is on.
    """

    def __init__(self, tracking):
        self.tracking = tracking
        self.frames = 0
        self._detections = Counter()
        self._classes_per_id = defaultdict(Counter)  # track id -> class votes

    def add_frame(self, detections):
        self.frames += 1
        for detection in detections:
            self._detections[detection.class_name] += 1
            if self.tracking and detection.track_id is not None:
                self._classes_per_id[detection.track_id][detection.class_name] += 1

    def total(self, class_name):
        return self._detections[class_name]

    def unique_ids(self, class_name):
        """Sorted IDs of this class, or None when tracking is off.

        If the model changed its mind about an object, the object is counted
        once, as the class it had most often.
        """
        if not self.tracking:
            return None
        return sorted(
            track_id
            for track_id, votes in self._classes_per_id.items()
            if votes.most_common(1)[0][0] == class_name
        )
