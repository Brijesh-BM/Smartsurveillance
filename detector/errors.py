"""Errors shown to the user as a short message instead of a traceback."""


class DetectionError(Exception):
    """A problem the user can fix (missing file, no webcam, ...)."""
