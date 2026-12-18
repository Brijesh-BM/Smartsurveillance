"""A second opinion on plate readings, from a different OCR engine (EasyOCR).

Why: on 40 hand-checked plates from tt3.mp4, RapidOCR alone confirmed 30
plates and 7 of them were wrong (mostly 4 read as 2). When RapidOCR and EasyOCR
both confirmed a plate, all 9 were right. So:

    verified   both readers agree on the text
    probable   RapidOCR confirmed it, the second reader has not confirmed it
    disputed   the second reader confirmed a DIFFERENT text
    (empty)    not confirmed by the first reader either

The second reader is slow (about 0.5 s per crop on this CPU) and takes a while to
load, so it only runs on plates that already have a reading, in its own thread.
"""

from __future__ import annotations

import threading

import numpy as np

VERIFIED, PROBABLE, DISPUTED, NONE = "verified", "probable", "disputed", ""


def plate_tier(text: str | None, confirmed: bool, second: dict | None) -> str:
    """Decide the tier of one plate.

    text       best text of the first reader (confirmed text, or its best guess)
    confirmed  whether the first reader's voter confirmed that text
    second     PlateVotes.summary() of the second reader, or None
    """
    if not text:
        return NONE
    if second is not None and second["status"] == "Read":
        if second["text"] == text:
            return VERIFIED  # two different readers agree, even if the first is still unsure
        return DISPUTED if confirmed else NONE
    return PROBABLE if confirmed else NONE


def counts_as_valid(tier: str) -> bool:
    """Verified and probable plates are shown as valid; disputed ones are not."""
    return tier in (VERIFIED, PROBABLE)


class SecondReader:
    """EasyOCR, loaded the first time it is needed (about 25 s), one read at a time."""

    def __init__(self) -> None:
        self._reader = None
        self._lock = threading.Lock()
        self.error: str | None = None

    def warm(self) -> None:
        """Load the engine now (called at start-up, in the background)."""
        with self._lock:
            self._load()

    def _load(self) -> None:
        if self._reader is None:
            from detector.plate_ocr import PlateReader

            self._reader = PlateReader()

    def read(self, crop_bgr: np.ndarray):
        with self._lock:
            self._load()
            return self._reader.read(crop_bgr)
