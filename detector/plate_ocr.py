"""Reads text from number-plate crops with EasyOCR, and checks Indian formats.

Only plate crops are read, never whole frames. The result keeps the raw OCR
text, the cleaned text, the OCR confidence (separate from the plate
detector's confidence) and whether the text matches an Indian format.
A matching format does NOT prove that a plate is genuine.
"""

import re
from dataclasses import dataclass

import cv2
import numpy as np

from . import config
from .errors import DetectionError

ALLOWED = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Indian state / union-territory codes used on registration plates.
STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ", "HP",
    "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP", "MZ", "NL",
    "OD", "OR", "PB", "PY", "RJ", "SK", "TG", "TN", "TR", "TS", "UK", "UP", "WB",
}

# Letters and digits OCR often confuses. Used only where the format demands
# a digit (or a letter) at that position.
TO_DIGIT = {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "S": "5",
            "G": "6", "B": "8", "T": "7", "A": "4"}
TO_LETTER = {v: k for k, v in {"O": "0", "I": "1", "Z": "2", "S": "5", "G": "6",
                               "B": "8", "T": "7", "A": "4"}.items()}
# In the series letters I and O are never used, so 0 -> D and 1 has no safe letter.
TO_SERIES_LETTER = {**TO_LETTER, "0": "D"}
del TO_SERIES_LETTER["1"]

# Patterns as letter (L) / digit (D) templates.
#   normal: MH 02 AB 1234  ->  LL D{1,2} L{0,3} DDDD
#   BH series: 23 BH 1234 AB  ->  DD BH DDDD L{1,2}
TEMPLATES = (
    [("normal", "LL" + "D" * d + "L" * s + "DDDD") for d in (2, 1) for s in (2, 1, 3, 0)]
    + [("bh", "DDLLDDDD" + "L" * s) for s in (1, 2)]
)
VALID_NORMAL = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}$")
VALID_BH = re.compile(r"^\d{2}BH\d{4}[A-Z]{1,2}$")


@dataclass
class PlateReading:
    raw: str            # what EasyOCR returned (letters/digits only)
    text: str           # after format-based corrections ("" if none fitted)
    ocr_confidence: float
    valid_format: bool
    corrections: int    # characters changed to fit the format


# Letters OCR mixes up with each other; tried only on an invalid state code.
STATE_LETTER_FIXES = {"H": "MN", "M": "HN", "N": "MH", "W": "M", "O": "DG", "D": "O", "X": "K", "K": "X"}


def _fit_state_code(code):
    """(code, fixes) with a real state code, changing at most one letter."""
    if code in STATE_CODES:
        return code, 0
    for position in (0, 1):
        for letter in STATE_LETTER_FIXES.get(code[position], ""):
            fixed = code[:position] + letter + code[position + 1:]
            if fixed in STATE_CODES:
                return fixed, 1
    return None, 0


def _fit_template(raw, kind, template):
    """Fit raw text to one template. Returns (text, corrections) or None."""
    if len(template) != len(raw):
        return None
    out, changes = [], 0
    for position, (char, want) in enumerate(zip(raw, template)):
        if want == "D" and not char.isdigit():
            char, changes = TO_DIGIT.get(char), changes + 1
        elif want == "L" and char.isdigit():
            # Series letters never use O, so a 0 there is most likely a D.
            # (State codes can contain O, e.g. OD, so only after position 2.)
            table = TO_SERIES_LETTER if position >= 2 else TO_LETTER
            char, changes = table.get(char), changes + 1
        if char is None:
            return None
        out.append(char)
    text = "".join(out)
    # Series letters on Indian plates never use I or O (they look like 1 and 0),
    # so a reading with them there is an OCR error, not a plate.
    series = [c for c, want in zip(text[2:], template[2:]) if want == "L"]
    if kind == "bh":
        series = list(text[-(template.count("L") - 2):])
        if text[2:4] != "BH":
            return None
    if any(c in "IO" for c in series):
        return None
    if kind == "bh":
        return text, changes
    state, fixes = _fit_state_code(text[:2])
    if state is None:
        return None
    district = template.count("D") - 4  # digits before the series letters
    if text[2:2 + district] in ("0", "00"):
        return None  # no district has the number 0
    if district == 1 and changes + fixes:
        return None  # 1-digit districts are rare: only accept clean readings
    return state + text[2:], changes + fixes


def fit_indian_format(raw):
    """Return (text, corrections) for the closest Indian format, or ("", 0).

    Tries the text as read, and with one stray character removed from either
    end (plate frames often add one). Every substitution or removal counts as
    a correction; at most PLATE_MAX_CORRECTIONS are allowed. Ties prefer the
    common formats (2-digit district, 1-2 letter series). Text that does not
    fit is never forced into a plate.
    """
    variants = [(raw, 0)]
    if len(raw) > 8:
        variants += [(raw[1:], 1), (raw[:-1], 1)]
    best = None
    for order, (kind, template) in enumerate(TEMPLATES):
        for text, trimmed in variants:
            fitted = _fit_template(text, kind, template)
            if fitted is None:
                continue
            score = (fitted[1] + trimmed, order)
            if best is None or score < best[0]:
                best = (score, fitted[0], fitted[1] + trimmed)
    if best is None or best[2] > config.PLATE_MAX_CORRECTIONS:
        return "", 0
    return best[1], best[2]


def prepare(crop_bgr):
    """Grey and enlarged so the text is about PLATE_OCR_HEIGHT pixels tall.

    (Tested on tt3.mp4 plates: grey at 100 px read best; contrast boosting,
    colour, padding and larger sizes were worse.)
    """
    grey = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    scale = config.PLATE_OCR_HEIGHT / max(grey.shape[0], 1)
    return cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


class PlateReader:
    def __init__(self):
        try:
            import easyocr
        except ImportError as error:
            raise DetectionError(
                "Plate reading needs EasyOCR. See README 'Vehicle analytics' setup."
            ) from error
        folder = config.EASYOCR_DIR
        folder.mkdir(parents=True, exist_ok=True)
        # Weights (craft_mlt_25k.pth, english_g2.pth) are downloaded once from
        # EasyOCR's GitHub releases into models/easyocr/.
        self.reader = easyocr.Reader(
            ["en"], gpu=False, model_storage_directory=str(folder),
            user_network_directory=str(folder), verbose=False,
        )

    def read(self, crop_bgr):
        """Read one plate crop. Returns a PlateReading (text may be empty)."""
        if crop_bgr is None or min(crop_bgr.shape[:2]) < config.PLATE_MIN_HEIGHT:
            return PlateReading("", "", 0.0, False, 0)
        image = prepare(crop_bgr)
        # EasyOCR first finds text lines inside the crop (two-line plates give
        # two lines), then reads each. canvas_size keeps it fast on a CPU.
        found = self.reader.readtext(
            image, allowlist=ALLOWED, detail=1, paragraph=False, canvas_size=640,
        )
        row_height = config.PLATE_OCR_HEIGHT * 0.35
        # Top row first, then left to right inside a row.
        found.sort(key=lambda item: (round(np.mean([p[1] for p in item[0]]) / row_height),
                                     np.mean([p[0] for p in item[0]])))
        raw = re.sub(r"[^0-9A-Z]", "", "".join(text for _, text, _ in found).upper())
        confidence = float(np.mean([c for _, _, c in found])) if found else 0.0
        text, corrections = fit_indian_format(raw)
        valid = bool(text) and bool(VALID_NORMAL.match(text) or VALID_BH.match(text))
        return PlateReading(raw, text, confidence, valid, corrections)
