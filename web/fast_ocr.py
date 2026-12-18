from __future__ import annotations

import re
import threading
from collections import Counter, deque
from dataclasses import dataclass

import cv2
import numpy as np

from detector.plate_ocr import (
    STATE_CODES,
    VALID_BH,
    VALID_NORMAL,
    PlateReading,
    fit_indian_format,
)


def is_readable_plate_crop(
    crop_bgr: np.ndarray,
    box_full: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
) -> tuple[bool, float]:
    """Check if a plate crop is large, unclipped, in-bounds, and sharp enough for OCR.

    Returns (is_readable, sharpness_quality_score).
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return False, 0.0
    x1, y1, x2, y2 = box_full
    # Reject plates clipped at frame boundaries
    if x1 < 4 or y1 < 4 or x2 > frame_w - 4 or y2 > frame_h - 4:
        return False, 0.0

    h, w = crop_bgr.shape[:2]
    if h < 22 or w < 48:
        return False, 0.0

    aspect = w / float(h)
    if aspect < 1.05 or aspect > 6.5:
        return False, 0.0

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < 14.0:
        return False, 0.0

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap_var < 24.0:
        return False, 0.0

    quality = h * float(np.sqrt(lap_var))
    return True, quality


def fit_indian_plate_enhanced(raw: str) -> tuple[str, int, bool]:
    """Parse raw OCR text into an Indian plate using strict prefix & confusion rules.

    Penalizes state-code substitutions so a noisy 1-frame M->N error does not
    masquerade as another state (e.g. MH -> NL).
    Returns (formatted_compact_text, corrections, valid_format).
    """
    clean = re.sub(r"[^0-9A-Z]", "", (raw or "").upper())
    if len(clean) < 7:
        return "", 0, False

    candidates: list[tuple[str, int]] = [(clean, 0)]
    if clean.startswith("IND") and len(clean) >= 11:
        candidates.append((clean[3:], 1))
    if len(clean) >= 11 and clean[0] in ("I", "1", "F", "L"):
        candidates.append((clean[1:], 1))
    if len(clean) >= 12:
        candidates.append((clean[2:], 1))

    best: tuple[int, str] | None = None
    for text, extra_cost in candidates:
        fitted, corr = fit_indian_format(text)
        if fitted and (VALID_NORMAL.match(fitted) or VALID_BH.match(fitted)):
            # Extra penalty if state prefix had to be guessed via letter swaps
            state_exact = fitted[:2] in STATE_CODES and text[:2] == fitted[:2]
            state_penalty = 0 if (state_exact or VALID_BH.match(fitted)) else 2
            total_corr = corr + extra_cost + state_penalty
            if best is None or total_corr < best[0]:
                best = (total_corr, fitted)

    if best is not None:
        return best[1], best[0], True
    return "", 0, False


class FastPlateReader:
    """High-accuracy ONNX plate OCR with CLAHE contrast enhancement."""

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self._lock = threading.Lock()
        self._clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))
        self.ocr = RapidOCR(use_angle_cls=False)

    def _enhance_crop(self, crop_bgr: np.ndarray) -> np.ndarray:
        h, w = crop_bgr.shape[:2]
        if h < 44:
            scale = 56.0 / h
            interp = cv2.INTER_CUBIC
        elif h > 110:
            scale = 96.0 / h
            interp = cv2.INTER_AREA
        else:
            scale = 1.0
            interp = cv2.INTER_LINEAR

        resized = (
            cv2.resize(
                crop_bgr,
                (max(32, int(w * scale)), max(28, int(h * scale))),
                interpolation=interp,
            )
            if scale != 1.0
            else crop_bgr
        )

        # Mild CLAHE on L-channel for shadowed/low-light plates
        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_chan = self._clahe.apply(l_chan)
        enhanced = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

        pad = 6
        return cv2.copyMakeBorder(enhanced, pad, pad, pad, pad, cv2.BORDER_REPLICATE)

    def read(self, crop_bgr: np.ndarray) -> PlateReading:
        if crop_bgr is None or crop_bgr.size == 0:
            return PlateReading("", "", 0.0, False, 0)
        h, w = crop_bgr.shape[:2]
        if h < 14 or w < 24:
            return PlateReading("", "", 0.0, False, 0)

        prepared = self._enhance_crop(crop_bgr)

        with self._lock:
            out, _ = self.ocr(prepared, use_det=True, use_cls=False, use_rec=True)

        if not out:
            return PlateReading("", "", 0.0, False, 0)

        if len(out) > 1:
            row_h = prepared.shape[0] * 0.35
            out.sort(
                key=lambda item: (
                    round((sum(p[1] for p in item[0]) / 4.0) / max(1.0, row_h)),
                    sum(p[0] for p in item[0]) / 4.0,
                )
            )

        raw = re.sub(
            r"[^0-9A-Z]", "", "".join(str(item[1]) for item in out).upper()
        )
        conf = float(sum(float(item[2]) for item in out) / len(out))
        fitted, corr, valid = fit_indian_plate_enhanced(raw)
        return PlateReading(raw, fitted, conf, valid, corr)


@dataclass
class RollingVoteSummary:
    text: str | None
    candidate: str | None
    status: str  # "Read" | "Unreadable" | "Not seen"
    score: float
    readings: int
    agreeing: int
    confidence: float


class RollingPlateVoter:
    """Sharpness- and confidence-weighted 5-frame Bayesian voter."""

    # A confirmed plate is only replaced by a different text that has this many
    # times more evidence (summed over ALL readings, not just the last window).
    TAKEOVER_FACTOR = 1.5

    def __init__(self, window: int = 5) -> None:
        self.history: deque[tuple[PlateReading, int, float]] = deque(maxlen=window)
        self.total_readings = 0
        self.last_frame = -(10**9)
        # All-time memory, so a confirmed plate is not forgotten when the 5-reading
        # window fills with later, blurrier readings.
        self._confirmed_text: str | None = None
        self._evidence: Counter[str] = Counter()  # text -> summed weight, every reading
        self._agree: Counter[str] = Counter()  # text -> number of readings
        self._best_conf: dict[str, float] = {}  # text -> best OCR confidence

    def add(self, reading: PlateReading, frame_number: int, quality: float = 200.0) -> None:
        self.total_readings += 1
        self.last_frame = frame_number
        if reading.valid_format and reading.text:
            self.history.append((reading, frame_number, quality))
            self._evidence[reading.text] += self._weight(reading, quality)
            self._agree[reading.text] += 1
            self._best_conf[reading.text] = max(
                self._best_conf.get(reading.text, 0.0), reading.ocr_confidence
            )

    @staticmethod
    def _weight(reading: PlateReading, quality: float) -> float:
        q_factor = max(0.3, min(3.0, quality / 250.0))
        corr_penalty = 0.50 ** min(4, reading.corrections)
        return (reading.ocr_confidence ** 2) * corr_penalty * q_factor

    def summary(self) -> RollingVoteSummary:
        if not self.history:
            return RollingVoteSummary(None, None, "Not seen", 0.0, self.total_readings, 0, 0.0)

        valid_entries = [(r, q) for r, _, q in self.history if r.valid_format and r.text]
        if not valid_entries:
            return RollingVoteSummary(None, None, "Unreadable", 0.0, self.total_readings, 0, 0.0)

        # Character-by-character weighted vote within the winning length
        len_weights: Counter[int] = Counter()
        for r, q in valid_entries:
            len_weights[len(r.text)] += self._weight(r, q)
        best_len = len_weights.most_common(1)[0][0]
        group = [(r, q) for r, q in valid_entries if len(r.text) == best_len]

        voted_chars: list[str] = []
        for idx in range(best_len):
            char_scores: Counter[str] = Counter()
            for r, q in group:
                char_scores[r.text[idx]] += self._weight(r, q)
            voted_chars.append(char_scores.most_common(1)[0][0])
        voted_str = "".join(voted_chars)

        fitted, _, is_valid = fit_indian_plate_enhanced(voted_str)
        if is_valid:
            best_text = fitted
        else:
            text_scores: Counter[str] = Counter()
            for r, q in valid_entries:
                text_scores[r.text] += self._weight(r, q)
            best_text = text_scores.most_common(1)[0][0]

        matching = [r for r, _ in valid_entries if r.text == best_text]
        agreeing = len(matching)
        total_score = sum(self._weight(r, q) for r, q in valid_entries if r.text == best_text)
        best_conf = max((r.ocr_confidence for r in matching), default=valid_entries[0][0].ocr_confidence)
        best_corr = min((r.corrections for r in matching), default=1)

        # Confirm only on 2+ agreeing Indian-pattern reads, or 1 exact 0-correction high-conf read
        confirmed = (agreeing >= 2 and best_conf >= 0.65) or (
            best_corr == 0 and best_conf >= 0.80
        )
        kept = self._confirmed_text
        if kept is not None and not (
            confirmed
            and best_text != kept
            and self._evidence[best_text] > self.TAKEOVER_FACTOR * self._evidence[kept]
        ):
            # Already confirmed, and nothing clearly stronger has appeared: keep it.
            return RollingVoteSummary(
                kept, None, "Read", round(self._evidence[kept], 2), self.total_readings,
                self._agree[kept], self._best_conf.get(kept, 0.0),
            )
        if confirmed:
            self._confirmed_text = best_text
            return RollingVoteSummary(
                best_text, None, "Read", round(total_score, 2), self.total_readings, agreeing, best_conf
            )
        return RollingVoteSummary(
            None, best_text, "Unreadable", round(total_score, 2), self.total_readings, agreeing, best_conf
        )

    def locked(self) -> bool:
        s = self.summary()
        return s.status == "Read" and (s.agreeing >= 2 or (s.confidence >= 0.85 and s.readings >= 2))
