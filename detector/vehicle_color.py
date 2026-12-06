"""Estimates a vehicle's main body colour with simple OpenCV rules.

This is NOT a trained classifier. It looks at the part of the box most likely
to be paintwork (below the windows, away from the road and the edges),
names every pixel by brightness/saturation/hue, and takes the most common
name. If the picture is too small, too dark, or the colours are too mixed,
the answer is Unknown.
"""

from dataclasses import dataclass

import cv2
import numpy as np

UNKNOWN = "Unknown"
MIN_SIDE = 40          # pixels; smaller crops are not judged
MIN_BRIGHTNESS = 45    # median brightness (0-255); darker = night/deep shadow
MIN_SHARE = 0.40       # the winning colour must cover this share of pixels

# Part of the box to sample, as fractions (x1, y1, x2, y2).
# Cars: below the windows and above the road. Buses/trucks: mid body.
REGIONS = {"Car": (0.15, 0.50, 0.85, 0.85), "Bus": (0.10, 0.35, 0.90, 0.80),
           "Truck": (0.10, 0.30, 0.90, 0.80)}
NOT_JUDGED = {"Motorcycle", "Bicycle", "Person"}  # rider/background dominate


@dataclass
class ColourResult:
    name: str
    quality: float  # share of sampled pixels with this colour (0-1); 0 for Unknown
    reason: str = ""


def _pixel_names(hsv):
    """Name every pixel. OpenCV HSV: H 0-179, S 0-255, V 0-255."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    names = np.full(h.shape, "Other", dtype=object)
    grey = s < 45
    names[grey & (v >= 185)] = "White"
    names[grey & (v >= 120) & (v < 185)] = "Silver"
    names[grey & (v < 120)] = "Grey"
    coloured = ~grey
    names[coloured & ((h < 8) | (h >= 170))] = "Red"
    names[coloured & (h >= 20) & (h < 35)] = "Yellow"
    names[coloured & (h >= 35) & (h < 85)] = "Green"
    names[coloured & (h >= 85) & (h < 130)] = "Blue"
    names[v < 50] = "Black"   # very dark pixels are black whatever their hue
    return names


def estimate_colour(crop_bgr, category):
    if category in NOT_JUDGED:
        return ColourResult(UNKNOWN, 0.0, "not estimated for this category")
    if crop_bgr is None or min(crop_bgr.shape[:2]) < MIN_SIDE:
        return ColourResult(UNKNOWN, 0.0, "too small")
    height, width = crop_bgr.shape[:2]
    x1, y1, x2, y2 = REGIONS.get(category, REGIONS["Car"])
    region = crop_bgr[int(y1 * height):int(y2 * height), int(x1 * width):int(x2 * width)]
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    if np.median(hsv[..., 2]) < MIN_BRIGHTNESS:
        return ColourResult(UNKNOWN, 0.0, "too dark (night or deep shadow)")
    names, counts = np.unique(_pixel_names(hsv), return_counts=True)
    best = int(np.argmax(counts))
    share = counts[best] / counts.sum()
    if share < MIN_SHARE:
        return ColourResult(UNKNOWN, 0.0, "colours too mixed")
    return ColourResult(str(names[best]), round(float(share), 2))
