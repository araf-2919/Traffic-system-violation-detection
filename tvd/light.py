"""Read a traffic light's state from a small region of the frame."""

from __future__ import annotations

from collections import Counter, deque

import cv2
import numpy as np

RED = "red"
YELLOW = "yellow"
GREEN = "green"
UNKNOWN = "unknown"

# HSV ranges for a lit lamp. OpenCV hue runs from 0 to 179, and red wraps around 0.
# Lit lamps are bright and saturated, so dim (unlit) lamps fall below the value floor.
_HSV_RANGES = {
    RED: [((0, 100, 120), (10, 255, 255)), ((170, 100, 120), (179, 255, 255))],
    YELLOW: [((15, 100, 120), (35, 255, 255))],
    GREEN: [((40, 80, 120), (95, 255, 255))],
}


def classify_light(roi_bgr: np.ndarray | None, min_fraction: float = 0.02) -> str:
    """Return RED, YELLOW, GREEN or UNKNOWN for an image of a traffic light.

    The lamp colour with the most lit pixels wins, as long as those pixels cover at
    least ``min_fraction`` of the region; otherwise the state is UNKNOWN.
    """
    if roi_bgr is None or roi_bgr.size == 0:
        return UNKNOWN

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    area = hsv.shape[0] * hsv.shape[1]
    counts: dict[str, int] = {}
    for colour, ranges in _HSV_RANGES.items():
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for low, high in ranges:
            mask |= cv2.inRange(hsv, np.array(low, np.uint8), np.array(high, np.uint8))
        counts[colour] = int(cv2.countNonZero(mask))

    colour, lit = max(counts.items(), key=lambda item: item[1])
    return colour if lit >= min_fraction * area else UNKNOWN


class LightSmoother:
    """Majority vote over the last few readings, so one odd frame can't flip the light."""

    def __init__(self, window: int = 5) -> None:
        self._recent: deque[str] = deque(maxlen=window)

    def update(self, state: str) -> str:
        self._recent.append(state)
        known = [s for s in self._recent if s != UNKNOWN]
        if not known:
            return UNKNOWN
        return Counter(known).most_common(1)[0][0]
