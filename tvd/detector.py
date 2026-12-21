"""Find moving vehicles with background subtraction.

This works for a fixed camera, such as a traffic camera: anything that moves against
the learned background is a candidate vehicle.
"""

from __future__ import annotations

import cv2
import numpy as np

Box = tuple[int, int, int, int]  # x, y, width, height in frame pixels


class MotionDetector:
    def __init__(
        self,
        min_area: int = 800,
        history: int = 300,
        var_threshold: float = 25,
        warmup_frames: int = 15,
        learning_rate: float = 0.001,
    ) -> None:
        """
        ``learning_rate`` controls how fast the background model adapts once warm-up
        is over. Slow learning keeps a vehicle waiting at the line visible for a few
        seconds before it fades into the background.
        """
        self.min_area = min_area
        self.warmup_frames = warmup_frames
        self.learning_rate = learning_rate
        self._frames_seen = 0
        self._subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=True
        )
        self._small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    def detect(self, frame: np.ndarray, ignore: list[Box] | None = None) -> list[Box]:
        """Return bounding boxes of moving objects at least ``min_area`` pixels in size.

        ``ignore`` lists regions to leave out, such as the traffic light, whose
        changing colour would otherwise count as motion.
        """
        # During warm-up, let OpenCV pick the rate (1/n), which averages the first frames.
        rate = -1 if self._frames_seen < self.warmup_frames else self.learning_rate
        mask = self._subtractor.apply(frame, learningRate=rate)
        self._frames_seen += 1
        if self._frames_seen <= self.warmup_frames:
            return []  # the background model is still settling

        # MOG2 marks shadows as 127: keep only confident foreground (255).
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._small)   # remove speckle
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._large)  # fill holes in vehicles
        mask = cv2.dilate(mask, self._small, iterations=2)

        for x, y, w, h in ignore or []:
            mask[y : y + h, x : x + w] = 0

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[Box] = []
        for contour in contours:
            if cv2.contourArea(contour) >= self.min_area:
                x, y, w, h = cv2.boundingRect(contour)
                boxes.append((int(x), int(y), int(w), int(h)))
        return boxes
