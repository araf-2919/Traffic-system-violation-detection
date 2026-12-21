"""Generate a synthetic intersection video with a known answer.

The scene is a top-down view of a two-lane road with a stop line and a traffic light.
Six cars drive through it. Two of them run the red light, one crosses on yellow, and
one stops and waits for green, so a correct detector reports exactly two violations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .light import GREEN, RED, YELLOW
from .pipeline import Setup

WIDTH, HEIGHT, FPS = 640, 360, 30
DURATION_S = 13.0

ROAD_LEFT, ROAD_RIGHT = 200, 440
LANES = (260, 380)  # x centre of each lane
STOP_Y = 200
CAR_W, CAR_H = 40, 70

LIGHT_BOX = (490, 30, 36, 96)  # x, y, width, height of the light housing
STOP_LINE = ((ROAD_LEFT, STOP_Y), (ROAD_RIGHT, STOP_Y))

# (start time in seconds, light state)
PHASES = [(0.0, GREEN), (3.0, YELLOW), (4.0, RED), (10.0, GREEN)]
REACTION_S = 0.5  # how long a careful driver waits after the light turns green

DEMO_SETUP = Setup(stop_line=STOP_LINE, light_box=LIGHT_BOX)


def light_at(t: float) -> str:
    return [state for start, state in PHASES if start <= t][-1]


def _may_cross(t: float) -> bool:
    """For a careful driver: green, and either green from the start or seen for a moment."""
    start, state = [(s, st) for s, st in PHASES if s <= t][-1]
    return state == GREEN and (start == 0.0 or t - start >= REACTION_S)


@dataclass
class Car:
    lane: int
    start_s: float
    speed: float                       # pixels per frame, driving up the screen
    colour: tuple[int, int, int]       # BGR
    careful: bool = False              # stops for yellow and red
    top: float = HEIGHT + 10.0         # y of the car's front bumper

    def step(self, t: float) -> None:
        if t < self.start_s:
            return
        hold_at = STOP_Y + 5  # front bumper just behind the line
        next_top = self.top - self.speed
        if self.careful and self.top >= hold_at > next_top and not _may_cross(t):
            self.top = hold_at
        else:
            self.top = next_top


def cars() -> list[Car]:
    return [
        Car(0, 0.5, 4.0, (190, 110, 40)),                 # crosses on green
        Car(1, 2.0, 5.0, (40, 140, 235)),                 # crosses on yellow
        Car(0, 4.5, 5.0, (150, 70, 140)),                 # runs the red light
        Car(0, 7.0, 4.0, (150, 150, 40)),                 # runs the red light
        Car(1, 8.0, 4.0, (200, 200, 200), careful=True),  # waits for green
        Car(0, 10.5, 5.0, (60, 170, 120)),                # crosses on green
    ]


def _background() -> np.ndarray:
    frame = np.full((HEIGHT, WIDTH, 3), (68, 92, 72), np.uint8)              # verge
    cv2.rectangle(frame, (ROAD_LEFT - 18, 0), (ROAD_LEFT - 1, HEIGHT), (150, 150, 146), -1)  # pavements
    cv2.rectangle(frame, (ROAD_RIGHT + 1, 0), (ROAD_RIGHT + 18, HEIGHT), (150, 150, 146), -1)
    cv2.rectangle(frame, (ROAD_LEFT, 0), (ROAD_RIGHT, HEIGHT), (64, 64, 62), -1)  # asphalt

    centre = (ROAD_LEFT + ROAD_RIGHT) // 2
    for y in range(STOP_Y + 12, HEIGHT, 40):                                # lane divider
        cv2.rectangle(frame, (centre - 2, y), (centre + 2, y + 20), (225, 225, 225), -1)
    for x in range(ROAD_LEFT + 10, ROAD_RIGHT - 10, 24):                    # crossing
        cv2.rectangle(frame, (x, STOP_Y - 48), (x + 12, STOP_Y - 14), (215, 215, 215), -1)
    cv2.rectangle(frame, (ROAD_LEFT, STOP_Y - 2), (ROAD_RIGHT, STOP_Y + 2), (240, 240, 240), -1)

    x, y, w, h = LIGHT_BOX                                                  # pole and housing
    cv2.rectangle(frame, (x + w // 2 - 3, y + h), (x + w // 2 + 3, y + h + 150), (90, 90, 90), -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (25, 25, 25), -1)
    return frame


_LAMPS = {  # state: (centre offset from the top of the housing, lit colour, unlit colour)
    RED: (18, (45, 45, 250), (35, 35, 80)),
    YELLOW: (48, (30, 205, 250), (30, 70, 85)),
    GREEN: (78, (90, 225, 60), (35, 75, 35)),
}


def _draw_light(frame: np.ndarray, state: str) -> None:
    x, y, w, _ = LIGHT_BOX
    for lamp, (offset, lit, unlit) in _LAMPS.items():
        cv2.circle(frame, (x + w // 2, y + offset), 11, lit if lamp == state else unlit, -1, cv2.LINE_AA)


def _draw_car(frame: np.ndarray, car: Car) -> None:
    cx, top = LANES[car.lane], int(round(car.top))
    left, right, bottom = cx - CAR_W // 2, cx + CAR_W // 2, top + CAR_H
    cv2.rectangle(frame, (left, top), (right, bottom), car.colour, -1)
    cv2.rectangle(frame, (left + 5, top + 12), (right - 5, top + 26), (45, 40, 35), -1)        # windscreen
    cv2.rectangle(frame, (left + 6, bottom - 16), (right - 6, bottom - 8), (45, 40, 35), -1)   # rear window
    cv2.rectangle(frame, (left + 3, top), (left + 10, top + 4), (200, 240, 250), -1)           # headlights
    cv2.rectangle(frame, (right - 10, top), (right - 3, top + 4), (200, 240, 250), -1)


def frames(noise: float = 2.0, seed: int = 0):
    """Yield (time in seconds, BGR frame) for the whole demo."""
    # A little sensor noise, so the detector isn't working on perfect pixels. Drawing
    # fresh noise for every frame is slow, so cycle through a small precomputed bank.
    rng = np.random.default_rng(seed)
    grain = [
        np.rint(rng.normal(0, noise, (HEIGHT, WIDTH, 3))).astype(np.int16) for _ in range(12 if noise > 0 else 0)
    ]
    background = _background()
    fleet = cars()
    for index in range(int(DURATION_S * FPS)):
        t = index / FPS
        frame = background.copy()
        _draw_light(frame, light_at(t))
        for car in fleet:
            car.step(t)
            if car.top < HEIGHT and car.top + CAR_H > 0:
                _draw_car(frame, car)
        if grain:
            frame = cv2.add(frame, grain[index % len(grain)], dtype=cv2.CV_8U)
        yield t, frame


def generate(path: str | Path, noise: float = 2.0, seed: int = 0) -> Path:
    """Write the demo video to ``path`` (an .mp4) and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise OSError(f"Could not create video: {path}")
    try:
        for _, frame in frames(noise, seed):
            writer.write(frame)
    finally:
        writer.release()
    return path
