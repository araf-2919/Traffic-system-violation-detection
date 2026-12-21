"""Combine light reading, vehicle detection and tracking into violation detection."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .detector import Box, MotionDetector
from .geometry import segments_intersect
from .light import GREEN, RED, UNKNOWN, YELLOW, LightSmoother, classify_light
from .tracker import CentroidTracker, Track

Line = tuple[tuple[int, int], tuple[int, int]]

# BGR colours used in the annotated output.
LIGHT_COLOURS = {
    RED: (60, 60, 235),
    YELLOW: (40, 200, 245),
    GREEN: (90, 205, 90),
    UNKNOWN: (170, 170, 170),
}
VEHICLE_COLOUR = (235, 205, 120)
VIOLATION_COLOUR = (60, 60, 235)


@dataclass
class Setup:
    """What the user marks on the first frame."""

    stop_line: Line
    light_box: Box | None = None  # x, y, width, height around the traffic light
    always_red: bool = False      # treat every crossing as a red-light crossing
    min_area: int = 800           # smallest moving blob, in pixels, that counts as a vehicle

    def validate(self) -> None:
        (x1, y1), (x2, y2) = self.stop_line
        if (x1, y1) == (x2, y2):
            raise ValueError("The stop line needs two different points.")
        if self.light_box is None and not self.always_red:
            raise ValueError("Mark the traffic light, or choose to treat the light as always red.")
        if self.light_box is not None and (self.light_box[2] <= 0 or self.light_box[3] <= 0):
            raise ValueError("The traffic light box needs a width and a height.")
        if self.min_area < 1:
            raise ValueError("The minimum vehicle area must be at least 1 pixel.")


@dataclass
class Violation:
    number: int        # 1 for the first violation in the video, 2 for the next, ...
    vehicle_id: int
    frame: int
    time_s: float
    box: Box
    snapshot: str = ""

    @property
    def timestamp(self) -> str:
        minutes, seconds = divmod(self.time_s, 60)
        return f"{int(minutes):02d}:{seconds:05.2f}"


@dataclass
class FrameResult:
    index: int
    time_s: float
    light: str
    tracks: list[Track]
    new_violations: list[Violation]


@dataclass
class Report:
    frames: int
    fps: float
    crossings: int
    violations: list[Violation]
    out_dir: Path | None = None
    files: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"Analysed {self.frames} frames ({self.frames / self.fps:.1f} s at {self.fps:g} fps)",
            f"Vehicles that crossed the stop line: {self.crossings}",
            f"Red-light violations: {len(self.violations)}",
        ]
        for v in self.violations:
            lines.append(f"  vehicle #{v.vehicle_id} at {v.timestamp} (frame {v.frame})")
        if self.out_dir is not None:
            lines.append(f"Results in {self.out_dir}: {', '.join(self.files)}")
        return "\n".join(lines)


def _clip_box(box: Box, shape: tuple[int, ...]) -> Box:
    height, width = shape[:2]
    x, y, w, h = box
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    return (x0, y0, max(0, x1 - x0), max(0, y1 - y0))


class ViolationDetector:
    """Feed frames in order; get back the light state, tracked vehicles and new violations.

    A vehicle commits a violation when the path of its centre crosses the stop line
    while the light reads red. Each vehicle is judged once, at the moment it crosses.
    """

    def __init__(self, setup: Setup, fps: float = 30.0) -> None:
        setup.validate()
        self.setup = setup
        self.fps = fps if fps and fps > 0 else 30.0
        self.detector = MotionDetector(min_area=setup.min_area)
        self.tracker = CentroidTracker()
        self.smoother = LightSmoother()
        self.violations: list[Violation] = []
        self.crossings = 0
        self.frames = 0

    def read_light(self, frame: np.ndarray) -> str:
        if self.setup.always_red:
            return RED
        x, y, w, h = _clip_box(self.setup.light_box, frame.shape)
        return self.smoother.update(classify_light(frame[y : y + h, x : x + w]))

    def process(self, frame: np.ndarray) -> FrameResult:
        index = self.frames
        self.frames += 1
        time_s = index / self.fps

        light = self.read_light(frame)
        ignore = [_clip_box(self.setup.light_box, frame.shape)] if self.setup.light_box else []
        tracks = self.tracker.update(self.detector.detect(frame, ignore=ignore))

        start, end = self.setup.stop_line
        new: list[Violation] = []
        for track in tracks:
            if track.crossed or len(track.path) < 2:
                continue
            if segments_intersect(track.path[-2], track.path[-1], start, end):
                track.crossed = True
                self.crossings += 1
                if light == RED:
                    track.violated = True
                    violation = Violation(
                        number=len(self.violations) + 1,
                        vehicle_id=track.id,
                        frame=index,
                        time_s=round(time_s, 2),
                        box=track.box,
                    )
                    self.violations.append(violation)
                    new.append(violation)
        return FrameResult(index, time_s, light, tracks, new)

    def annotate(self, frame: np.ndarray, result: FrameResult) -> np.ndarray:
        """Draw the stop line, light, vehicles and a status bar onto a copy of the frame."""
        out = frame.copy()
        light_colour = LIGHT_COLOURS.get(result.light, LIGHT_COLOURS[UNKNOWN])

        start, end = self.setup.stop_line
        cv2.line(out, start, end, light_colour, 3, cv2.LINE_AA)
        if self.setup.light_box:
            x, y, w, h = self.setup.light_box
            cv2.rectangle(out, (x - 3, y - 3), (x + w + 3, y + h + 3), light_colour, 2)

        for track in result.tracks:
            x, y, w, h = track.box
            colour = VIOLATION_COLOUR if track.violated else VEHICLE_COLOUR
            cv2.rectangle(out, (x, y), (x + w, y + h), colour, 2)
            label = f"#{track.id} RED LIGHT" if track.violated else f"#{track.id}"
            _label(out, label, (x, max(y - 6, 14)), colour)

        light_name = "ALWAYS RED" if self.setup.always_red else result.light.upper()
        status = f"{_clock(result.time_s)}   light {light_name}   crossed {self.crossings}   violations {len(self.violations)}"
        _banner(out, status)
        return out


def _clock(seconds: float) -> str:
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes):02d}:{rest:05.2f}"


def _label(image: np.ndarray, text: str, origin: tuple[int, int], colour: tuple[int, int, int]) -> None:
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
    (w, h), base = cv2.getTextSize(text, font, scale, thickness)
    x, y = origin
    cv2.rectangle(image, (x, y - h - 4), (x + w + 6, y + base - 1), (20, 20, 20), -1)
    cv2.putText(image, text, (x + 3, y - 2), font, scale, colour, thickness, cv2.LINE_AA)


def _banner(image: np.ndarray, text: str) -> None:
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    (w, h), base = cv2.getTextSize(text, font, scale, thickness)
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (w + 20, h + base + 14), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.7, image, 0.3, 0, dst=image)
    cv2.putText(image, text, (10, h + 8), font, scale, (240, 240, 240), thickness, cv2.LINE_AA)


def _write_image(path: Path, image: np.ndarray) -> None:
    # imencode + write_bytes works on paths with non-ASCII characters, unlike cv2.imwrite on Windows.
    ok, data = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Could not encode {path.name}")
    path.write_bytes(data.tobytes())


def write_csv(path: Path, violations: list[Violation]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["number", "vehicle_id", "frame", "time_s", "timestamp", "x", "y", "width", "height", "snapshot"])
        for v in violations:
            writer.writerow([v.number, v.vehicle_id, v.frame, v.time_s, v.timestamp, *v.box, v.snapshot])


def analyse_video(
    video_path: str | Path,
    setup: Setup,
    out_dir: str | Path,
    write_video: bool = True,
    on_frame: Callable[[FrameResult, np.ndarray], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Report:
    """Run detection over a whole video and save the evidence.

    Writes to ``out_dir``: ``violations.csv``, a ``snapshots/`` folder with one
    annotated frame per violation, and (unless ``write_video`` is False)
    ``annotated.mp4``. ``on_frame`` is called with each result and annotated frame;
    ``should_stop`` is checked before each frame so a caller can cancel.
    """
    setup.validate()
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    out_dir = Path(out_dir)
    snapshots = out_dir / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    for old in snapshots.glob("violation_*.jpg"):
        old.unlink()  # results from an earlier run would be mixed in otherwise

    detector = ViolationDetector(setup, fps)
    writer = None
    try:
        while not (should_stop and should_stop()):
            ok, frame = capture.read()
            if not ok:
                break
            result = detector.process(frame)
            annotated = detector.annotate(frame, result)

            for violation in result.new_violations:
                name = f"violation_{violation.number:02d}_vehicle_{violation.vehicle_id}.jpg"
                _write_image(snapshots / name, annotated)
                violation.snapshot = f"snapshots/{name}"

            if write_video:
                if writer is None:
                    height, width = frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), fourcc, fps, (width, height))
                writer.write(annotated)

            if on_frame is not None:
                on_frame(result, annotated)
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    write_csv(out_dir / "violations.csv", detector.violations)
    files = (["annotated.mp4"] if write_video else []) + ["violations.csv", "snapshots/"]
    return Report(detector.frames, fps, detector.crossings, detector.violations, out_dir, files)
