"""Give each vehicle a stable ID from frame to frame by nearest-centroid matching."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from .detector import Box

Point = tuple[float, float]


def centroid(box: Box) -> Point:
    x, y, w, h = box
    return (x + w / 2, y + h / 2)


@dataclass
class Track:
    id: int
    box: Box
    path: deque = field(default_factory=lambda: deque(maxlen=32))  # recent centroids
    missed: int = 0          # consecutive frames without a matching detection
    crossed: bool = False    # has crossed the stop line
    violated: bool = False   # crossed it while the light was red

    @property
    def centroid(self) -> Point:
        return centroid(self.box)


class CentroidTracker:
    def __init__(self, max_distance: float = 80.0, max_missed: int = 8) -> None:
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.tracks: dict[int, Track] = {}
        self._next_id = 1

    def update(self, boxes: list[Box]) -> list[Track]:
        """Match this frame's detections to existing tracks and return the tracks seen now."""
        centres = [centroid(b) for b in boxes]

        # Greedy matching: closest track-detection pairs first.
        pairs = sorted(
            (math.dist(track.centroid, centre), track_id, i)
            for track_id, track in self.tracks.items()
            for i, centre in enumerate(centres)
        )
        matched_tracks: set[int] = set()
        matched_boxes: set[int] = set()
        for distance, track_id, i in pairs:
            if distance > self.max_distance:
                break
            if track_id in matched_tracks or i in matched_boxes:
                continue
            track = self.tracks[track_id]
            track.box = boxes[i]
            track.path.append(centres[i])
            track.missed = 0
            matched_tracks.add(track_id)
            matched_boxes.add(i)

        for track_id in list(self.tracks):
            if track_id not in matched_tracks:
                track = self.tracks[track_id]
                track.missed += 1
                if track.missed > self.max_missed:
                    del self.tracks[track_id]

        for i, box in enumerate(boxes):
            if i not in matched_boxes:
                track = Track(self._next_id, box)
                track.path.append(centres[i])
                self.tracks[track.id] = track
                self._next_id += 1

        return [t for t in self.tracks.values() if t.missed == 0]
