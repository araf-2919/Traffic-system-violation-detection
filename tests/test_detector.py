import cv2
import numpy as np

from tvd.detector import MotionDetector


def scene(car_y=None):
    frame = np.full((240, 320, 3), 70, np.uint8)
    if car_y is not None:
        cv2.rectangle(frame, (140, car_y), (180, car_y + 70), (200, 120, 40), -1)
    return frame


def test_nothing_reported_during_warmup():
    detector = MotionDetector(warmup_frames=10)
    assert all(detector.detect(scene(150 - i)) == [] for i in range(10))


def test_finds_a_moving_vehicle():
    detector = MotionDetector(warmup_frames=10)
    for _ in range(10):
        detector.detect(scene())
    boxes = []
    for i in range(10):
        boxes = detector.detect(scene(160 - 5 * i))
    assert len(boxes) == 1
    x, y, w, h = boxes[0]
    assert abs((x + w / 2) - 160) < 6 and abs((y + h / 2) - (115 + 35)) < 10


def test_static_scene_has_no_detections():
    detector = MotionDetector(warmup_frames=10)
    assert all(detector.detect(scene()) == [] for _ in range(30))


def test_ignore_region_hides_motion():
    detector = MotionDetector(warmup_frames=10)
    for _ in range(10):
        detector.detect(scene())
    boxes = []
    for i in range(10):
        boxes = detector.detect(scene(160 - 5 * i), ignore=[(100, 0, 120, 240)])
    assert boxes == []


def test_small_blobs_are_filtered():
    detector = MotionDetector(warmup_frames=10, min_area=5000)
    for _ in range(10):
        detector.detect(scene())
    assert detector.detect(scene(100)) == []
