"""End to end: the synthetic demo has a known answer, so the detector must match it."""

import csv

import cv2
import pytest

from tvd import demo
from tvd.pipeline import Setup, ViolationDetector, analyse_video


@pytest.fixture(scope="module")
def demo_video(tmp_path_factory):
    return demo.generate(tmp_path_factory.mktemp("demo") / "demo.mp4")


@pytest.fixture(scope="module")
def report(demo_video, tmp_path_factory):
    return analyse_video(demo_video, demo.DEMO_SETUP, tmp_path_factory.mktemp("out"))


def test_demo_video_is_readable(demo_video):
    capture = cv2.VideoCapture(str(demo_video))
    assert capture.isOpened()
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == int(demo.DURATION_S * demo.FPS)
    capture.release()


def test_finds_exactly_the_two_red_light_runners(report):
    assert len(report.violations) == 2
    assert [v.vehicle_id for v in report.violations] == [3, 4]
    # Cars 3 and 4 reach the line at about 5.9 s and 8.7 s, both inside the red phase (4 s to 10 s).
    assert report.violations[0].time_s == pytest.approx(5.85, abs=0.3)
    assert report.violations[1].time_s == pytest.approx(8.7, abs=0.3)


def test_counts_every_crossing(report):
    # Six cars cross: on green, on yellow, two on red, one after waiting, one on green.
    assert report.crossings == 6


def test_writes_evidence(report):
    out = report.out_dir
    assert (out / "annotated.mp4").stat().st_size > 0
    with open(out / "violations.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [row["vehicle_id"] for row in rows] == ["3", "4"]
    for row in rows:
        assert (out / row["snapshot"]).is_file()


def test_always_red_flags_every_crossing(demo_video, tmp_path):
    setup = Setup(stop_line=demo.STOP_LINE, always_red=True)
    report = analyse_video(demo_video, setup, tmp_path, write_video=False)
    assert len(report.violations) == report.crossings == 6
    assert not (tmp_path / "annotated.mp4").exists()


def test_frames_can_be_streamed_without_a_file():
    detector = ViolationDetector(demo.DEMO_SETUP, fps=demo.FPS)
    violations = []
    for _, frame in demo.frames():
        result = detector.process(frame)
        violations.extend(result.new_violations)
        assert detector.annotate(frame, result).shape == frame.shape
    assert [v.vehicle_id for v in violations] == [3, 4]


def test_stop_request_ends_early(demo_video, tmp_path):
    seen = []
    report = analyse_video(
        demo_video, demo.DEMO_SETUP, tmp_path, write_video=False,
        on_frame=lambda result, _frame: seen.append(result.index),
        should_stop=lambda: len(seen) >= 50,
    )
    assert report.frames == 50


@pytest.mark.parametrize(
    "setup",
    [
        Setup(stop_line=((0, 0), (0, 0)), always_red=True),
        Setup(stop_line=((0, 0), (10, 0))),
        Setup(stop_line=((0, 0), (10, 0)), light_box=(0, 0, 0, 10)),
    ],
)
def test_bad_setup_is_rejected(setup):
    with pytest.raises(ValueError):
        setup.validate()


def test_missing_video_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        analyse_video(tmp_path / "nope.mp4", demo.DEMO_SETUP, tmp_path)
