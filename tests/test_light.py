import cv2
import numpy as np
import pytest

from tvd.light import GREEN, RED, UNKNOWN, YELLOW, LightSmoother, classify_light

LIT = {RED: (45, 45, 250), YELLOW: (30, 205, 250), GREEN: (90, 225, 60)}
UNLIT = {RED: (35, 35, 80), YELLOW: (30, 70, 85), GREEN: (35, 75, 35)}
OFFSETS = {RED: 18, YELLOW: 48, GREEN: 78}


def light_image(state):
    image = np.full((96, 36, 3), 25, np.uint8)
    for lamp, offset in OFFSETS.items():
        colour = LIT[lamp] if lamp == state else UNLIT[lamp]
        cv2.circle(image, (18, offset), 11, colour, -1)
    return image


@pytest.mark.parametrize("state", [RED, YELLOW, GREEN])
def test_reads_each_lit_lamp(state):
    assert classify_light(light_image(state)) == state


def test_deep_red_hue_wraps_around():
    image = np.full((40, 40, 3), 20, np.uint8)
    cv2.circle(image, (20, 20), 12, (90, 30, 250), -1)  # hue near 175, past the wrap
    assert classify_light(image) == RED


def test_all_lamps_off_is_unknown():
    assert classify_light(light_image(None)) == UNKNOWN


def test_empty_region_is_unknown():
    assert classify_light(np.zeros((0, 0, 3), np.uint8)) == UNKNOWN
    assert classify_light(None) == UNKNOWN


def test_smoother_ignores_a_single_odd_frame():
    smoother = LightSmoother(window=5)
    for _ in range(4):
        smoother.update(RED)
    assert smoother.update(GREEN) == RED


def test_smoother_follows_a_real_change():
    smoother = LightSmoother(window=5)
    for _ in range(5):
        smoother.update(RED)
    states = [smoother.update(GREEN) for _ in range(3)]
    assert states[-1] == GREEN


def test_smoother_skips_unknown_readings():
    smoother = LightSmoother(window=5)
    smoother.update(GREEN)
    assert smoother.update(UNKNOWN) == GREEN
    assert LightSmoother().update(UNKNOWN) == UNKNOWN
