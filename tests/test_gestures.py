import numpy as np
import pytest

from utils.gestures import HoldTrigger, hand_size, palm_center, read_palm
from utils.synthetic import FIST, OPEN_PALM, make_hand


@pytest.mark.parametrize("handedness", ["Right", "Left"])
@pytest.mark.parametrize("angle", [-40, 0, 35])
@pytest.mark.parametrize("size", [50, 120, 260])
def test_open_palm_detected_any_hand_angle_and_distance(handedness, angle, size):
    reading = read_palm(make_hand(OPEN_PALM, size=size, angle_deg=angle, handedness=handedness))
    assert reading.is_open
    assert reading.extended_count >= 4
    assert reading.facing > 0.3


@pytest.mark.parametrize("handedness", ["Right", "Left"])
def test_back_of_hand_is_not_open_palm(handedness):
    reading = read_palm(make_hand(OPEN_PALM, handedness=handedness, back_of_hand=True))
    assert all(reading.fingers[f] for f in ("index", "middle", "ring", "pinky"))
    assert reading.facing < 0
    assert not reading.is_open


@pytest.mark.parametrize("handedness", ["Right", "Left"])
def test_fist_is_not_open(handedness):
    reading = read_palm(make_hand(FIST, handedness=handedness))
    assert not any(reading.fingers[f] for f in ("index", "middle", "ring", "pinky"))
    assert not reading.is_open


def test_palm_center_and_size():
    hand = make_hand(OPEN_PALM, center=(300, 200), size=100)
    assert np.allclose(palm_center(hand), (300, 200), atol=1e-3)
    assert hand_size(hand) == pytest.approx(100, rel=1e-3)


def test_hold_trigger_needs_full_hold():
    trig = HoldTrigger(hold_s=0.5, release_s=0.15, grace_s=0.1)
    t = 0.0
    while t < 0.45:
        assert not trig.update(True, t)
        t += 1 / 30
    assert 0.8 < trig.progress < 1.0
    t = 0.5
    assert trig.update(True, t)


def test_hold_trigger_ignores_single_dropped_frame():
    trig = HoldTrigger(hold_s=0.5, release_s=0.15, grace_s=0.1)
    for i in range(20):
        trig.update(True, i / 30)
    assert trig.active
    trig.update(False, 20 / 30)  # one missed frame
    assert trig.active
    trig.update(True, 21 / 30)
    assert trig.active


def test_hold_trigger_releases_after_release_time():
    trig = HoldTrigger(hold_s=0.5, release_s=0.15, grace_s=0.1)
    for i in range(20):
        trig.update(True, i / 30)
    t = 20 / 30
    trig.update(False, t)
    assert trig.active
    trig.update(False, t + 0.16)
    assert not trig.active
    assert trig.progress == 0.0


def test_hold_trigger_gap_during_buildup_restarts_after_grace():
    trig = HoldTrigger(hold_s=0.5, release_s=0.15, grace_s=0.1)
    trig.update(True, 0.0)
    trig.update(True, 0.3)
    trig.update(False, 0.31)
    trig.update(False, 0.45)  # off for 0.14 s > grace: timer resets
    trig.update(True, 0.5)
    assert not trig.update(True, 0.9)
    assert trig.update(True, 1.0)
