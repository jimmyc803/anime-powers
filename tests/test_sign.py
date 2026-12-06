import numpy as np
import pytest

from utils.gestures import ThrustDetector, read_shadow_clone_sign, segment_distance, sword_pose
from utils.synthetic import FIST, OPEN_PALM, SWORD, make_hand, sign_hands


def test_sword_pose():
    assert sword_pose(make_hand(SWORD))
    assert sword_pose(make_hand(SWORD, angle_deg=90, size=60))
    assert not sword_pose(make_hand(OPEN_PALM))
    assert not sword_pose(make_hand(FIST))


@pytest.mark.parametrize("angle", [75, 90, 105, -90])
@pytest.mark.parametrize("size", [70, 110, 180])
def test_sign_detected(angle, size):
    r = read_shadow_clone_sign(sign_hands(size=size, angle_deg=angle))
    assert r.is_sign, r.describe()
    assert r.gap < 0.2


def test_sign_needs_two_hands():
    r = read_shadow_clone_sign(sign_hands()[:1])
    assert not r.is_sign and r.hands == 1


def test_parallel_fingers_are_not_the_sign():
    r = read_shadow_clone_sign(sign_hands(angle_deg=10))
    assert not r.is_sign and r.angle < 30


def test_hands_apart_are_not_the_sign():
    r = read_shadow_clone_sign(sign_hands(offset=(2.0, 1.5)))
    assert not r.is_sign and r.gap > 1.0


def test_open_palms_crossed_are_not_the_sign():
    a, b = sign_hands()
    palm = make_hand(OPEN_PALM)
    palm.points = palm.points - palm.points.mean(axis=0) + a.points.mean(axis=0)
    assert not read_shadow_clone_sign([palm, b]).is_sign


def test_segment_distance():
    d, c = segment_distance((0, -1), (0, 1), (-1, 0), (1, 0))
    assert d == pytest.approx(0) and np.allclose(c, (0, 0))
    d, _ = segment_distance((0, 0), (1, 0), (0, 2), (1, 2))
    assert d == pytest.approx(2)


def test_thrust_fires_once_on_fast_growth():
    th = ThrustDetector(window_s=0.3, growth=1.3, cooldown_s=0.6)
    fired = [th.update(100 + (40 * max(0, i - 5)), i / 30) for i in range(12)]
    assert sum(fired) == 1


def test_thrust_ignores_slow_approach():
    th = ThrustDetector(window_s=0.3, growth=1.3)
    assert not any(th.update(100 + i * 1.0, i / 30) for i in range(90))  # +30 % over 3 s


def test_thrust_counts_when_hand_vanishes_mid_push():
    th = ThrustDetector()
    for i in range(10):
        assert not th.update(100.0, i / 30)
    assert not th.update(108.0, 10 / 30)
    assert not th.update(118.0, 11 / 30)   # growing, not yet x1.3
    assert th.update(None, 12 / 30)        # then the tracker loses it: that's the thrust


def test_hand_simply_leaving_is_not_a_thrust():
    th = ThrustDetector()
    for i in range(10):
        th.update(100.0, i / 30)
    assert not th.update(None, 10 / 30)


def test_sword_pose_ignores_a_half_straight_pinky():
    """In the seal the pinky is hidden and MediaPipe often reads it as half out."""
    pose = [list(pt) for pt in SWORD]
    pose[19], pose[20] = [0.42, -1.00], [0.46, -1.10]  # pinky DIP/TIP pushed out past the PIP
    assert sword_pose(make_hand(pose))
