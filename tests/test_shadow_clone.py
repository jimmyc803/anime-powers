"""Scene logic tests with a fake person mask (no camera, no segmentation model)."""

import numpy as np
import pytest

from powers import shadow_clone as sc
from utils.clone import CloneCompositor
from utils.synthetic import OPEN_PALM, make_hand, sign_hands
from utils.tracker import Hand

W, H = 1280, 720


class FakeSegmenter:
    """A person-shaped blob centered at x=500 (or nobody)."""

    def __init__(self, present: bool = True) -> None:
        self.present = present

    def segment(self, frame, ts):
        m = np.zeros((H, W), np.float32)
        if self.present:
            yy, xx = np.mgrid[0:H, 0:W]
            m[((xx - 500) / 170) ** 2 + ((yy - 470) / 330) ** 2 < 1] = 1.0
        return m

    def close(self):
        pass


def make_scene(present=True):
    return sc.ShadowCloneRasengan(seed=1, segmenter=FakeSegmenter(present))


def run(scene, seconds, hands_fn=lambda t: [], t0=0.0, keys=None, draw=True):
    """Advance the scene at 30 fps. keys: {frame_index: key}."""
    keys = keys or {}
    n = int(seconds * 30)
    for i in range(n):
        if i in keys:
            scene.on_key(ord(keys[i]))
        t = t0 + i / 30
        frame = np.full((H, W, 3), 90, np.uint8)
        scene.update(hands_fn(t), frame, t)
        if draw:
            scene.draw(frame)
    return t0 + n / 30


def palm_near_clone(scene, size=95.0, grow=1.0):
    x = scene.clone.mirror_x - scene.clone.side * 40
    return [make_hand(OPEN_PALM, (x, 480), size * grow)]


def test_full_gesture_path():
    s = make_scene()
    t = run(s, 0.7, lambda t: sign_hands(center=(500, 470), size=85))
    assert s.state == sc.SUMMON
    t = run(s, 0.9, t0=t)
    assert s.state == sc.READY and s.visibility == 1.0
    t = run(s, 0.6, lambda _: palm_near_clone(s), t0=t)
    assert s.state == sc.CHARGING
    t = run(s, sc.TIMING["charge"] + 0.2, lambda _: palm_near_clone(s), t0=t)
    assert s.state == sc.FULL
    # Thrust: the palm grows 50 % in ~0.2 s.
    t = run(s, 0.2, lambda tt: palm_near_clone(s, grow=1 + 2.5 * (tt - t)), t0=t)
    assert s.state in (sc.SHOT, sc.IMPACT)
    t = run(s, sc.TIMING["shot"] + sc.TIMING["impact"] + 0.2, t0=t)
    assert s.state == sc.IDLE and s.visibility == 0.0


def test_keyboard_only_path():
    s = make_scene()
    t = run(s, 1.2, keys={2: " "})
    assert s.state == sc.READY
    t = run(s, 0.2, keys={1: " "}, t0=t)
    assert s.state == sc.CHARGING
    t = run(s, 0.3, keys={1: " "}, t0=t)
    assert s.state == sc.FULL
    t = run(s, 0.3, keys={1: " "}, t0=t)
    assert s.state in (sc.SHOT, sc.IMPACT)
    run(s, 2.5, t0=t)
    assert s.state == sc.IDLE


def test_zero_resets_from_anywhere():
    s = make_scene()
    t = run(s, 1.2, keys={2: " "})
    run(s, 0.3, keys={1: " ", 5: "0"}, t0=t)
    assert s.state == sc.IDLE and s.visibility == 0.0 and not s.clone.placed


def test_no_person_no_clone():
    s = make_scene(present=False)
    run(s, 1.0, lambda t: sign_hands(center=(500, 470), size=85), keys={5: " "})
    assert s.state == sc.IDLE


def test_palm_lost_while_charging_fizzles_back_to_ready():
    s = make_scene()
    t = run(s, 1.2, keys={2: " "})
    t = run(s, 0.8, lambda _: palm_near_clone(s), t0=t)
    assert s.state == sc.CHARGING
    t = run(s, sc.TIMING["palm_lost_charge"] + 0.2, t0=t)
    assert s.state in (sc.FIZZLE, sc.READY)
    run(s, 1.0, t0=t)
    assert s.state == sc.READY


def test_sign_again_dismisses_clone():
    s = make_scene()
    t = run(s, 1.2, keys={2: " "})
    assert s.state == sc.READY
    t = run(s, 0.6, lambda t: sign_hands(center=(500, 470), size=85), t0=t)
    assert s.state == sc.DISMISS
    run(s, 1.0, t0=t)
    assert s.state == sc.IDLE


def test_mirror_clone_reflects_hands_and_swaps_labels():
    c = CloneCompositor(delay_s=0.0, mode="mirror")
    mask = FakeSegmenter().segment(None, 0)
    assert c.place(mask)
    a = c.mirror_x
    h = Hand(points=np.array([[a - 100, 300, 0]] * 21, np.float32), handedness="Right", score=0.9)
    c.push(0.0, np.zeros((H, W, 3), np.uint8), mask, [h])
    (ch,) = c.clone_hands(0.0)
    assert ch.points[0, 0] == pytest.approx(a + 100)
    assert ch.handedness == "Left"


def test_copy_clone_keeps_orientation():
    c = CloneCompositor(delay_s=0.0, mode="copy")
    mask = FakeSegmenter().segment(None, 0)
    assert c.place(mask)
    h = Hand(points=np.array([[400, 300, 0]] * 21, np.float32), handedness="Right", score=0.9)
    c.push(0.0, np.zeros((H, W, 3), np.uint8), mask, [h])
    (ch,) = c.clone_hands(0.0)
    assert ch.handedness == "Right" and ch.points[0, 0] != 400


def test_one_space_charges_fully_without_a_palm():
    s = make_scene()
    t = run(s, 1.2, keys={2: " "})
    assert s.state == sc.READY
    t = run(s, sc.TIMING["charge"] + 0.4, keys={1: " "}, t0=t)  # one press, no hands at all
    assert s.state == sc.FULL


def test_palm_hold_is_cleared_between_rounds():
    s = make_scene()
    t = run(s, 1.2, keys={2: " "})
    t = run(s, 0.3, keys={1: " ", 3: " ", 6: " "}, t0=t)      # charge, full, shoot
    run(s, sc.TIMING["shot"] + sc.TIMING["impact"] + 0.2, t0=t)
    assert s.state == sc.IDLE
    assert s.palm_trigger.progress == 0.0


def test_two_open_hands_do_not_fire_a_false_thrust():
    s = make_scene()
    t = run(s, 1.2, keys={2: " "})
    t = run(s, sc.TIMING["charge"] + 1.0, lambda _: palm_near_clone(s), t0=t)
    assert s.state == sc.FULL
    far = make_hand(OPEN_PALM, (1150, 300), 160)  # a second, bigger open hand far away

    def both(tt):
        hands = palm_near_clone(s) + [far]
        return hands if int(tt * 30) % 2 else hands[::-1]  # order flips every frame
    run(s, 1.0, both, t0=t)
    assert s.state == sc.FULL
