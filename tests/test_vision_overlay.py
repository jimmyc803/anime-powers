import numpy as np

from powers.rasengan import Rasengan
from tests.test_shadow_clone import make_scene
from utils.synthetic import FIST, OPEN_PALM, make_hand
from utils.vision_overlay import CROP_ASPECT, VisionOverlay, describe_gesture, hand_lines, mirror_hands

W, H = 1280, 720


def test_mirror_hands_flips_x_and_keeps_label():
    hand = make_hand(center=(300, 360), handedness="Left")
    (m,) = mirror_hands([hand], W)
    assert np.allclose(m.points[:, 0], W - 1 - hand.points[:, 0])
    assert np.allclose(m.points[:, 1:], hand.points[:, 1:])
    assert m.handedness == "Left" and m.score == hand.score
    assert hand.points[0, 0] != m.points[0, 0]  # original untouched


def test_gesture_names():
    assert describe_gesture(make_hand(OPEN_PALM)).startswith("open palm")
    assert describe_gesture(make_hand(FIST)) == "fist"


def test_hand_lines_counts_landmarks():
    hands = [make_hand(center=(400, 360), handedness="Left"), make_hand(center=(900, 360))]
    lines = hand_lines(hands)
    assert lines[0] == "> hands detected: 2   landmarks: 42"
    assert lines[1].startswith("> left:") and lines[2].startswith("> right:")


def test_readout_stays_inside_the_reel_crop():
    frame = np.zeros((H, W, 3), np.uint8) + 128
    VisionOverlay().draw_readout(frame, ["> a fairly long line of readout text, like the real one"])
    changed = np.argwhere((frame != 128).any(axis=2))
    crop_w = int(H * CROP_ASPECT)
    left = (W - crop_w) // 2
    assert changed.size
    assert changed[:, 1].min() >= left and changed[:, 1].max() < left + crop_w


def test_draw_with_no_hands_and_tiny_frames():
    for shape in [(H, W, 3), (240, 320, 3), (40, 60, 3)]:
        VisionOverlay().draw(np.zeros(shape, np.uint8), [], ["> rasengan: waiting for palm up"])


def test_power_readouts():
    r = Rasengan(seed=1, hand_layer=False)
    assert r.readout() == ["> rasengan: waiting for palm up"]
    scene = make_scene()
    assert scene.readout()[0] == "> jutsu.state = idle"


def test_readout_is_capped_and_keeps_power_lines():
    seen = []
    ov = VisionOverlay()
    ov.draw_readout = lambda frame, lines: seen.extend(lines)
    hands = [make_hand(center=(400, 360), handedness="Left"), make_hand(center=(900, 360))]
    power = ["> jutsu.state = charging", "> clone.opacity = 1.00", "> rasengan.charge = 0.72"]
    ov.draw(np.zeros((H, W, 3), np.uint8), hands, power)
    assert len(seen) == 5 and seen[-3:] == power and seen[0].startswith("> hands detected: 2")


def test_rasengan_ignores_a_palm_facing_the_camera():
    def run(hand):
        r = Rasengan(seed=1, hand_layer=False)
        for k in range(40):
            r.update([hand], np.zeros((H, W, 3), np.uint8), 10 + k / 30)
        return r.readout()[0]

    assert run(make_hand(OPEN_PALM, (640, 400), 120)) == "> rasengan: waiting for palm up"
    assert run(make_hand(OPEN_PALM, (640, 400), 120, tilt_up_deg=60)).endswith("charge = 1.00")
