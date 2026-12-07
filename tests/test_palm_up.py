"""Palm held *up* (the way you'd hold a ball), on real MediaPipe output.

tests/fixtures/palm_up_samples.json holds 111 hands from a live session, labelled
by eye: 90 palms (mostly upturned and cupped, a few facing the camera) and 21 backs
of hands (fist, hand resting on the head, back toward the camera). Labels are
already the person's own hand (after the mirrored-frame swap). Only landmark
numbers are stored, no images.
"""

import json
from pathlib import Path

import numpy as np

from utils.gestures import FACING_THRESHOLD, read_palm
from utils.synthetic import OPEN_PALM, make_hand
from utils.tracker import Hand

SAMPLES = json.loads((Path(__file__).parent / "fixtures" / "palm_up_samples.json").read_text())


def reading(sample):
    return read_palm(Hand(np.array(sample["pts"], np.float32), sample["label"], 0.9))


def test_upturned_palms_count_as_showing_the_palm():
    palms = [s for s in SAMPLES if s["truth"] == "palm"]
    shown = sum(reading(s).facing > FACING_THRESHOLD for s in palms)
    assert shown >= len(palms) - 1  # 89 of 90; the miss is nearly edge-on


def test_upturned_palms_count_as_open():
    """Fingers pointing at the camera look short on screen; the 3D check keeps them 'out'."""
    palms = [s for s in SAMPLES if s["truth"] == "palm"]
    assert sum(reading(s).is_open for s in palms) >= len(palms) - 1


def test_backs_of_hands_still_rejected():
    backs = [s for s in SAMPLES if s["truth"] == "back"]
    assert sum(reading(s).facing > FACING_THRESHOLD for s in backs) == 0


def test_rasengan_needs_the_palm_turned_up():
    """Held up like a ball: yes. Just facing the camera (a wave, a "stop"): no."""
    palms = [reading(s) for s in SAMPLES if s["truth"] == "palm"]
    upturned = [r for r in palms if r.facing > FACING_THRESHOLD and r.up > 0.55]
    facing_camera = [r for r in palms if r.up < 0.1]
    assert len(upturned) >= 85 and all(r.is_palm_up for r in upturned)
    assert facing_camera and not any(r.is_palm_up for r in facing_camera)
    for hand in ("Left", "Right"):
        assert not read_palm(make_hand(OPEN_PALM, handedness=hand)).is_palm_up
        assert read_palm(make_hand(OPEN_PALM, handedness=hand, tilt_up_deg=60)).is_palm_up
