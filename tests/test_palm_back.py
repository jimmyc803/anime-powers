"""Palm vs back of hand, on real MediaPipe output from a live session.

tests/fixtures/palm_back_samples.json holds 24 open hands (12 palms, 12 backs)
labelled by eye from the camera frames, with MediaPipe's raw Left/Right label
and the 21 landmarks. Only the numbers are stored, no images.
"""

import json
from pathlib import Path

import numpy as np

from utils.gestures import read_palm
from utils.tracker import Hand, person_hand_label

SAMPLES = json.loads((Path(__file__).parent / "fixtures" / "palm_back_samples.json").read_text())


def classify(sample) -> bool:
    label = person_hand_label(sample["mediapipe_label"])
    hand = Hand(np.array(sample["pts"], np.float32), label, 0.9)
    return read_palm(hand).facing > 0.10


def test_real_palms_are_recognised():
    palms = [s for s in SAMPLES if s["truth"] == "palm"]
    assert sum(classify(s) for s in palms) == len(palms)


def test_real_backs_of_hands_are_rejected():
    backs = [s for s in SAMPLES if s["truth"] == "back"]
    assert sum(classify(s) for s in backs) == 0
