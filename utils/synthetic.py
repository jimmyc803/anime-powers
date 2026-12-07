"""Hand-made landmark poses, for tests and for previewing powers without a webcam.

Coordinates are in "hand units": wrist at (0, 0), up is negative y (image style),
wrist-to-middle-knuckle is about 0.9. `make_hand` scales, rotates and places them.
The poses are of a RIGHT hand as it appears in a mirrored (selfie) frame.
"""

from __future__ import annotations

import math

import numpy as np

from utils.tracker import Hand

# Right hand, palm toward camera, fingers up, thumb out to the left of the screen.
OPEN_PALM = [
    (0.00, 0.00),                                                  # wrist
    (-0.25, -0.15), (-0.42, -0.30), (-0.55, -0.45), (-0.65, -0.58),  # thumb
    (-0.20, -0.85), (-0.25, -1.20), (-0.27, -1.42), (-0.29, -1.60),  # index
    (0.00, -0.90), (0.00, -1.30), (0.00, -1.55), (0.00, -1.75),      # middle
    (0.18, -0.85), (0.22, -1.20), (0.24, -1.42), (0.26, -1.60),      # ring
    (0.33, -0.75), (0.42, -1.00), (0.47, -1.17), (0.51, -1.32),      # pinky
]

# Same hand made into a fist: fingertips curled back down toward the palm.
FIST = [
    (0.00, 0.00),
    (-0.25, -0.15), (-0.38, -0.32), (-0.30, -0.50), (-0.15, -0.58),
    (-0.20, -0.85), (-0.24, -1.00), (-0.22, -0.80), (-0.18, -0.65),
    (0.00, -0.90), (0.00, -1.05), (0.00, -0.84), (0.00, -0.68),
    (0.18, -0.85), (0.21, -0.98), (0.20, -0.80), (0.17, -0.66),
    (0.33, -0.75), (0.38, -0.88), (0.36, -0.73), (0.33, -0.62),
]

# "Sword" hand for the Shadow Clone seal: index + middle straight and together,
# ring + pinky curled, thumb folded across the palm.
SWORD = [
    (0.00, 0.00),
    (-0.22, -0.15), (-0.30, -0.35), (-0.18, -0.55), (-0.02, -0.65),
    (-0.10, -0.85), (-0.09, -1.22), (-0.08, -1.45), (-0.07, -1.63),
    (0.05, -0.90), (0.06, -1.30), (0.06, -1.55), (0.06, -1.75),
    (0.20, -0.85), (0.24, -1.00), (0.21, -0.82), (0.17, -0.68),
    (0.33, -0.75), (0.38, -0.88), (0.35, -0.74), (0.31, -0.63),
]


def sign_hands(center=(640, 360), size: float = 110.0, angle_deg: float = 90.0, offset=(0.0, 0.0)):
    """Two sword hands making the Shadow Clone seal around `center`.

    The right hand points up; the left hand is rotated by `angle_deg` and pushed
    so its fingers cross the right hand's fingers. `offset` (in hand sizes) moves
    the left hand away to make near-misses for tests.
    """
    cx, cy = center
    right = make_hand(SWORD, (cx, cy + 0.55 * size), size, angle_deg=0, handedness="Right")
    left = make_hand(SWORD, (0, 0), size, angle_deg=angle_deg, handedness="Left")
    # Put the left hand's fingertips-to-knuckles midpoint on the right hand's fingers.
    fingers_r = right.points[[6, 7, 10, 11], :2].mean(axis=0)
    fingers_l = left.points[[6, 10], :2].mean(axis=0)
    shift = fingers_r - fingers_l + np.array(offset, dtype=np.float32) * size
    left.points[:, :2] += shift
    return [right, left]


def make_hand(
    pose=OPEN_PALM,
    center: tuple[float, float] = (640, 360),
    size: float = 120.0,
    angle_deg: float = 0.0,
    handedness: str = "Right",
    back_of_hand: bool = False,
    tilt_up_deg: float = 0.0,
) -> Hand:
    """Build a Hand from a pose.

    size:         wrist-to-middle-knuckle length in pixels (hand units * size/0.9)
    angle_deg:    in-plane rotation
    handedness:   "Left" mirrors the pose horizontally (a left palm looks like a
                  flipped right palm)
    back_of_hand: also mirror, keeping the label: you're now looking at the back.
    tilt_up_deg:  turn the palm from facing the camera toward the ceiling (fingers
                  lean away from the camera), like holding a ball. 90 = flat palm up.
    """
    pts = np.array(pose, dtype=np.float32)
    mirror = (handedness == "Left") != back_of_hand
    if mirror:
        pts[:, 0] *= -1
    a = math.radians(angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=np.float32)
    pts = pts @ rot.T
    pts *= size / 0.9
    # Place it so the palm (not the wrist) sits at `center`.
    palm = pts[[0, 5, 9, 13, 17]].mean(axis=0)
    pts += np.array(center, dtype=np.float32) - palm
    out = np.zeros((21, 3), dtype=np.float32)
    out[:, :2] = pts
    if tilt_up_deg:
        # Rotate about the horizontal axis through the palm: points above the palm
        # (the fingers) move away from the camera and look shorter on screen.
        f = math.radians(tilt_up_deg)
        dy = out[:, 1] - center[1]
        out[:, 1] = center[1] + dy * math.cos(f)
        out[:, 2] = -dy * math.sin(f)
    return Hand(points=out, handedness=handedness, score=0.98)
