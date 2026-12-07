"""Keep your real fingers in front of an effect drawn over your hand.

Effects are painted on top of the camera image, so a ball "held" in the palm
covers the fingers too and looks like it's floating in front of the hand. To
make it look gripped: copy the finger pixels before drawing, then paste them
back on top afterwards, along the finger landmarks (middle joint to tip, plus
the thumb), with soft edges and a little of the glow left on them.

    grab = grab_fingers(frame, points, size)   # before drawing the effect
    ...draw the effect...
    restore_fingers(frame, grab, points, size)  # after
"""

from __future__ import annotations

import cv2
import numpy as np

# Landmark chains that can sit in front of a ball held in the palm.
FINGER_CHAINS = [
    (2, 3, 4),      # thumb: MCP -> IP -> tip
    (6, 7, 8),      # index: PIP -> DIP -> tip
    (10, 11, 12),   # middle
    (14, 15, 16),   # ring
    (18, 19, 20),   # pinky
]
FINGER_WIDTH = 0.19  # finger thickness as a fraction of hand size (wrist -> middle knuckle)
# Inside the ball, fingers only come back near its rim (from RIM_START to RIM_FULL
# of the radius). Fingers pointing at the camera (palm turned up) cross the middle
# of the ball on screen and would look like sticks through it; fingertips wrapping
# its edge are what make it look held.
RIM_START, RIM_FULL = 0.55, 0.85


def _box(points: np.ndarray, size: float, shape) -> tuple[int, int, int, int] | None:
    idx = [i for chain in FINGER_CHAINS for i in chain]
    pad = FINGER_WIDTH * size
    h, w = shape[:2]
    x0 = max(0, int(points[idx, 0].min() - pad)); x1 = min(w, int(points[idx, 0].max() + pad) + 1)
    y0 = max(0, int(points[idx, 1].min() - pad)); y1 = min(h, int(points[idx, 1].max() + pad) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def grab_fingers(frame: np.ndarray, points: np.ndarray | None, size: float):
    """Copy the area around the fingers before an effect is drawn over it."""
    if points is None or size <= 1:
        return None
    box = _box(points, size, frame.shape)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    return box, frame[y0:y1, x0:x1].copy()


def restore_fingers(frame: np.ndarray, grab, points: np.ndarray | None, size: float,
                    strength: float = 0.85, ball=None) -> None:
    """Paste the fingers back over the effect. `strength` < 1 leaves a little of
    the effect's light on them, like glow spilling onto the skin. `ball` is
    (center, radius): inside it, only the rim gets fingers back."""
    if grab is None or points is None:
        return
    (x0, y0, x1, y1), original = grab
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    width = max(2, int(FINGER_WIDTH * size))
    off = np.array([x0, y0], dtype=np.float32)
    for chain in FINGER_CHAINS:
        pts = ((points[list(chain), :2] - off) * 16).astype(np.int32)
        cv2.polylines(mask, [pts], False, 255, width, cv2.LINE_AA, 4)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(1.0, width * 0.18))
    alpha = mask.astype(np.float32) * (strength / 255.0)
    if ball is not None and ball[1] > 1:
        (bx, by), radius = ball
        ys, xs = np.ogrid[y0:y1, x0:x1]
        d = np.sqrt((xs - bx) ** 2 + (ys - by) ** 2, dtype=np.float32) / radius
        alpha *= np.clip((d - RIM_START) / (RIM_FULL - RIM_START), 0.0, 1.0)
    roi = frame[y0:y1, x0:x1]
    frame[y0:y1, x0:x1] = cv2.blendLinear(roi, original, 1.0 - alpha, alpha)
