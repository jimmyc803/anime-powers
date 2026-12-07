"""Layering: keep your real hand in front of an effect drawn over it.

The picture is built back to front, like layers:

    you and the room  ->  the ball (and its glow)  ->  your hand

Effects are painted on top of the camera image, so on their own they'd cover the
hand too. To put the hand back on top: copy the hand's pixels before drawing, then
paste them back afterwards through a soft "hand mask".

The hand mask comes from two sources:
- the segmenter's skin mask (exact outline of hands and arms), limited to the area
  around this hand's landmarks so your face and the other hand aren't included;
- without a skin mask (no model, tests): a shape drawn from the landmarks
  (palm polygon + thick finger lines).

    grab = grab_hand(frame, points, size)          # before drawing the effect
    ...draw the effect...
    restore_hand(frame, grab, points, size, skin)  # after
"""

from __future__ import annotations

import cv2
import numpy as np

# Landmark chains drawn as thick lines for the landmark-only hand shape.
FINGER_CHAINS = [
    (1, 2, 3, 4),       # thumb
    (5, 6, 7, 8),       # index: knuckle -> tip
    (9, 10, 11, 12),    # middle
    (13, 14, 15, 16),   # ring
    (17, 18, 19, 20),   # pinky
]
PALM = [0, 1, 2, 5, 9, 13, 17]
FINGER_WIDTH = 0.21   # finger thickness, as a fraction of hand size (wrist -> middle knuckle)
REGION_GROW = 0.35    # how far around the landmarks the skin mask is trusted, in hand sizes
PAD = 0.8             # extra margin of the copied area, in hand sizes (covers the forearm a bit)


def _box(points: np.ndarray, size: float, shape) -> tuple[int, int, int, int] | None:
    pad = PAD * size
    h, w = shape[:2]
    x0 = max(0, int(points[:, 0].min() - pad)); x1 = min(w, int(points[:, 0].max() + pad) + 1)
    y0 = max(0, int(points[:, 1].min() - pad)); y1 = min(h, int(points[:, 1].max() + pad) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def landmark_hand_shape(points: np.ndarray, size: float, box, width: float = FINGER_WIDTH) -> np.ndarray:
    """uint8 mask (box-sized) of the hand drawn from its landmarks."""
    x0, y0, x1, y1 = box
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    off = np.array([x0, y0], dtype=np.float32)
    palm = ((points[PALM, :2] - off) * 16).astype(np.int32)
    cv2.fillConvexPoly(mask, cv2.convexHull(palm), 255, cv2.LINE_AA, 4)
    thick = max(2, int(width * size))
    for chain in FINGER_CHAINS:
        pts = points[list(chain), :2] - off
        # The tip landmark is the fingertip pad, not its end: extend a little past it.
        d = pts[-1] - pts[-2]
        n = float(np.hypot(*d))
        if n > 1e-3:
            pts = np.vstack([pts, pts[-1] + d / n * 0.08 * size])
        cv2.polylines(mask, [(pts * 16).astype(np.int32)], False, 255, thick, cv2.LINE_AA, 4)
    return mask


def hand_alpha(points: np.ndarray, size: float, box, skin: np.ndarray | None) -> np.ndarray:
    """float32 0..1, box-sized: how much each pixel is this hand."""
    x0, y0, x1, y1 = box
    if skin is not None:
        # Where the landmarks say the hand roughly is (generous), times the exact skin mask.
        region = landmark_hand_shape(points, size, box, width=FINGER_WIDTH + 2 * REGION_GROW)
        region = cv2.GaussianBlur(region, (0, 0), sigmaX=max(1.0, 0.1 * size))
        alpha = skin[y0:y1, x0:x1] * (region.astype(np.float32) / 255.0)
        return cv2.GaussianBlur(alpha, (0, 0), sigmaX=max(0.8, 0.015 * size))
    shape = landmark_hand_shape(points, size, box)
    shape = cv2.GaussianBlur(shape, (0, 0), sigmaX=max(1.0, 0.04 * size))
    return shape.astype(np.float32) / 255.0


def grab_hand(frame: np.ndarray, points: np.ndarray | None, size: float):
    """Copy the area around the hand before an effect is drawn over it."""
    if points is None or size <= 1:
        return None
    box = _box(points, size, frame.shape)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    return box, frame[y0:y1, x0:x1].copy()


def restore_hand(frame: np.ndarray, grab, points: np.ndarray | None, size: float,
                 skin: np.ndarray | None = None, strength: float = 0.88) -> None:
    """Paste the hand back over the effect. `strength` < 1 leaves a little of the
    effect's light on the skin, like glow spilling onto it."""
    if grab is None or points is None:
        return
    box, original = grab
    x0, y0, x1, y1 = box
    alpha = hand_alpha(points, size, box, skin) * strength
    # Fade to nothing at the copied area's border, so a hand reaching past it never
    # leaves a straight edge cut into the effect.
    bh, bw = alpha.shape
    ramp = max(2.0, 0.25 * size)
    ys = np.minimum(np.arange(bh), np.arange(bh)[::-1]).astype(np.float32)
    xs = np.minimum(np.arange(bw), np.arange(bw)[::-1]).astype(np.float32)
    alpha *= np.clip(ys[:, None] / ramp, 0, 1) * np.clip(xs[None, :] / ramp, 0, 1)
    roi = frame[y0:y1, x0:x1]
    frame[y0:y1, x0:x1] = cv2.blendLinear(roi, original, 1.0 - alpha, alpha)
