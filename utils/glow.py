"""Shared drawing helpers for glowing effects.

The core trick behind every "energy" look here is additive blending:

1. Draw the effect in bright colors on a black layer.
2. Blur a copy of that layer and add it back: that is the soft bloom/halo.
3. *Add* the layer onto the camera frame (cv2.add clips at 255). Black adds
   nothing, so only the glowing parts show, and bright areas push toward white
   the way real light does.

Blurring is the expensive step, so it only runs on a small box around the
effect, and wide blurs run on a downscaled copy.
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def bgr(r: int, g: int, b: int) -> tuple[int, int, int]:
    """OpenCV wants colors as (blue, green, red). Write them as RGB, convert here."""
    return (b, g, r)


def scale_color(color: tuple[int, int, int], k: float) -> tuple[int, int, int]:
    k = max(0.0, k)
    return tuple(int(min(255, c * k)) for c in color)


def bloom(layer: np.ndarray, sigma: float, strength: float = 1.5, downscale: int = 2) -> np.ndarray:
    """Return layer + a blurred copy of itself (the halo).

    The blur runs at 1/downscale resolution: a wide Gaussian on a small image looks
    the same as on the full image and costs a fraction of the time.
    """
    h, w = layer.shape[:2]
    if h < 4 or w < 4:
        return layer
    small = cv2.resize(layer, (max(1, w // downscale), max(1, h // downscale)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigmaX=max(0.5, sigma / downscale))
    halo = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(layer, 1.0, halo, strength, 0)


def blit_additive(frame: np.ndarray, layer: np.ndarray, center: tuple[float, float], intensity: float = 1.0) -> None:
    """Add `layer` onto `frame` (in place), with the layer's middle at `center`.

    Handles layers that hang off the edge of the frame.
    """
    if intensity <= 0.003:
        return
    lh, lw = layer.shape[:2]
    fh, fw = frame.shape[:2]
    x0 = int(round(center[0])) - lw // 2
    y0 = int(round(center[1])) - lh // 2
    # Intersection of layer rectangle and frame rectangle.
    fx0, fy0 = max(0, x0), max(0, y0)
    fx1, fy1 = min(fw, x0 + lw), min(fh, y0 + lh)
    if fx1 <= fx0 or fy1 <= fy0:
        return
    crop = layer[fy0 - y0 : fy1 - y0, fx0 - x0 : fx1 - x0]
    if intensity < 0.999:
        crop = cv2.convertScaleAbs(crop, alpha=intensity)
    frame[fy0:fy1, fx0:fx1] = cv2.add(frame[fy0:fy1, fx0:fx1], crop)


def darken_under(frame: np.ndarray, mask: np.ndarray, center: tuple[float, float], amount: float) -> None:
    """Dim the frame under a soft mask (uint8, 255 = full), centered at `center`.

    Additive glow can only brighten. On a white wall or shirt there's no room
    left, so the effect washes out to white. A soft shadow underneath first
    gives the color something darker to stand out against.
    """
    if amount <= 0.003:
        return
    mh, mw = mask.shape[:2]
    fh, fw = frame.shape[:2]
    x0 = int(round(center[0])) - mw // 2
    y0 = int(round(center[1])) - mh // 2
    fx0, fy0 = max(0, x0), max(0, y0)
    fx1, fy1 = min(fw, x0 + mw), min(fh, y0 + mh)
    if fx1 <= fx0 or fy1 <= fy0:
        return
    m = mask[fy0 - y0 : fy1 - y0, fx0 - x0 : fx1 - x0]
    factor = cv2.convertScaleAbs(m, alpha=-min(amount, 1.0), beta=255)  # 255 - amount * mask
    factor = cv2.merge([factor, factor, factor])
    frame[fy0:fy1, fx0:fx1] = cv2.multiply(frame[fy0:fy1, fx0:fx1], factor, scale=1 / 255)


# Easing curves: map a 0..1 progress value to a 0..1 (or slightly over) shape.
def ease_out_cubic(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def ease_out_back(x: float, overshoot: float = 1.9) -> float:
    """Goes slightly past 1 then settles back: a "pop" into existence."""
    x = min(max(x, 0.0), 1.0)
    c3 = overshoot + 1
    return 1 + c3 * (x - 1) ** 3 + overshoot * (x - 1) ** 2


def ease_in_out_sine(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return -(math.cos(math.pi * x) - 1) / 2
