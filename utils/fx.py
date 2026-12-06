"""Full-screen anime effects shared by scene powers.

    focus_lines     radial "speed lines" closing in on a point (anime emphasis)
    whiteout        push the whole frame toward white (impact flash)
    impact_streaks  long blue-white diagonal streaks across the screen
    shockwave       expanding glowing rings
    shake           move the whole picture a few pixels (camera shake)
    energy_stream   flowing curved strands from one point into another

All procedural; each works in place on a BGR uint8 frame.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from utils.glow import bloom, scale_color

WHITE = (255, 255, 255)
PALE_BLUE = (255, 228, 185)  # BGR


def _blend_toward_white(frame: np.ndarray, mask: np.ndarray, strength: float) -> None:
    """frame += (255 - frame) * mask * strength, with mask uint8 single channel."""
    inv = cv2.subtract(np.full_like(frame, 255), frame)
    m3 = cv2.merge([mask, mask, mask])
    add = cv2.multiply(inv, m3, scale=min(1.0, strength) / 255.0)
    cv2.add(frame, add, dst=frame)


def focus_lines(frame: np.ndarray, center, strength: float, rng: np.random.Generator,
                count: int = 90, inner: tuple[float, float] = (0.38, 0.7)) -> None:
    """Thin white wedges from the screen edges toward `center`.

    `inner` is how close the lines reach, as a fraction of the distance from
    center to the screen edge in that direction. Call with a new random line set every frame or two
    so they flicker like hand-drawn anime frames.
    """
    if strength <= 0.01:
        return
    h, w = frame.shape[:2]
    s = 0.5  # draw the mask at half resolution
    mh, mw = int(h * s), int(w * s)
    cx, cy = center[0] * s, center[1] * s
    mask = np.zeros((mh, mw), np.uint8)
    ang = rng.uniform(0, 2 * math.pi, count)
    ca, sa = np.cos(ang), np.sin(ang)
    # Distance from the center to the screen edge along each line's direction, so
    # lines reach in from every side even when the center is off to one side.
    with np.errstate(divide="ignore"):
        tx = np.where(ca > 0, (mw - cx) / ca, np.where(ca < 0, -cx / ca, np.inf))
        ty = np.where(sa > 0, (mh - cy) / sa, np.where(sa < 0, -cy / sa, np.inf))
    edge = np.maximum(np.minimum(tx, ty), 1.0)
    far = edge * 1.15 + 10
    r_in = rng.uniform(inner[0], inner[1], count) * edge
    width = rng.uniform(1.0, 4.5, count)  # half-width at the outer end, pixels (half res)
    shade = rng.uniform(150, 255, count)
    for c_, s_, f_, ri, wd, sh in zip(ca, sa, far, r_in, width, shade):
        px, py = -s_ * wd, c_ * wd  # perpendicular offset at the outer end
        pts = np.array([
            (cx + c_ * f_ + px, cy + s_ * f_ + py),
            (cx + c_ * f_ - px, cy + s_ * f_ - py),
            (cx + c_ * ri, cy + s_ * ri),
        ], dtype=np.float32)
        cv2.fillConvexPoly(mask, (pts * 16).astype(np.int32), int(sh), cv2.LINE_AA, 4)
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
    _blend_toward_white(frame, mask, strength)


def whiteout(frame: np.ndarray, amount: float, tint=(255, 250, 245)) -> None:
    """Blend the whole frame toward a (near-)white tint. amount 0..1."""
    if amount <= 0.003:
        return
    a = min(1.0, amount)
    tinted = np.empty_like(frame)
    tinted[:] = tint
    cv2.addWeighted(frame, 1 - a, tinted, a, 0, dst=frame)


def impact_streaks(frame: np.ndarray, t: float, strength: float, rng_seed: int = 0,
                   angle_deg: float = -18.0, count: int = 26) -> None:
    """Long pale-blue streaks racing across the screen, like the wind blast after a hit."""
    if strength <= 0.01:
        return
    h, w = frame.shape[:2]
    s = 0.35
    lw, lh = int(w * s), int(h * s)
    layer = np.zeros((lh, lw, 3), np.uint8)
    rng = np.random.default_rng(rng_seed)
    a = math.radians(angle_deg)
    dx, dy = math.cos(a), math.sin(a)
    nx, ny = -dy, dx
    diag = math.hypot(lw, lh)
    offs = rng.uniform(-0.6, 0.6, count) * diag
    speeds = rng.uniform(1.5, 3.5, count) * diag
    lengths = rng.uniform(0.25, 0.7, count) * diag
    widths = rng.integers(1, 6, count)
    bright = rng.uniform(0.4, 1.0, count)
    phase = rng.uniform(0, 1, count)
    for o, sp, ln, wd, br, ph in zip(offs, speeds, lengths, widths, bright, phase):
        along = ((t * sp / diag + ph) % 1.6 - 0.8) * diag  # wraps across the screen
        cx = lw / 2 + nx * o + dx * along
        cy = lh / 2 + ny * o + dy * along
        p0 = (int((cx - dx * ln / 2) * 16), int((cy - dy * ln / 2) * 16))
        p1 = (int((cx + dx * ln / 2) * 16), int((cy + dy * ln / 2) * 16))
        cv2.line(layer, p0, p1, scale_color(PALE_BLUE, br * strength), int(wd), cv2.LINE_AA, 4)
    layer = bloom(layer, sigma=4, strength=1.2)
    layer = cv2.resize(layer, (w, h), interpolation=cv2.INTER_LINEAR)
    cv2.add(frame, layer, dst=frame)


def shockwave(frame: np.ndarray, center, rings: list[tuple[float, float, float]]) -> None:
    """Glowing rings (additive). `rings` is a list of (radius, strength, thickness).
    Drawn together on one quarter-resolution layer: they're soft glows anyway."""
    rings = [r for r in rings if r[1] > 0.01 and r[0] > 1]
    if not rings:
        return
    h, w = frame.shape[:2]
    s = 0.25
    layer = np.zeros((int(h * s), int(w * s), 3), np.uint8)
    c = (int(center[0] * s * 16), int(center[1] * s * 16))
    for radius, strength, thickness in rings:
        cv2.circle(layer, c, int(radius * s * 16), scale_color(PALE_BLUE, strength),
                   max(1, int(thickness * s)), cv2.LINE_AA, 4)
        cv2.circle(layer, c, int(radius * s * 0.93 * 16), scale_color(WHITE, strength * 0.8),
                   max(1, int(thickness * s * 0.4)), cv2.LINE_AA, 4)
    layer = bloom(layer, sigma=4, strength=1.3)
    cv2.add(frame, cv2.resize(layer, (w, h), interpolation=cv2.INTER_LINEAR), dst=frame)


def shake(frame: np.ndarray, dx: float, dy: float) -> None:
    """Shift the whole picture by (dx, dy) pixels; edges are mirrored, not black."""
    if abs(dx) < 0.3 and abs(dy) < 0.3:
        return
    h, w = frame.shape[:2]
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    frame[:] = cv2.warpAffine(frame, m, (w, h), borderMode=cv2.BORDER_REFLECT_101)


def energy_stream(frame: np.ndarray, start, end, t: float, strength: float,
                  strands: int = 3, seed: int = 0, width: float = 3.0) -> None:
    """Glowing strands curving from `start` into `end`, with bright beads flowing
    along them (energy being fed from the clone's hand into the ball)."""
    if strength <= 0.01:
        return
    p0 = np.array(start, dtype=np.float32)
    p1 = np.array(end, dtype=np.float32)
    v = p1 - p0
    length = float(np.linalg.norm(v))
    if length < 8:
        return
    n = np.array([-v[1], v[0]], dtype=np.float32) / length
    h, w = frame.shape[:2]
    pad = int(0.45 * length) + 20
    x0 = max(0, int(min(p0[0], p1[0])) - pad); x1 = min(w, int(max(p0[0], p1[0])) + pad)
    y0 = max(0, int(min(p0[1], p1[1])) - pad); y1 = min(h, int(max(p0[1], p1[1])) + pad)
    if x1 <= x0 or y1 <= y0:
        return
    layer = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    off = np.array([x0, y0], dtype=np.float32)
    rng = np.random.default_rng(seed)
    u = np.linspace(0, 1, 28, dtype=np.float32)[:, None]
    for k in range(strands):
        bend = rng.uniform(-0.35, 0.35) * length
        wob = 0.06 * length * math.sin(t * rng.uniform(5, 9) + k * 2.1)
        # Quadratic Bezier with a wobbling control point.
        ctrl = (p0 + p1) / 2 + n * (bend + wob)
        pts = (1 - u) ** 2 * p0 + 2 * (1 - u) * u * ctrl + u ** 2 * p1 - off
        cv2.polylines(layer, [(pts * 16).astype(np.int32)], False, scale_color(PALE_BLUE, 0.55 * strength),
                      max(1, int(width)), cv2.LINE_AA, 4)
        # Beads flowing toward the end point.
        for j in range(4):
            q = ((t * 1.6 + j / 4 + k * 0.13) % 1.0)
            b = (1 - q) ** 2 * p0 + 2 * (1 - q) * q * ctrl + q ** 2 * p1 - off
            cv2.circle(layer, (int(b[0] * 16), int(b[1] * 16)), int((width + 2) * 16),
                       scale_color(WHITE, strength * (0.4 + 0.6 * q)), -1, cv2.LINE_AA, 4)
    layer = bloom(layer, sigma=max(3.0, width * 2), strength=1.5)
    frame[y0:y1, x0:x1] = cv2.add(frame[y0:y1, x0:x1], layer)
