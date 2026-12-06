"""Cartoon smoke "poof": the cloud a shadow clone appears or vanishes in.

Each puff is a soft disc that grows, drifts outward and fades. Unlike the glow
effects (added light), smoke *covers* what's behind it, so it is alpha-blended:
    frame = frame * (1 - alpha) + smoke_color * alpha

Look: fairly crisp edges and a lighter top / darker bottom on every puff, which
reads as a puffy anime cloud rather than realistic haze. Rendered at half
resolution in a box around the cloud, then scaled up (smoke is soft anyway).
"""

from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=1)
def _disc() -> tuple[np.ndarray, np.ndarray]:
    """(alpha, shade) sprites for one puff, 128x128 float32."""
    n = 128
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    d = np.hypot(xx - n / 2 + 0.5, yy - n / 2 + 0.5) / (n / 2)
    alpha = np.clip((1.0 - d) / 0.22, 0.0, 1.0)  # crisp-ish edge: solid until ~78 % radius
    alpha = alpha * alpha * (3 - 2 * alpha)      # smoothstep
    # Light from above: top of the puff bright, bottom a little grey.
    shade = 1.0 - 0.28 * np.clip((yy / n - 0.25) / 0.75, 0, 1)
    return alpha, shade.astype(np.float32)


@lru_cache(maxsize=256)
def _disc_at(size: int) -> tuple[np.ndarray, np.ndarray]:
    """The puff sprites resized to `size` pixels (cached: sizes repeat a lot)."""
    a, s = _disc()
    return (cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA),
            cv2.resize(s, (size, size), interpolation=cv2.INTER_AREA))


class SmokePoof:
    FIELDS = ("x", "y", "r0", "grow", "vx", "vy", "life", "max_life", "tone")

    def __init__(self, rng: np.random.Generator, color=(242, 240, 236)) -> None:
        self.rng = rng
        self.color = np.array(color, dtype=np.float32)  # BGR, near-white
        self.p = np.zeros((0, len(self.FIELDS)), dtype=np.float32)

    @property
    def active(self) -> bool:
        return len(self.p) > 0

    def burst(self, box: tuple[int, int, int, int], count: int = 38, power: float = 1.0,
              shy_dir: int = 0) -> None:
        """Fill the box (x0, y0, x1, y1), e.g. where the clone stands, with a cloud
        that bursts outward. `shy_dir` (+1 = right, -1 = left, 0 = none) is a side
        the cloud should mostly avoid drifting toward (e.g. where you are)."""
        x0, y0, x1, y1 = box
        w, h = max(20, x1 - x0), max(20, y1 - y0)
        cx, cy = (x0 + x1) / 2, y0 + 0.5 * h
        rng = self.rng
        ang = rng.uniform(0, 2 * math.pi, count)
        rad = np.sqrt(rng.uniform(0, 1, count))  # uniform over the ellipse
        x = cx + np.cos(ang) * rad * w * 0.45
        y = cy + np.sin(ang) * rad * h * 0.42
        r0 = rng.uniform(0.13, 0.24, count) * min(w, h * 0.8) * (0.85 + 0.3 * power)
        speed = rng.uniform(60, 240, count) * power
        out = np.stack([x - cx, y - cy], axis=1)
        out /= np.maximum(1e-3, np.linalg.norm(out, axis=1, keepdims=True))
        if shy_dir:
            toward = out[:, 0] * shy_dir > 0
            out[toward, 0] *= 0.25  # drift that way only a little
        life = rng.uniform(0.75, 1.25, count)
        new = np.stack([
            x, y, r0, rng.uniform(0.7, 1.2, count),
            out[:, 0] * speed, out[:, 1] * speed - rng.uniform(10, 60, count),
            life, life, rng.uniform(0.9, 1.0, count),
        ], axis=1).astype(np.float32)
        self.p = np.concatenate([self.p, new])

    def step(self, dt: float) -> None:
        if not len(self.p):
            return
        p = self.p
        drag = math.exp(-3.2 * dt)
        p[:, 4] *= drag
        p[:, 5] = p[:, 5] * drag - 22 * dt  # keep rising a little
        p[:, 0] += p[:, 4] * dt
        p[:, 1] += p[:, 5] * dt
        p[:, 6] -= dt
        self.p = p[p[:, 6] > 0]

    def clear(self) -> None:
        self.p = self.p[:0]

    def draw(self, frame: np.ndarray, scale: float = 0.35, behind: np.ndarray | None = None) -> None:
        """`behind`: optional float mask (1 = something in front of the smoke, e.g.
        the live person), so the cloud is hidden where that mask is."""
        if not len(self.p):
            return
        fh, fw = frame.shape[:2]
        x, y, r0, grow, _, _, life, max_life, tone = self.p.T
        age = 1.0 - life / max_life                       # 0 -> 1
        r = r0 * (1.0 + grow * (1 - (1 - age) ** 2))      # grows fast, then slows
        a = np.clip(age / 0.06, 0, 1) * (1 - age) ** 1.6  # pop in, fade out
        a *= 0.97

        bx0 = int(max(0, (x - r).min())); by0 = int(max(0, (y - r).min()))
        bx1 = min(fw, int((x + r).max()) + 1); by1 = min(fh, int((y + r).max()) + 1)
        if bx1 <= bx0 or by1 <= by0:
            return
        cw, ch = max(1, int((bx1 - bx0) * scale)), max(1, int((by1 - by0) * scale))
        acc_a = np.zeros((ch, cw), np.float32)     # combined coverage
        acc_s = np.zeros((ch, cw), np.float32)     # sum of shade * puff alpha
        acc_w = np.zeros((ch, cw), np.float32)     # sum of puff alpha
        for i in range(len(x)):
            rr = r[i] * scale
            size = (int(2 * rr) // 2) * 2 + 1  # odd sizes, bucketed by 2 px for the cache
            if size < 2 or a[i] <= 0.01:
                continue
            px = int((x[i] - bx0) * scale - rr); py = int((y[i] - by0) * scale - rr)
            sx0, sy0 = max(0, px), max(0, py)
            sx1, sy1 = min(cw, px + size), min(ch, py + size)
            if sx1 <= sx0 or sy1 <= sy0:
                continue
            disc_a, disc_s = _disc_at(size)
            da = disc_a[sy0 - py:sy1 - py, sx0 - px:sx1 - px]
            ds = disc_s[sy0 - py:sy1 - py, sx0 - px:sx1 - px]
            pa = da * a[i]
            # "Screen" combine: overlapping puffs get denser but never exceed 1.
            sub_a = acc_a[sy0:sy1, sx0:sx1]
            acc_s[sy0:sy1, sx0:sx1] += pa * ds * tone[i]
            acc_w[sy0:sy1, sx0:sx1] += pa
            acc_a[sy0:sy1, sx0:sx1] = 1 - (1 - sub_a) * (1 - pa)
        shade = acc_s / np.maximum(acc_w, 1e-4)  # alpha-weighted average shade
        size = (bx1 - bx0, by1 - by0)
        A = cv2.resize(acc_a, size, interpolation=cv2.INTER_LINEAR)
        if behind is not None:
            A = A * (1.0 - behind[by0:by1, bx0:bx1])
        S = cv2.resize(np.clip(shade, 0.6, 1.0), size, interpolation=cv2.INTER_LINEAR)
        # Smoke color image, then OpenCV's per-pixel blend (much faster than numpy here).
        smoke = cv2.merge([cv2.convertScaleAbs(S, alpha=float(c)) for c in self.color])
        roi = frame[by0:by1, bx0:bx1]
        frame[by0:by1, bx0:bx1] = cv2.blendLinear(roi, smoke, 1.0 - A, A)
