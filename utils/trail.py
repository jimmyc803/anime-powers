"""Wind-streak trail: a comet tail of thin streaks behind a moving ball.

Every frame, push() the ball's position. draw() looks at where it has been in the
last ~0.3 s and, if it has moved far enough, draws a bundle of thin lines along
that path: each line has its own fixed sideways offset, start and length, and fades
toward the tail. The faster the ball moves, the stronger the trail; when it stops,
the trail shrinks back into it and disappears.

Drawn on a small layer around the path only, then bloomed and added onto the frame.
"""

from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

from utils.glow import bloom

COLOR = (255, 210, 120)  # BGR: cyan-blue, brightest at the head


class WindTrail:
    def __init__(self, rng: np.random.Generator, streaks: int = 26, window_s: float = 0.3) -> None:
        self.window_s = window_s
        self._hist: deque[tuple[float, float, float]] = deque(maxlen=64)
        # Each streak keeps its shape from frame to frame (no flicker): sideways
        # offset (in ball radii), where along the path it starts and how much of
        # it it covers (fractions), brightness, and a wobble phase.
        self.offset = rng.normal(0.0, 0.45, streaks)
        self.start = rng.uniform(0.0, 0.33, streaks)
        self.length = rng.uniform(0.33, 1.0, streaks)
        self.bright = rng.uniform(0.4, 1.0, streaks)
        self.phase = rng.uniform(0, 2 * math.pi, streaks)

    def push(self, t: float, pos) -> None:
        if pos is None:
            return
        self._hist.append((t, float(pos[0]), float(pos[1])))

    def clear(self) -> None:
        self._hist.clear()

    def _path(self, t: float, n: int = 18) -> tuple[np.ndarray, float] | None:
        """The recent path, newest point first, resampled to n evenly spaced points."""
        pts = [(x, y) for (ts, x, y) in reversed(self._hist) if t - ts <= self.window_s]
        if len(pts) < 2:
            return None
        P = np.array(pts, np.float32)
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        cum = np.r_[0.0, np.cumsum(seg)]
        total = float(cum[-1])
        if total < 1.0:
            return None
        u = np.linspace(0.0, total, n, dtype=np.float32)
        return np.stack([np.interp(u, cum, P[:, 0]), np.interp(u, cum, P[:, 1])], axis=1), total

    def draw(self, frame: np.ndarray, t: float, radius: float, strength: float = 1.0) -> None:
        if radius <= 2 or strength <= 0.01:
            return
        found = self._path(t)
        if found is None:
            return
        P, total = found
        # Only once it's really moving: under ~0.6 radii in 0.3 s is just drift.
        amount = strength * float(np.clip((total / radius - 0.6) / 2.0, 0.0, 1.0))
        if amount <= 0.01:
            return
        h, w = frame.shape[:2]
        pad = int(radius * 1.6) + 8
        x0 = max(0, int(P[:, 0].min()) - pad); x1 = min(w, int(P[:, 0].max()) + pad)
        y0 = max(0, int(P[:, 1].min()) - pad); y1 = min(h, int(P[:, 1].max()) + pad)
        if x1 <= x0 or y1 <= y0:
            return
        P = P - np.array([x0, y0], np.float32)
        tang = np.gradient(P, axis=0)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-3)
        normal = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
        n = len(P)
        layer = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
        for off, st, ln, br, ph in zip(self.offset, self.start, self.length, self.bright, self.phase):
            a = int(st * n)
            b = min(n, a + max(2, int(ln * n)))
            wobble = 0.06 * math.sin(t * 9.0 + ph)
            Q = P[a:b] + normal[a:b] * ((off + wobble) * radius)
            q16 = (Q * 16).astype(np.int32)
            for i in range(len(Q) - 1):
                f = (1.0 - (a + i) / n) * br * amount
                color = (COLOR[0] * f, COLOR[1] * f, COLOR[2] * f)
                cv2.line(layer, tuple(q16[i]), tuple(q16[i + 1]), color, 1, cv2.LINE_AA, 4)
        layer = bloom(layer, sigma=3, strength=1.3)
        frame[y0:y1, x0:x1] = cv2.add(frame[y0:y1, x0:x1], layer)
