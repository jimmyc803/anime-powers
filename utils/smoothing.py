"""Jitter smoothing.

Raw landmarks wobble by a few pixels every frame even when your hand is still.
Effects drawn straight on them shake. The One Euro filter (Casiez et al., 2012)
is the standard fix for hand/pointer tracking:

- when the signal moves slowly, it smooths a lot (kills jitter);
- when it moves fast, it smooths less (no laggy "rubber band" effect).

Two knobs:
    min_cutoff  lower = smoother when still (but more lag at low speed)
    beta        higher = less lag when moving fast
"""

from __future__ import annotations

import math

import numpy as np


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """Works on a float or a numpy array (filters each component independently)."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x = None
        self._dx = None
        self._t = None

    def __call__(self, x, t: float):
        x = np.asarray(x, dtype=np.float64)
        if self._x is None:
            self._x, self._dx, self._t = x, np.zeros_like(x), t
            return x.copy() if x.ndim else float(x)

        dt = t - self._t
        if dt <= 0:
            dt = 1e-3
        self._t = t

        # Smooth the speed estimate, then use speed to pick how much to smooth x.
        dx = (x - self._x) / dt
        a_d = _alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx

        speed = float(np.linalg.norm(self._dx))
        cutoff = self.min_cutoff + self.beta * speed
        a = _alpha(cutoff, dt)
        self._x = a * x + (1 - a) * self._x
        return self._x.copy() if self._x.ndim else float(self._x)


class EMA:
    """Plain exponential moving average, for simple values like an fps readout."""

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self.value: float | None = None

    def __call__(self, x: float) -> float:
        self.value = x if self.value is None else self.alpha * x + (1 - self.alpha) * self.value
        return self.value
