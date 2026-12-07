"""The Power base class. Every power is one subclass in its own file."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np

from utils.audio import Silent
from utils.tracker import Hand


class Power(ABC):
    """One effect you can pick from the menu.

    main.py calls, every frame, in this order:

        power.update(hands, frame, t)   # read the hands, advance animation state
        power.draw(frame)               # paint the effect onto the frame (in place)
        power.draw_debug(frame)         # only when debug is on (d key)

    `hands` holds up to 2 hands; it can be empty. Each Hand has 21 landmarks in
    pixel coordinates (see utils/tracker.py and utils/gestures.py).

    Keep update() for logic and draw() for pixels. Then the same state can be
    drawn more than once (handy for previews) and the frame loop stays readable.
    """

    #: shown in the menu
    name: str = "Unnamed power"
    #: one-line "how to trigger it", shown in debug mode
    hint: str = ""
    #: sound effects: self.sound.play("poof", t) / self.sound.loop(key, name, t, gain, rate).
    #: main.py attaches the real engine; tests and previews keep this silent one.
    sound = Silent()

    @abstractmethod
    def update(self, hands: list[Hand], frame: np.ndarray, t: float | None = None) -> None:
        """Advance the effect. `t` is seconds on a steady clock; default is now."""

    @abstractmethod
    def draw(self, frame: np.ndarray) -> None:
        """Draw the effect onto `frame` (BGR uint8, modified in place)."""

    def prepare(self, frame: np.ndarray, t: float | None = None) -> None:
        """Called with the camera frame *before* hand tracking runs, so slow work
        that doesn't need the hands (e.g. person segmentation) can start on another
        thread and finish while the tracker works. Pick the result up in update()."""

    def reset(self) -> None:
        """Forget all state. Called when you switch to this power."""

    def debug_lines(self) -> list[str]:
        """Text lines for the debug overlay: what the power thinks is going on."""
        return [self.hint] if self.hint else []

    def draw_debug(self, frame: np.ndarray) -> None:
        """Optional extra debug drawing (e.g. trigger progress)."""

    def readout(self) -> list[str]:
        """Code-style lines for the vision overlay (v key), e.g. "> rasengan.charge = 0.72".
        Unlike debug_lines() these are recorded, so keep them short and true."""
        return []

    def on_key(self, key: int) -> bool:
        """Handle a key main.py doesn't use (e.g. space, 0). Return True if used."""
        return False

    def prompt(self) -> str | None:
        """A short instruction shown on screen (not recorded), e.g. what to do next."""
        return None

    def close(self) -> None:
        """Release models or other resources. Called when switching away or quitting."""

    @staticmethod
    def now(t: float | None) -> float:
        return time.monotonic() if t is None else t
