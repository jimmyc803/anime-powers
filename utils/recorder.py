"""Save the output to .mp4 (the r key)."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

RECORDINGS_DIR = Path(__file__).resolve().parent.parent / "recordings"


class Recorder:
    """Writes frames at a fixed output fps, keyed to real time.

    Webcam loops don't run at a perfectly steady rate. If we stamped every frame
    as 1/30 s, a loop that actually ran at 24 fps would produce a sped-up clip.
    Instead, each written frame is repeated or skipped as needed so the clip has
    `fps` frames per *real* second and plays back at true speed.
    """

    def __init__(self, out_dir: Path = RECORDINGS_DIR, fps: int = 30) -> None:
        self.out_dir = Path(out_dir)
        self.fps = fps
        self._writer: cv2.VideoWriter | None = None
        self._t0 = 0.0
        self._written = 0
        self.path: Path | None = None

    @property
    def active(self) -> bool:
        return self._writer is not None

    def start(self, frame_size: tuple[int, int], t: float) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.out_dir / time.strftime("anime-powers_%Y%m%d_%H%M%S.mp4")
        # mp4v (MPEG-4 Part 2) ships with every OpenCV build and opens in QuickTime,
        # Premiere, DaVinci, CapCut. H.264 ("avc1") usually isn't bundled with pip OpenCV.
        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, frame_size)
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video writer for {self.path}")
        self._writer, self._t0, self._written = writer, t, 0
        return self.path

    def write(self, frame: np.ndarray, t: float) -> None:
        if self._writer is None:
            return
        target = int((t - self._t0) * self.fps) + 1  # frames that should exist by now
        repeats = max(0, target - self._written)
        for _ in range(repeats):
            self._writer.write(frame)
        self._written += repeats

    @property
    def duration(self) -> float:
        """Length of the clip written so far, in seconds."""
        return self._written / self.fps

    def elapsed(self, t: float) -> float:
        """Seconds since recording started (0 when not recording)."""
        return t - self._t0 if self.active else 0.0

    def stop(self) -> Path | None:
        if self._writer is None:
            return None
        self._writer.release()
        self._writer = None
        return self.path

    def toggle(self, frame_size: tuple[int, int], t: float) -> tuple[bool, Path | None]:
        """Start if stopped, stop if started. Returns (now_recording, path)."""
        if self.active:
            return False, self.stop()
        return True, self.start(frame_size, t)
