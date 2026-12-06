"""Debug capture (c key or --capture): saves what the app sees so it can be reviewed later.

Writes into debug/ (gitignored):
    latest.jpg        the most recent frame, always with the debug overlay drawn
    frames/*.jpg      a rolling window of recent frames (oldest deleted)
    log.jsonl         one line per sample: time, fps, hands, the power's debug lines

Only the app's own frames are saved, never the rest of the screen.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

DEBUG_DIR = Path(__file__).resolve().parent.parent / "debug"


class DebugCapture:
    def __init__(self, out_dir: Path = DEBUG_DIR, frame_every_s: float = 0.5,
                 log_every_s: float = 0.1, keep_frames: int = 600, width: int = 960) -> None:
        self.out_dir = Path(out_dir)
        self.frames_dir = self.out_dir / "frames"
        self.frame_every_s = frame_every_s
        self.log_every_s = log_every_s
        self.keep_frames = keep_frames
        self.width = width
        self.active = False
        self._next_frame = 0.0
        self._next_log = 0.0
        self._log = None

    def toggle(self) -> bool:
        if self.active:
            self.stop()
        else:
            self.start()
        return self.active

    def start(self) -> None:
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self._log = open(self.out_dir / "log.jsonl", "a", buffering=1)  # line-buffered
        self._log.write(json.dumps({"event": "capture_start", "wall": time.strftime("%H:%M:%S")}) + "\n")
        self.active = True
        self._next_frame = self._next_log = 0.0

    def stop(self) -> None:
        if self._log:
            self._log.write(json.dumps({"event": "capture_stop", "wall": time.strftime("%H:%M:%S")}) + "\n")
            self._log.close()
            self._log = None
        self.active = False

    @property
    def wants_frame(self) -> bool:
        """True when the next call will save an image (so the caller can skip drawing otherwise)."""
        return self.active and time.monotonic() >= self._next_frame

    def write(self, t: float, frame: np.ndarray | None, fps: float, hands, lines: list[str]) -> None:
        if not self.active:
            return
        now = time.monotonic()
        if now >= self._next_log:
            self._next_log = now + self.log_every_s
            self._log.write(json.dumps({
                "t": round(t, 3), "wall": time.strftime("%H:%M:%S"), "fps": round(fps, 1),
                "hands": [{"label": h.handedness, "score": round(h.score, 2),
                           "pts": np.round(h.points, 1).tolist()} for h in hands],
                "power": lines,
            }) + "\n")
        if frame is not None and now >= self._next_frame:
            self._next_frame = now + self.frame_every_s
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (self.width, int(h * self.width / w)), interpolation=cv2.INTER_AREA)
            name = time.strftime("%H%M%S") + f"_{int((now % 1) * 1000):03d}.jpg"
            cv2.imwrite(str(self.frames_dir / name), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
            cv2.imwrite(str(self.out_dir / "latest.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frames = sorted(self.frames_dir.glob("*.jpg"))
            for old in frames[: max(0, len(frames) - self.keep_frames)]:
                old.unlink(missing_ok=True)
