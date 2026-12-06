"""Debug capture (c key or --capture): saves what the app sees so it can be reviewed later.

Writes into debug/ (gitignored):
    latest.jpg        the most recent frame, always with the debug overlay drawn
    frames/*.jpg      a rolling window of recent frames (oldest deleted)
    raw/*.jpg         the same moments as clean camera frames (no effects, no overlay),
                      so a session can be replayed offline: tools/replay_capture.py
    log.jsonl         one line per sample: time, fps, hands, the power's debug lines;
                      samples that saved a frame name it in "frame"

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
        self.raw_dir = self.out_dir / "raw"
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
        self.raw_dir.mkdir(parents=True, exist_ok=True)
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

    def write(self, t: float, frame: np.ndarray | None, fps: float, hands, lines: list[str],
              raw: np.ndarray | None = None) -> None:
        """`frame`: the annotated frame to save (or None this time); `raw`: the clean
        camera frame from the same moment."""
        if not self.active:
            return
        now = time.monotonic()
        name = None
        if frame is not None and now >= self._next_frame:
            self._next_frame = now + self.frame_every_s
            name = time.strftime("%H%M%S") + f"_{int((now % 1) * 1000):03d}.jpg"
            small = self._small(frame)
            cv2.imwrite(str(self.frames_dir / name), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
            cv2.imwrite(str(self.out_dir / "latest.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if raw is not None:
                cv2.imwrite(str(self.raw_dir / name), self._small(raw), [cv2.IMWRITE_JPEG_QUALITY, 90])
            for folder in (self.frames_dir, self.raw_dir):
                files = sorted(folder.glob("*.jpg"))
                for old in files[: max(0, len(files) - self.keep_frames)]:
                    old.unlink(missing_ok=True)
        if name is not None or now >= self._next_log:
            self._next_log = now + self.log_every_s
            h, w = (frame if frame is not None else raw).shape[:2] if (frame is not None or raw is not None) else (0, 0)
            entry = {
                "t": round(t, 3), "wall": time.strftime("%H:%M:%S"), "fps": round(fps, 1),
                "hands": [{"label": h_.handedness, "score": round(h_.score, 2),
                           "pts": np.round(h_.points, 1).tolist()} for h_ in hands],
                "power": lines,
            }
            if name is not None:
                entry["frame"] = name
                entry["size"] = [w, h]
            self._log.write(json.dumps(entry) + "\n")

    def _small(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        return cv2.resize(img, (self.width, int(h * self.width / w)), interpolation=cv2.INTER_AREA)
