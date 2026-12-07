"""On-screen overlays: power menu, debug landmarks and text, recording dot.

These are drawn *after* the frame is sent to the recorder, so recorded clips
stay clean.
"""

from __future__ import annotations

import cv2
import numpy as np
from mediapipe.tasks.python.vision import HandLandmarksConnections

from utils.tracker import Hand

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
DIM = (170, 170, 170)
ACCENT = (255, 200, 90)  # light blue (BGR)
RED = (40, 40, 230)

HAND_CONNECTIONS = [(c.start, c.end) for c in HandLandmarksConnections.HAND_CONNECTIONS]
FINGERTIPS = {4, 8, 12, 16, 20}


def _panel(frame: np.ndarray, x: int, y: int, w: int, h: int, alpha: float = 0.55) -> None:
    """Darken a rectangle so text on top stays readable over any background."""
    fh, fw = frame.shape[:2]
    x1, y1 = min(fw, x + w), min(fh, y + h)
    if x1 <= x or y1 <= y:
        return
    roi = frame[y:y1, x:x1]
    frame[y:y1, x:x1] = cv2.addWeighted(roi, 1 - alpha, np.zeros_like(roi), alpha, 0)


def _text(frame, text, org, scale=0.5, color=WHITE, thickness=1) -> None:
    cv2.putText(frame, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def _width(text: str, scale: float, thickness: int) -> int:
    # Small safety margin: OpenCV 5's anti-aliased font draws a little wider than it measures.
    return int(cv2.getTextSize(text, FONT, scale, thickness)[0][0] * 1.06) + 2


def draw_menu(frame: np.ndarray, power_names: list[str], current: int, debug: bool, capturing: bool = False,
              vision: bool = False, sound: bool | None = None) -> None:
    line_h = 24
    sound_key = "" if sound is None else f"m sound [{'on' if sound else 'off'}]  "
    keys = (f"v vision [{'on' if vision else 'off'}]  {sound_key}d debug [{'on' if debug else 'off'}]  r record  "
            f"c capture [{'on' if capturing else 'off'}]  q quit")
    rows = [(f"{'>' if i == current else ' '} {i + 1}  {name}", i == current) for i, name in enumerate(power_names)]
    width = max([_width(keys, 0.45, 1)] + [_width(r, 0.55, 2) for r, _ in rows]) + 24
    height = 12 + line_h * len(rows) + 20
    _panel(frame, 10, 10, width, height)
    y = 32
    for text, selected in rows:
        _text(frame, text, (20, y), 0.55, ACCENT if selected else DIM, 2 if selected else 1)
        y += line_h
    _text(frame, keys, (20, y - 2), 0.45, DIM)


def draw_recording(frame: np.ndarray, t: float, elapsed: float) -> None:
    w = frame.shape[1]
    if int(t * 2) % 2 == 0:  # blink twice per second
        cv2.circle(frame, (w - 120, 30), 9, RED, -1, cv2.LINE_AA)
    mins, secs = divmod(int(elapsed), 60)
    _text(frame, f"REC {mins}:{secs:02d}", (w - 104, 36), 0.55, WHITE, 2)


def draw_landmarks(frame: np.ndarray, hands: list[Hand]) -> None:
    for hand in hands:
        pts = hand.points[:, :2].astype(np.int32)
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (0, 255, 0), 2, cv2.LINE_AA)
        for i, p in enumerate(pts):
            r = 6 if i in FINGERTIPS else 4
            cv2.circle(frame, tuple(p), r, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(p), r, WHITE, 1, cv2.LINE_AA)
        wx, wy = pts[0]
        _text(frame, f"{hand.handedness} {hand.score:.2f}", (int(wx) - 30, int(wy) + 24), 0.5, (0, 255, 0), 2)


def draw_debug_text(frame: np.ndarray, lines: list[str]) -> None:
    if not lines:
        return
    h = frame.shape[0]
    line_h = 20
    y0 = h - 12 - line_h * len(lines)
    width = max(_width(l, 0.5, 1) for l in lines) + 12
    _panel(frame, 10, y0 - 16, width, line_h * len(lines) + 16)
    for i, line in enumerate(lines):
        _text(frame, line, (20, y0 + i * line_h), 0.5, WHITE)


def draw_prompt(frame: np.ndarray, text: str) -> None:
    """The power's "what to do next" line, centered at the top."""
    (_, th), _ = cv2.getTextSize(text, FONT, 0.65, 2)
    tw = _width(text, 0.65, 2)
    x, y = (frame.shape[1] - tw) // 2, 38
    _panel(frame, x - 14, y - th - 12, tw + 28, th + 24)
    _text(frame, text, (x, y), 0.65, ACCENT, 2)


def draw_toast(frame: np.ndarray, text: str) -> None:
    """A short message at the top right, under the recording indicator.

    Top of the screen has three zones that never overlap: menu (left), the
    power's prompt (center), messages + REC (right).
    """
    (_, th), _ = cv2.getTextSize(text, FONT, 0.55, 1)
    tw = _width(text, 0.55, 1)
    w = frame.shape[1]
    x, y = w - 24 - tw, 78
    _panel(frame, x - 12, y - th - 10, tw + 24, th + 20)
    _text(frame, text, (x, y), 0.55, WHITE, 1)
