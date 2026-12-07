"""The "computer vision" look: hand skeleton + a live, code-style readout.

Toggled with the v key. Unlike the debug overlay (d), this one is part of the
picture: it shows in the preview *and* in recordings, so a clip can show the
tracking that drives the effect. The numbers are real (what the tracker and
the power see this frame), not decoration.

The readout sits in the middle 9:8 of the frame, just under the menu, so it
survives cropping the clip to the top half of a 9:16 reel.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from utils.gestures import palm_normal, read_palm
from utils.hud import HAND_CONNECTIONS
from utils.tracker import Hand

GREEN = (150, 255, 90)       # BGR: text
DOT = (120, 230, 40)         # BGR: landmark dots and hand labels
LINE = (255, 255, 255)
PANEL_TOP = 104              # below the menu (preview only), so they never overlap
CROP_ASPECT = 9 / 8          # top half of a 9:16 reel
MAX_LINES = 5                # taller and the panel reaches your head

# Monospace fonts, first one found wins (macOS, Windows, Linux).
MONO_FONTS = [
    "/System/Library/Fonts/SFNSMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "C:/Windows/Fonts/consola.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]


def mirror_hands(hands: list[Hand], width: int) -> list[Hand]:
    """The same hands in a horizontally flipped frame (for un-mirrored recordings)."""
    out = []
    for h in hands:
        p = h.points.copy()
        p[:, 0] = width - 1 - p[:, 0]
        out.append(Hand(points=p, handedness=h.handedness, score=h.score))
    return out


def describe_gesture(hand: Hand) -> str:
    r = read_palm(hand)
    if r.is_open:
        n = palm_normal(hand)
        return "open palm (up)" if -n[1] > -n[2] else "open palm (camera)"
    out = [name for name in ("index", "middle", "ring", "pinky") if r.fingers[name]]
    if not out:
        return "fist"
    if out == ["index", "middle"]:
        return "two fingers"
    if len(out) == 4:
        return "back of hand"
    return f"{len(out)} fingers"


def hand_lines(hands: list[Hand]) -> list[str]:
    lines = [f"> hands detected: {len(hands)}   landmarks: {21 * len(hands)}"]
    for h in sorted(hands, key=lambda h: h.handedness):
        lines.append(f"> {h.handedness.lower()}: {describe_gesture(h)}")
    return lines


class VisionOverlay:
    def __init__(self) -> None:
        self.on = False
        self._font = None
        self._font_px = 0

    def toggle(self) -> bool:
        self.on = not self.on
        return self.on

    def draw(self, frame: np.ndarray, hands: list[Hand], power_lines: list[str]) -> None:
        self.draw_skeleton(frame, hands)
        # Over the line budget, per-hand gesture lines go first; the power's own stay.
        first, *per_hand = hand_lines(hands)
        room = max(0, MAX_LINES - 1 - len(power_lines))
        self.draw_readout(frame, ([first] + per_hand[:room] + power_lines)[:MAX_LINES])

    @staticmethod
    def draw_skeleton(frame: np.ndarray, hands: list[Hand]) -> None:
        h = frame.shape[0]
        thick = max(1, round(h / 360))
        r = max(2, round(h / 180))
        for hand in hands:
            pts = [tuple(int(v) for v in p) for p in hand.points[:, :2]]
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, pts[a], pts[b], LINE, thick, cv2.LINE_AA)
            for p in pts:
                cv2.circle(frame, p, r, DOT, -1, cv2.LINE_AA)
            wx, wy = pts[0]
            label = f"{hand.handedness.upper()} {hand.score:.2f}"
            org = (wx - int(60 * h / 720), wy + int(34 * h / 720))
            cv2.putText(frame, label, org, cv2.FONT_HERSHEY_SIMPLEX, h / 1440, DOT, thick, cv2.LINE_AA)

    def _get_font(self, px: int):
        if self._font is not None and self._font_px == px:
            return self._font
        self._font_px = px
        self._font = False  # no Pillow or no font: fall back to OpenCV text
        try:
            from PIL import ImageFont
        except ImportError:
            return self._font
        for path in MONO_FONTS:
            if Path(path).exists():
                try:
                    self._font = ImageFont.truetype(path, px)
                    break
                except OSError:
                    continue
        else:
            self._font = ImageFont.load_default(px)
        return self._font

    def draw_readout(self, frame: np.ndarray, lines: list[str]) -> None:
        if not lines:
            return
        fh, fw = frame.shape[:2]
        px = max(12, round(fh * 0.026))
        line_h = int(px * 1.45)
        pad = int(px * 0.8)
        font = self._get_font(px)
        if font:
            text_w = max(font.getlength(line) for line in lines)
        else:
            text_w = max(cv2.getTextSize(line, cv2.FONT_HERSHEY_PLAIN, px / 13, 1)[0][0] for line in lines)
        crop_w = min(fw, int(fh * CROP_ASPECT))
        x0 = (fw - crop_w) // 2 + int(px * 0.9)
        y0 = PANEL_TOP if fh >= 480 else 8
        x1 = min(fw, x0 + int(text_w) + 2 * pad)
        y1 = min(fh, y0 + line_h * (len(lines) - 1) + px + 2 * pad)
        if x1 <= x0 or y1 <= y0:
            return
        roi = (frame[y0:y1, x0:x1].astype(np.float32) * 0.3).astype(np.uint8)  # dark see-through panel
        if font:
            from PIL import Image, ImageDraw

            img = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
            d = ImageDraw.Draw(img)
            for i, line in enumerate(lines):
                d.text((pad, pad + i * line_h), line, font=font, fill=GREEN[::-1])
            roi = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        else:
            for i, line in enumerate(lines):
                cv2.putText(roi, line, (pad, pad + px + i * line_h), cv2.FONT_HERSHEY_PLAIN, px / 13,
                            GREEN, 1, cv2.LINE_AA)
        frame[y0:y1, x0:x1] = roi
