"""The Shadow Clone: a second you, composited next to you.

How it works, every frame:
1. The clean camera frame, the person mask and the hand landmarks go into a short
   history buffer.
2. The clone is a frame from ~0.25 s ago, cut out with its mask and moved beside you.
   - "mirror" mode reflects it across a vertical line next to you, so the clone
     faces you, and when you reach toward it, it reaches back.
   - "copy" mode just slides it sideways (same orientation, text on clothes reads
     the same way on both of you).
3. The live you is kept in front: the clone only shows where you are not.

Because it is built from your own recent frames, the clone matches your
lighting and moves like you, just a beat late, like a second person copying you.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from utils.segmentation import person_extent
from utils.tracker import Hand


@dataclass
class _Snapshot:
    t: float
    frame: np.ndarray
    mask: np.ndarray  # uint8, 255 = person
    hands: list[Hand]


class CloneCompositor:
    def __init__(self, delay_s: float = 0.25, mode: str = "mirror", spacing: float = 1.0) -> None:
        if mode not in ("mirror", "copy"):
            raise ValueError("mode must be 'mirror' or 'copy'")
        self.delay_s = delay_s
        self.mode = mode
        self.spacing = spacing  # 1.0 = shoulders roughly touching; bigger = further apart
        self._history: deque[_Snapshot] = deque(maxlen=45)
        self.matrix: np.ndarray | None = None  # 2x3 affine: live coords -> clone coords
        self.mirror_x: float | None = None     # mirror mode: x of the mirror line
        self.side = 1                          # +1 clone to your right on screen, -1 left
        self.bbox: tuple[int, int, int, int] | None = None  # clone's on-screen box (x0, y0, x1, y1)

    # -- history --------------------------------------------------------------
    def push(self, t: float, frame: np.ndarray, mask: np.ndarray, hands: list[Hand]) -> None:
        mask8 = (np.clip(mask, 0, 1) * 255).astype(np.uint8)
        self._history.append(_Snapshot(t, frame.copy(), mask8, [Hand(h.points.copy(), h.handedness, h.score) for h in hands]))

    def _delayed(self, t: float) -> _Snapshot | None:
        if not self._history:
            return None
        target = t - self.delay_s
        best = self._history[0]
        for snap in self._history:
            if snap.t <= target:
                best = snap
            else:
                break
        return best

    def clear(self) -> None:
        self._history.clear()
        self.matrix = None
        self.mirror_x = None
        self.bbox = None

    # -- placement ------------------------------------------------------------
    def place(self, mask: np.ndarray, side: int | None = None) -> bool:
        """Decide where the clone stands, from where you are now. Returns False if
        nobody is in frame. Call once when the clone appears; it then stays put
        (it still moves with you, mirrored, but its spot doesn't drift)."""
        ext = person_extent(mask)
        if ext is None:
            return False
        h, w = mask.shape[:2]
        cx, left, right = ext
        width = max(right - left, 0.18 * w)
        if side is None:  # the side with more empty space
            side = 1 if (w - right) >= left else -1
        self.side = side
        offset = width * 0.95 * self.spacing  # center-to-center distance
        # Keep the clone's center on screen.
        clone_cx = float(np.clip(cx + side * offset, 0.08 * w, 0.92 * w))
        if self.mode == "mirror":
            self.mirror_x = (cx + clone_cx) / 2
            self.matrix = np.float32([[-1, 0, 2 * self.mirror_x], [0, 1, 0]])
        else:
            self.mirror_x = None
            self.matrix = np.float32([[1, 0, clone_cx - cx], [0, 1, 0]])
        return True

    @property
    def placed(self) -> bool:
        return self.matrix is not None

    def transform_points(self, pts: np.ndarray) -> np.ndarray:
        out = pts.copy()
        m = self.matrix
        out[:, 0] = m[0, 0] * pts[:, 0] + m[0, 2]
        return out

    def clone_hands(self, t: float) -> list[Hand]:
        """The clone's hands right now (your delayed hands, moved like the clone)."""
        snap = self._delayed(t)
        if snap is None or self.matrix is None:
            return []
        hands = []
        for h in snap.hands:
            label = h.handedness
            if self.mode == "mirror":  # a mirror turns a right hand into a left hand
                label = "Left" if label == "Right" else "Right"
            hands.append(Hand(self.transform_points(h.points), label, h.score))
        return hands

    # -- drawing --------------------------------------------------------------
    def compose(self, frame: np.ndarray, live_mask: np.ndarray, t: float, visibility: float = 1.0) -> None:
        """Paint the clone into `frame` (in place), behind the live you."""
        self.bbox = None
        if visibility <= 0.003 or self.matrix is None:
            return
        snap = self._delayed(t)
        if snap is None:
            return
        h, w = frame.shape[:2]
        cmask = cv2.warpAffine(snap.mask, self.matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=0).astype(np.float32) / 255.0
        alpha = cmask * (1.0 - live_mask)
        if visibility < 0.999:
            alpha *= visibility
        box = cv2.boundingRect((alpha > 0.02).astype(np.uint8))
        x, y, bw, bh = box
        if bw == 0 or bh == 0:
            return
        x0, y0, x1, y1 = x, y, x + bw, y + bh
        self.bbox = (x0, y0, x1, y1)
        # Warp only the strip of the old frame we need: the clone box mapped back.
        clone = cv2.warpAffine(snap.frame, self.matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        a = alpha[y0:y1, x0:x1, None]
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        frame[y0:y1, x0:x1] = (roi * (1.0 - a) + clone[y0:y1, x0:x1].astype(np.float32) * a).astype(np.uint8)

    def clone_extent_box(self, live_mask: np.ndarray) -> tuple[int, int, int, int] | None:
        """Where the clone will stand, even before it's visible (for the smoke)."""
        if self.matrix is None:
            return None
        h, w = live_mask.shape[:2]
        cm = cv2.warpAffine(live_mask, self.matrix, (w, h), borderValue=0)
        x, y, bw, bh = cv2.boundingRect((cm > 0.3).astype(np.uint8))
        if bw == 0:
            return None
        return x, y, x + bw, y + bh
