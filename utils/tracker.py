"""Hand tracking with the MediaPipe Tasks HandLandmarker.

MediaPipe returns 21 landmarks per hand in *normalized* coordinates (0..1 of the
image width/height). We convert them to pixel coordinates once, here, so every
power can work in plain pixels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

# MediaPipe's older docs say handedness assumes a mirrored (selfie) image. The
# Tasks HandLandmarker does the opposite: on our mirrored frames it reports the
# other hand. Measured on 24 hand-labelled real frames (2026-12-06): with the
# labels taken as-is, 0/12 palms and 0/12 backs were classified correctly; with
# them swapped, 12/12 and 12/12. So we swap by default.
LABELS_INVERTED_ON_MIRRORED_INPUT = True


def person_hand_label(mediapipe_label: str, user_swap: bool = False) -> str:
    """Turn MediaPipe's label into the person's actual hand ("Left"/"Right")."""
    swap = LABELS_INVERTED_ON_MIRRORED_INPUT != user_swap
    if not swap:
        return mediapipe_label
    return "Left" if mediapipe_label == "Right" else "Right"


@dataclass
class Hand:
    """One detected hand.

    points:     (21, 3) float32 array. x, y are pixels in the (mirrored) frame;
                z is depth relative to the wrist, in roughly the same pixel scale
                (smaller = closer to the camera).
    handedness: "Left" or "Right", meaning the person's actual hand.
    score:      MediaPipe's confidence in the handedness label (0..1).
    """

    points: np.ndarray
    handedness: str
    score: float

    def xy(self, index: int) -> np.ndarray:
        """Pixel (x, y) of one landmark as a float array."""
        return self.points[index, :2]


class HandTracker:
    """Thin wrapper around HandLandmarker in VIDEO mode.

    VIDEO mode is synchronous: we pass a frame and get landmarks straight back.
    It also uses the previous frame's result to track hands cheaply instead of
    re-detecting from scratch, which is what keeps it fast. It requires strictly
    increasing timestamps, which we guarantee below.
    """

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL,
        num_hands: int = 2,
        detect_width: int = 640,
        swap_handedness: bool = False,
        min_hand_size: float = 40.0,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Hand model not found at {model_path}.\n"
                "Run:  python scripts/download_models.py"
            )
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            # 0.5 (the default) let phantom hands through, e.g. on a chin or a shirt fold.
            min_hand_detection_confidence=0.65,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1
        # The model works on a ~224px crop internally, so feeding it a 640px-wide
        # copy instead of full 720p loses nothing and saves conversion time.
        self.detect_width = detect_width
        # Extra user override on top of LABELS_INVERTED_ON_MIRRORED_INPUT, in case a
        # different MediaPipe version or camera flips it back (--swap-handedness).
        self.swap_handedness = swap_handedness
        # Wrist-to-middle-knuckle under this many pixels is almost always a false detection.
        self.min_hand_size = min_hand_size

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[Hand]:
        h, w = frame_bgr.shape[:2]
        small = frame_bgr
        if w > self.detect_width:
            scale = self.detect_width / w
            small = cv2.resize(frame_bgr, (self.detect_width, int(h * scale)), interpolation=cv2.INTER_AREA)
        # OpenCV frames are BGR; MediaPipe expects RGB.
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)

        hands: list[Hand] = []
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            pts = np.array([(lm.x * w, lm.y * h, lm.z * w) for lm in landmarks], dtype=np.float32)
            if np.hypot(*(pts[9, :2] - pts[0, :2])) < self.min_hand_size:
                continue
            label = person_hand_label(handedness[0].category_name, self.swap_handedness)
            hands.append(Hand(points=pts, handedness=label, score=handedness[0].score))
        return hands

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
