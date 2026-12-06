"""Person cut-out with MediaPipe's selfie segmenter (Tasks API, ImageSegmenter).

The model outputs, for every pixel, the probability that it belongs to a person.
Raw, that mask is soft and a bit noisy: hair and fingers flicker, and a sweatshirt
logo can read as half-background. Three cheap fixes:

1. Contrast stretch: anything above ~0.75 becomes solid person, below ~0.25 solid background.
2. Edge refinement with a guided filter: snaps the mask edge to real edges in the
   image (hair, shoulders). Runs at quarter resolution because it's the slow part.
3. Temporal smoothing: blend each new mask with the previous one so edges don't shimmer.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "selfie_segmenter_landscape.tflite"


class PersonSegmenter:
    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL,
        work_width: int = 640,
        smoothing: float = 0.55,
        refine: bool = True,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Segmentation model not found at {model_path}.\n"
                "Run:  python scripts/download_models.py"
            )
        options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._segmenter = vision.ImageSegmenter.create_from_options(options)
        self.work_width = work_width
        self.smoothing = smoothing  # weight of the new mask (1 = no smoothing)
        self.refine = refine
        self._prev: np.ndarray | None = None
        self._last_ts = -1
        self.mask: np.ndarray | None = None  # latest full-resolution mask, float32 0..1

    def segment(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray:
        """Return a float32 mask (same height/width as the frame), 1 = person."""
        h, w = frame_bgr.shape[:2]
        sw = min(self.work_width, w)
        sh = int(round(h * sw / w))
        small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        ts = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = ts
        result = self._segmenter.segment_for_video(image, ts)
        m = result.confidence_masks[0].numpy_view().reshape(sh, sw).astype(np.float32)

        m = np.clip((m - 0.25) * 2.0, 0.0, 1.0)
        if self.refine:
            qw, qh = sw // 2, sh // 2
            guide = cv2.resize(small, (qw, qh), interpolation=cv2.INTER_AREA)
            mq = cv2.resize(m, (qw, qh), interpolation=cv2.INTER_AREA)
            mq = cv2.ximgproc.guidedFilter(guide=guide, src=mq, radius=4, eps=2e-3)
            m = cv2.resize(np.clip(mq, 0, 1), (sw, sh), interpolation=cv2.INTER_LINEAR)
        if self._prev is not None and self._prev.shape == m.shape:
            m = self.smoothing * m + (1 - self.smoothing) * self._prev
        self._prev = m
        self.mask = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        return self.mask

    def reset(self) -> None:
        self._prev = None
        self.mask = None

    def close(self) -> None:
        self._segmenter.close()


def person_extent(mask: np.ndarray, core: float = 0.35) -> tuple[float, float, float] | None:
    """(center_x, left_x, right_x) of the person's body, in pixels, or None if no one.

    Uses columns where the mask covers at least `core` of the tallest column, so
    an outstretched arm doesn't count as body width.
    """
    cols = mask.sum(axis=0)
    peak = float(cols.max())
    if peak < mask.shape[0] * 0.08:  # less than 8 % of a column is person: nobody there
        return None
    body = np.nonzero(cols >= core * peak)[0]
    xs = np.arange(mask.shape[1], dtype=np.float64)
    center = float((cols * xs).sum() / max(1e-6, cols.sum()))
    return center, float(body[0]), float(body[-1])
