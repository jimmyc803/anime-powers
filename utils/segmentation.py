"""Person cut-out (and a skin mask for the hands) with MediaPipe's ImageSegmenter.

Model: selfie_multiclass_256x256. For every pixel it gives the probability of six
classes: background, hair, body skin, face skin, clothes, other. We use:

    person = 1 - background     (the clone is cut out with this)
    skin   = body skin          (hands and arms: what goes *in front of* the ball)

Why this model and not the small "selfie segmenter": on a real room the small one
counted a wooden beam behind the user as part of the person, so the clone came with
a mirrored slice of the beam through its face. The multiclass model is clean, and its
body-skin class outlines the hand exactly.

It is slower (~15 ms vs ~1 ms) but MediaPipe releases Python's lock while it runs, so
`submit()` starts it on a worker thread and the hand tracker runs at the same time.
`collect()` picks the result up (or just runs it right there if nothing was submitted,
e.g. in tests and offline tools).

Clean-up on the person mask:
1. Contrast stretch: above ~0.75 is solid person, below ~0.25 solid background.
2. Keep only the main person (largest blob): a friend walking through the frame
   doesn't get cloned.
3. Edge refinement with a guided filter (snaps the edge to hair and shoulders), at
   quarter resolution because it's the slow part.
4. A little temporal smoothing so edges don't shimmer.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODELS = Path(__file__).resolve().parent.parent / "models"
DEFAULT_MODEL = MODELS / "selfie_multiclass_256x256.tflite"
FALLBACK_MODEL = MODELS / "selfie_segmenter_landscape.tflite"  # person only, no skin class

BACKGROUND, HAIR, BODY_SKIN, FACE_SKIN, CLOTHES, OTHER = range(6)


def _largest_blob(m: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Zero out everything but the biggest connected region (soft edges kept)."""
    binary = (m > threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 2:  # background + at most one blob: nothing to remove
        return m
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    # Grow the kept blob a little so its soft edge (below the threshold) survives.
    region = cv2.dilate((labels == keep).astype(np.uint8), np.ones((9, 9), np.uint8))
    return m * region


class PersonSegmenter:
    def __init__(
        self,
        model_path: Path | None = None,
        work_width: int = 640,
        smoothing: float = 0.75,
        refine: bool = True,
        main_person_only: bool = True,
    ) -> None:
        if model_path is None:
            model_path = DEFAULT_MODEL if DEFAULT_MODEL.exists() else FALLBACK_MODEL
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
        self.main_person_only = main_person_only
        self._prev: np.ndarray | None = None
        self._last_ts = -1
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="segmenter")
        self._pending: tuple[int, Future, np.ndarray] | None = None  # (frame id, job, small frame)
        self.mask: np.ndarray | None = None  # latest full-resolution person mask, float32 0..1
        self.skin: np.ndarray | None = None  # latest full-resolution hand/arm skin mask, or None

    # -- running the model ------------------------------------------------------
    def _run(self, small: np.ndarray, ts: int):
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        result = self._segmenter.segment_for_video(image, ts)
        sh, sw = small.shape[:2]
        masks = [m.numpy_view().reshape(sh, sw) for m in result.confidence_masks]
        if len(masks) >= 6:
            person = 1.0 - masks[BACKGROUND].astype(np.float32)
            skin = masks[BODY_SKIN].astype(np.float32).copy()
        else:
            person = masks[0].astype(np.float32).copy()
            skin = None
        return person, skin

    def _small(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        sw = min(self.work_width, w)
        sh = int(round(h * sw / w))
        return cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    def _next_ts(self, timestamp_ms: int) -> int:
        ts = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = ts
        return ts

    def submit(self, frame_bgr: np.ndarray, timestamp_ms: int) -> None:
        """Start segmenting this frame in the background (returns immediately)."""
        if self._pending is not None:
            self._pending[1].result()  # never run two at once (timestamps must increase)
        small = self._small(frame_bgr)
        self._pending = (id(frame_bgr), self._pool.submit(self._run, small, self._next_ts(timestamp_ms)), small)

    def collect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray:
        """The person mask for this frame: the submitted job's result if this frame
        was submitted, otherwise segment it now."""
        pending, self._pending = self._pending, None
        if pending is not None and pending[0] == id(frame_bgr):
            person, skin = pending[1].result()
            small = pending[2]
        else:
            if pending is not None:
                pending[1].result()
            small = self._small(frame_bgr)
            person, skin = self._run(small, self._next_ts(timestamp_ms))
        return self._finish(frame_bgr, small, person, skin)

    def segment(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray:
        """Return a float32 mask (same height/width as the frame), 1 = person."""
        return self.collect(frame_bgr, timestamp_ms)

    # -- clean-up ---------------------------------------------------------------
    def _finish(self, frame_bgr, small, person, skin) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        sh, sw = small.shape[:2]
        m = np.clip((person - 0.25) * 2.0, 0.0, 1.0)
        if self.main_person_only:
            m = _largest_blob(m)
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
        if skin is not None:
            # No temporal smoothing here: the hand must line up with *this* frame.
            skin = np.clip((skin - 0.3) * 2.5, 0.0, 1.0)
            self.skin = cv2.resize(skin, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            self.skin = None
        return self.mask

    def reset(self) -> None:
        self._prev = None
        self.mask = None
        self.skin = None

    def close(self) -> None:
        if self._pending is not None:
            self._pending[1].result()
            self._pending = None
        self._pool.shutdown(wait=True)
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
