"""Preview the Shadow Clone Rasengan scene without a webcam.

    python tools/preview_scene.py --background recordings/some-clip.mp4
    python tools/preview_scene.py --background photo_of_me.png --video

The background must show a person (the clone is cut out of it). A clip you
recorded with `r` works well; a still photo works too (the clone just won't move).
Hands are scripted: Shadow Clone seal -> palm toward the clone -> thrust. They
aren't drawn, but every effect follows them.

Writes previews/scene_sheet.png (key moments), optionally previews/scene.mp4,
and prints per-frame timing for each state.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from powers.shadow_clone import ShadowCloneRasengan  # noqa: E402
from utils.recorder import Recorder  # noqa: E402
from utils.synthetic import OPEN_PALM, make_hand, sign_hands  # noqa: E402

FPS = 30
W, H = 1280, 720
DURATION = 9.0


class Background:
    """Frames from an image (repeated) or a video (looped), resized to 1280x720."""

    def __init__(self, path: Path) -> None:
        self.still = None
        self.cap = None
        img = cv2.imread(str(path))
        if img is not None:
            self.still = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        else:
            self.cap = cv2.VideoCapture(str(path))
            if not self.cap.isOpened():
                sys.exit(f"Can't read {path} as an image or a video.")

    def next(self) -> np.ndarray:
        if self.still is not None:
            return self.still.copy()
        ok, frame = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        return cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)


def script(t: float, power: ShadowCloneRasengan, center_x: float):
    """Scripted hands for time t. Returns (hands, label)."""
    if t < 0.5:
        return [], "no hands"
    if t < 1.3:
        return sign_hands(center=(center_x, 470), size=85), "seal"
    if t < 2.0:
        return [], "hands down"
    # Palm held out toward the clone, near the mirror line.
    mx = power.clone.mirror_x if power.clone.mirror_x is not None else center_x
    side = power.clone.side
    px = mx - side * 40 + 25 * math.sin(t * 1.7)
    py = 500 + 12 * math.sin(t * 2.3)
    size = 95.0
    if t < 6.2:
        return [make_hand(OPEN_PALM, (px, py), size, angle_deg=-side * 25)], "palm"
    if t < 6.45:  # thrust: the hand grows fast as it's pushed at the camera
        k = (t - 6.2) / 0.25
        return [make_hand(OPEN_PALM, (px, py), size * (1 + 0.6 * k), angle_deg=-side * 25)], "thrust"
    return [], "after"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--background", type=Path, required=True, help="image or video showing a person")
    ap.add_argument("--video", action="store_true", help="also write previews/scene.mp4")
    ap.add_argument("--mode", choices=["mirror", "copy"], default="mirror")
    ap.add_argument("--out", type=Path, default=ROOT / "previews")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    bg = Background(args.background)
    power = ShadowCloneRasengan(seed=5, clone_mode=args.mode)
    recorder = Recorder(out_dir=args.out, fps=FPS) if args.video else None
    if recorder:
        recorder.start((W, H), 0.0)

    first = bg.next()
    mask = power.segmenter.segment(first, 0)
    cols = mask.sum(axis=0)
    center_x = float((cols * np.arange(W)).sum() / max(1.0, cols.sum()))

    timings: dict[str, list[float]] = defaultdict(list)
    snaps: list[tuple[str, np.ndarray]] = []
    seen_states: dict[str, int] = defaultdict(int)
    for i in range(int(DURATION * FPS)):
        t = i / FPS
        frame = first if i == 0 else bg.next()
        hands, label = script(t, power, center_x)
        t0 = time.perf_counter()
        power.update(hands, frame, t)
        power.draw(frame)
        timings[power.state].append((time.perf_counter() - t0) * 1000)
        if recorder:
            recorder.write(frame, t)
        # Snapshot a few moments of each state.
        n = seen_states[power.state]
        seen_states[power.state] += 1
        if n in (2, 9, 20) and len(snaps) < 20:
            snap = frame.copy()
            cv2.putText(snap, f"t={t:.2f}s {power.state} ({label})", (16, 34), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 255, 255), 2, cv2.LINE_AA)
            snaps.append((power.state, snap))

    if recorder:
        final = args.out / "scene.mp4"
        recorder.stop().replace(final)
        print(f"video: {final}")
    tiles = [cv2.resize(s, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for _, s in snaps]
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(args.out / "scene_sheet.png"), sheet)
    print(f"sheet: {args.out / 'scene_sheet.png'}")
    print("update+draw per frame by state (ms):   mean   p95    max   frames")
    for state, ms in timings.items():
        a = np.array(ms[1:] if len(ms) > 1 else ms)
        print(f"  {state:10s}                         {a.mean():6.1f} {np.percentile(a, 95):6.1f} {a.max():6.1f}  {len(ms):4d}")
    power.close()


if __name__ == "__main__":
    main()
