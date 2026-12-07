"""Preview a power without a webcam: scripted fake hands, saved frames, timing.

    python tools/preview_power.py                 # Rasengan, PNG contact sheet + timing
    python tools/preview_power.py --video         # also write previews/<power>.mp4
    python tools/preview_power.py --power 1 --size 220

The script plays a fixed timeline: no hand -> open palm (trigger, charge, active,
drifting around) -> fist (fade). Useful for tuning visuals and checking speed
when you change a power.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from powers import POWERS  # noqa: E402
from utils.recorder import Recorder  # noqa: E402
from utils.synthetic import FIST, OPEN_PALM, make_hand  # noqa: E402

FPS = 30
W, H = 1280, 720


def background() -> np.ndarray:
    """A dim, slightly noisy 'room' so additive glow looks like it would on camera."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = 55 + 35 * (1 - yy / H) + 10 * np.sin(xx / 90)
    img = np.stack([base * 0.9, base * 0.85, base * 0.8], axis=-1)
    img += np.random.default_rng(1).normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def hands_at(t: float, size: float):
    """Scripted timeline. Returns (hands, label)."""
    cx = W * 0.5 + 120 * math.sin(t * 1.3)
    cy = H * 0.55 + 50 * math.sin(t * 2.1)
    if t < 0.3:
        return [], "no hand"
    if t < 3.2:
        return [make_hand(OPEN_PALM, (cx, cy), size, angle_deg=8 * math.sin(t), tilt_up_deg=60)], "palm up"
    if t < 4.2:
        return [make_hand(FIST, (cx, cy), size)], "fist"
    return [], "no hand"


def make_power(cls):
    try:
        return cls(seed=7)  # repeatable randomness, if the power supports it
    except TypeError:
        return cls()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--power", type=int, default=1, help="menu number of the power (default 1)")
    ap.add_argument("--size", type=float, default=140, help="hand size in px (wrist to middle knuckle)")
    ap.add_argument("--video", action="store_true", help="also write an mp4 of the timeline")
    ap.add_argument("--out", type=Path, default=ROOT / "previews")
    args = ap.parse_args()

    cls = POWERS[args.power - 1]
    power = make_power(cls)
    args.out.mkdir(parents=True, exist_ok=True)
    bg = background()
    snapshot_times = [0.55, 0.85, 1.05, 1.25, 1.6, 2.4, 3.25, 3.45]
    snapshot_frames = {round(s * FPS) for s in snapshot_times}
    snaps: list[np.ndarray] = []
    timings: list[float] = []

    recorder = Recorder(out_dir=args.out, fps=FPS) if args.video else None
    if recorder:
        recorder.start((W, H), 0.0)

    for i in range(int(4.8 * FPS)):
        t = i / FPS
        hands, label = hands_at(t, args.size)
        frame = bg.copy()
        t0 = time.perf_counter()
        power.update(hands, frame, t)
        power.draw(frame)
        timings.append((time.perf_counter() - t0) * 1000)
        if recorder:
            recorder.write(frame, t)
        if i in snapshot_frames:
            snap = frame.copy()
            cv2.putText(snap, f"t={t:.2f}s  {label}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (255, 255, 255), 2, cv2.LINE_AA)
            snaps.append(snap)

    name = cls.name.lower().replace(" ", "_")
    if recorder:
        final = args.out / f"{name}.mp4"
        recorder.stop().replace(final)
        print(f"video:  {final}")

    # Contact sheet: 4 columns, each snapshot at half size.
    tiles = [cv2.resize(s, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for s in snaps]
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]
    sheet_path = args.out / f"{name}_sheet.png"
    cv2.imwrite(str(sheet_path), np.vstack(rows))
    cv2.imwrite(str(args.out / f"{name}_active.png"), snaps[min(5, len(snaps) - 1)])

    ms = np.array(timings[5:])  # skip warm-up frames (sprite cache fill)
    print(f"sheet:  {sheet_path}")
    print(f"update+draw per frame: mean {ms.mean():.2f} ms, p95 {np.percentile(ms, 95):.2f} ms, "
          f"max {ms.max():.2f} ms  (budget at 30 fps: 33 ms total, incl. ~10-15 ms hand tracking)")


if __name__ == "__main__":
    main()
