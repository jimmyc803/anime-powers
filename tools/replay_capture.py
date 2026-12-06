"""Replay a debug-capture session offline: run a power over the clean camera
frames and the hand positions that were logged live.

    python main.py --capture          # record a session (press c to stop)
    python tools/replay_capture.py --power 1
    python tools/replay_capture.py --power 2 --capture-dir debug --out previews/replay

Hands are logged ~10x a second and clean frames ~2x a second. Every logged
sample advances the power (so holds and timers behave as they did live); a
picture is drawn for each sample that has a clean frame. Output: a contact sheet
and an mp4 (at 2 fps, it's a flip-book, not a smooth video).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from powers import POWERS  # noqa: E402
from utils.tracker import Hand  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--power", type=int, default=1, help="menu number of the power to replay")
    ap.add_argument("--capture-dir", type=Path, default=ROOT / "debug")
    ap.add_argument("--out", type=Path, default=ROOT / "previews" / "replay")
    ap.add_argument("--max-frames", type=int, default=48, help="frames on the contact sheet")
    args = ap.parse_args()

    log_path = args.capture_dir / "log.jsonl"
    if not log_path.exists():
        sys.exit(f"No capture log at {log_path}. Run: python main.py --capture")
    samples = [json.loads(line) for line in open(log_path) if line.startswith('{"t"')]
    framed = [s for s in samples if "frame" in s and (args.capture_dir / "raw" / s["frame"]).exists()]
    if not framed:
        sys.exit("This capture has no clean frames (they're saved by captures made after this tool was added).")
    samples = samples[samples.index(framed[0]):]

    cls = POWERS[args.power - 1]
    try:
        power = cls(seed=1)
    except TypeError:
        power = cls()
    args.out.mkdir(parents=True, exist_ok=True)
    writer = None
    tiles = []
    image = None
    for s in samples:
        has_raw = "frame" in s and (args.capture_dir / "raw" / s["frame"]).exists()
        if has_raw:
            w, h = s.get("size", [1280, 720])
            image = cv2.resize(cv2.imread(str(args.capture_dir / "raw" / s["frame"])), (w, h))
        if image is None:
            continue
        hands = [Hand(np.array(hd["pts"], np.float32), hd["label"], hd["score"]) for hd in s["hands"]]
        frame = image.copy()
        power.update(hands, frame, s["t"])
        if not has_raw:
            continue
        power.draw(frame)
        cv2.putText(frame, f'{s["wall"]}  {s["frame"]}', (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 255), 2, cv2.LINE_AA)
        if writer is None:
            writer = cv2.VideoWriter(str(args.out / "replay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 2,
                                     (frame.shape[1], frame.shape[0]))
        writer.write(frame)
        if len(tiles) < args.max_frames:
            tiles.append(cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA))
    if writer is not None:
        writer.release()
    if hasattr(power, "close"):
        power.close()
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(args.out / "replay_sheet.jpg"), sheet)
    print(f"replayed {len(framed)} frames -> {args.out / 'replay_sheet.jpg'}, {args.out / 'replay.mp4'}")


if __name__ == "__main__":
    main()
