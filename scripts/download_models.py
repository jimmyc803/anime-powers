"""Download the MediaPipe model files anime-powers needs into models/.

Run:  python scripts/download_models.py
Safe to re-run: files that already exist are skipped.
"""

from __future__ import annotations

import sys
import urllib.request
import zipfile
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# name -> URL.
MODELS = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
    ),
    # Person cut-out for the Shadow Clone + hand outline for layering the hand over
    # the ball. Multiclass (hair / skin / clothes...) is much cleaner on real rooms.
    "selfie_multiclass_256x256.tflite": (
        "https://storage.googleapis.com/mediapipe-models/"
        "image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
    ),
    # Small, fast fallback (person only, no skin class), used if the one above is missing.
    "selfie_segmenter_landscape.tflite": (
        "https://storage.googleapis.com/mediapipe-models/"
        "image_segmenter/selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite"
    ),
}


def _valid(path: Path, kind: str) -> bool:
    """A .task file is a zip bundle; a .tflite is a flatbuffer with a TFL3 tag.
    `kind` is the final file's extension (the download goes to a .part file first)."""
    if kind == ".task":
        return zipfile.is_zipfile(path)
    with open(path, "rb") as f:
        head = f.read(8)
    return len(head) == 8 and head[4:8] == b"TFL3"


def download(name: str, url: str) -> None:
    dest = MODELS_DIR / name
    if dest.exists() and _valid(dest, dest.suffix):
        print(f"[ok]   {name} already present")
        return

    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[get]  {name}  <-  {url}")
    with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        done, shown = 0, -1
        while chunk := resp.read(1 << 16):
            f.write(chunk)
            done += len(chunk)
            pct = int(100 * done / total) if total else 0
            if total and pct // 10 != shown:
                shown = pct // 10
                print(f"       {pct:3d}% of {total / 1e6:.1f} MB")

    if not _valid(tmp, dest.suffix):
        tmp.unlink(missing_ok=True)
        sys.exit(f"[fail] {name}: the download is damaged or incomplete. Check your internet "
                 "connection and run setup again.")
    tmp.replace(dest)
    print(f"[ok]   saved {dest.relative_to(MODELS_DIR.parent)}")


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    for name, url in MODELS.items():
        download(name, url)


if __name__ == "__main__":
    main()
