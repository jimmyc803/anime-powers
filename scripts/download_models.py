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

# name -> URL. A .task file is a zip bundle holding the model weights and metadata.
MODELS = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
    ),
}


def download(name: str, url: str) -> None:
    dest = MODELS_DIR / name
    if dest.exists() and zipfile.is_zipfile(dest):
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

    if not zipfile.is_zipfile(tmp):
        tmp.unlink(missing_ok=True)
        sys.exit(f"[fail] {name}: download is not a valid .task bundle")
    tmp.replace(dest)
    print(f"[ok]   saved {dest.relative_to(MODELS_DIR.parent)}")


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    for name, url in MODELS.items():
        download(name, url)


if __name__ == "__main__":
    main()
