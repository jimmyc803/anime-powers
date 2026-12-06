# anime-powers

Real-time anime power effects on your webcam, triggered by hand gestures.
Python + OpenCV + MediaPipe (Tasks API). Every visual is generated in code:
no images, clips, logos or sounds from any show.

![demo](docs/demo.gif)
<!-- Placeholder: record a clip with `r`, then make the GIF with the ffmpeg command under "Making the demo GIF". -->

| Power | Trigger |
|---|---|
| **1 Rasengan** | Open palm toward the camera, hold ~0.5 s. Close your hand to release. Works with both hands. |

## Setup (one command)

Needs Python 3.11 or 3.12 (MediaPipe has no wheels for older versions) and a webcam.

```bash
./setup.sh
```

This creates `.venv`, installs the requirements and downloads the hand-tracking
model (`models/hand_landmarker.task`, ~8 MB).

<details><summary>Windows, or doing it by hand</summary>

```bash
python3.12 -m venv .venv          # Windows: py -3.12 -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python scripts/download_models.py
```
</details>

## Run

```bash
source .venv/bin/activate
python main.py
```

On macOS the first run asks for camera permission for your terminal app. If you
click "Don't Allow" (or nothing shows up), see Troubleshooting.

| Key | Action |
|---|---|
| `1`-`9` | Switch power (live) |
| `d` | Debug overlay: the 21 hand landmarks MediaPipe sees, finger states, hold progress, fps |
| `r` | Start/stop recording to `recordings/anime-powers_<date>_<time>.mp4` |
| `q` / `Esc` | Quit |

Recordings contain the effect only. The menu and debug overlay are drawn after
the frame is saved, so clips are ready to drop into an editor.

## How it works

```
webcam frame -> mirror -> HandLandmarker (21 points per hand)
             -> gestures (open palm? palm facing camera?) -> hold timer
             -> power.update() -> power.draw() -> record -> HUD -> window
```

- **Hand tracking** (`utils/tracker.py`): MediaPipe `HandLandmarker` in VIDEO
  mode. It runs synchronously and tracks hands from frame to frame, ~5 ms per
  frame on an M-series Mac. Landmarks are converted to pixel coordinates once,
  so powers never deal with normalized 0..1 values.
- **Gestures** (`utils/gestures.py`): a finger counts as extended when its tip is
  farther from the wrist than its middle joint. "Palm facing the camera" is the
  sign of a cross product between wrist→index-knuckle and wrist→pinky-knuckle,
  combined with handedness. Both use distance *ratios*, so they work at any
  distance from the camera.
- **Hold timer** (`HoldTrigger`): the gesture must hold for 0.5 s to turn on,
  and has to be gone for 0.15 s to turn off. One missed detection frame can't
  make the effect flicker.
- **Smoothing** (`utils/smoothing.py`): a One Euro filter on the palm position
  and size. It smooths heavily while your hand is still and very little while
  it moves fast, so there's no jitter and no lag.
- **Glow** (`utils/glow.py`): effects are drawn bright on a black layer, blurred
  (bloom), then *added* onto the frame. The blur runs only on a box around the
  effect, at half resolution.

## Project layout

```
main.py                 webcam loop, menu, keys
powers/__init__.py      POWERS registry (menu order = number keys)
powers/base.py          Power base class
powers/rasengan.py      Rasengan
utils/tracker.py        HandLandmarker wrapper, Hand dataclass
utils/gestures.py       landmark indices, open palm, palm facing, HoldTrigger
utils/smoothing.py      One Euro filter, EMA
utils/glow.py           bloom, additive blit, easing curves
utils/hud.py            menu, debug overlay, recording indicator
utils/recorder.py       mp4 writer that keeps real-time speed
utils/synthetic.py      fake hand poses for tests and previews
tools/preview_power.py  render a power with fake hands: PNGs, mp4, timing
scripts/download_models.py
tests/                  pytest
```

## Developing without a webcam

```bash
python tools/preview_power.py            # previews/rasengan_sheet.png + per-frame timing
python tools/preview_power.py --video    # also previews/rasengan.mp4
python -m pytest -q
```

The preview plays a scripted timeline (no hand → open palm → fist) with fake
hands, so you can tune visuals and check speed. Rasengan's update+draw costs
~1–2 ms per frame on average and under 5 ms at the 95th percentile, even with
the hand close to the camera.

## Adding a new power

A power is one file with one class. The whole contract:

```python
class Power:
    name = "Menu name"
    hint = "How to trigger it (shown in debug mode)"
    def update(self, hands, frame, t=None): ...   # read hands, advance state
    def draw(self, frame): ...                    # paint onto frame in place
    def reset(self): ...                          # optional
    def debug_lines(self): ...                    # optional: text for the d overlay
    def draw_debug(self, frame): ...              # optional: extra debug drawing
```

`hands` is a list of 0–2 `Hand` objects. `hand.points` is a `(21, 3)` array of
pixel coordinates (index with the names in `utils/gestures.py`, e.g.
`hand.points[WRIST]`), and `hand.handedness` is `"Left"` or `"Right"`.

**Steps**

1. Create `powers/kamehameha.py` with a `Power` subclass.
2. Register it in `powers/__init__.py`:
   ```python
   from powers.kamehameha import Kamehameha
   POWERS = [Rasengan, Kamehameha]   # Kamehameha is now key 2
   ```
3. Work out the trigger with `d` on: watch the landmarks and the numbers.
4. Tune the visuals with `python tools/preview_power.py --power 2` (add a
   two-hand pose to `hands_at()` in that file for two-hand powers).

**Starter: Kamehameha** (two hands, wrists together, then a glowing charge
between the palms). It runs as-is; the beam is yours to add:

```python
# powers/kamehameha.py
import cv2
import numpy as np

from powers.base import Power
from utils.gestures import WRIST, HoldTrigger, distance, hand_size, palm_center
from utils.glow import blit_additive, bloom
from utils.smoothing import OneEuroFilter


class Kamehameha(Power):
    name = "Kamehameha"
    hint = "Kamehameha: bring both wrists together, palms open, hold ~0.5 s"

    def __init__(self):
        self.trigger = HoldTrigger(hold_s=0.5)
        self.center_filter = OneEuroFilter(min_cutoff=1.5, beta=0.02)
        self.center = None
        self.size = 0.0

    def update(self, hands, frame, t=None):
        t = self.now(t)
        together = False
        if len(hands) == 2:
            a, b = hands
            size = (hand_size(a) + hand_size(b)) / 2
            # "Wrists touching", measured relative to hand size so distance doesn't matter.
            together = distance(a.points[WRIST], b.points[WRIST]) < 0.8 * size
            if together:
                mid = (palm_center(a) + palm_center(b)) / 2
                self.center = self.center_filter(mid, t)
                self.size = size
        self.trigger.update(together, t)

    def draw(self, frame):
        if not self.trigger.active or self.center is None:
            return
        r = max(4, int(self.size * 0.8))
        layer = np.zeros((4 * r, 4 * r, 3), np.uint8)
        c = (2 * r, 2 * r)
        cv2.circle(layer, c, r, (255, 200, 80), -1, cv2.LINE_AA)       # BGR: light blue
        cv2.circle(layer, c, r // 2, (255, 255, 255), -1, cv2.LINE_AA)  # white core
        blit_additive(frame, bloom(layer, sigma=r * 0.3), tuple(self.center))

    def debug_lines(self):
        return [self.hint, f"hold {self.trigger.progress:.0%}  active={self.trigger.active}"]
```

Ideas for the beam: when both hands push forward (hand size grows quickly, or
`hand.points[:, 2]` z values drop), fire a beam toward the screen edge, drawn as
a thick bloomed line with a wobbling width, and copy Rasengan's `_Particles`
class for sparks. Copy Rasengan's IDLE/CHARGING/ACTIVE/FADING `level` pattern
for the charge-up and fade.

**Tips for Domain Expansion** (a full-screen effect):

- `draw(frame)` gets the whole frame, so you can tint it, darken it, or replace
  the background.
- To keep *yourself* in front of a generated background, add MediaPipe's selfie
  segmenter. Add this to `MODELS` in `scripts/download_models.py`:
  `"selfie_segmenter.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"`.
  Then run it with `mediapipe.tasks.python.vision.ImageSegmenter` (VIDEO mode,
  `output_confidence_masks=True`) and blend `frame * mask + background * (1 - mask)`.
  It is a second model per frame, so measure fps in debug mode.
- Pick a trigger the hand tracker can actually see, e.g. both hands up with
  specific fingers extended, held for 1 s. Crossed fingers are hard to detect.
  Build it from `read_palm(hand).fingers`.
- Expand the domain from the hands outward with a growing circle mask and ease
  it in (`utils/glow.py` has easing curves).

## Making the demo GIF

Record with `r`, then:

```bash
ffmpeg -i recordings/<your-clip>.mp4 \
  -vf "fps=15,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse" \
  -loop 0 docs/demo.gif
```

## Troubleshooting

- **"Could not read from camera"**: on macOS, System Settings → Privacy & Security
  → Camera → enable your terminal app (Terminal, iTerm, VS Code), then quit and
  reopen it. Close other apps using the camera. External webcam: `--camera 1`.
- **Rasengan never triggers**: press `d`. The bottom panel shows
  `fingers TIMRP` (T thumb, I index, M middle, R ring, P pinky; `.` = curled),
  `facing` and `open`. You need I, M, R and P shown, `facing` above `+0.15`,
  and a steady hand for half a second.
- **It triggers on the back of your hand, but not your palm**: the handedness
  labels are reversed for your setup. Run `python main.py --swap-handedness`.
- **Low fps**: check the fps in debug mode. Try `--width 960 --height 540`, and
  close other apps that use the camera or GPU.
- **`INFO:` / `W0000` lines when it starts**: normal MediaPipe log output.
