# Developing anime-powers

Notes for changing the code or adding powers. To just use the app, see the
[README](../README.md).

Run the tests with `python -m pytest -q` (after `source .venv/bin/activate`).

## How the clone works

It's you, from a quarter of a second ago. MediaPipe's
multiclass selfie segmenter cuts you out of each frame (`utils/segmentation.py`;
only the largest person is kept, so someone else in the room isn't cloned), and the
clone is that cut-out from a short frame history, pasted beside you
(`utils/clone.py`). By default it's **mirrored** across a line next to you, so
it faces you, and when you reach toward it, it reaches back: your hands meet
at the ball. The real you is always drawn in front of the clone and its smoke.
`--clone-mode copy` slides the clone sideways without mirroring instead.

## Command-line options

| Option | What it does |
|---|---|
| `--power 2` | Start on a power (menu number) |
| `--camera 1` | Use another camera (default 0) |
| `--width 960 --height 540` | Camera resolution (default 1280x720) |
| `--capture` | Start with debug capture on (frames + log saved to `debug/`) |
| `--clone-mode copy` | Slide the clone sideways instead of mirroring it |
| `--vision` | Start with the vision overlay on (skeleton + live readout, recorded; `v` toggles) |
| `--record-true-orientation` | Save recordings un-mirrored (default: mirrored, like the preview) |
| `--mute` | Start with the speakers muted (`m` toggles; recordings still get sound) |
| `--swap-handedness` | Flip Left/Right if the palm check is backwards on your setup |

Debug keys: `d` shows the 21 hand points MediaPipe sees, finger states, hold
progress and fps. `c` saves frames (with the debug overlay) and a log of what the
tracker sees to `debug/`. If the Shadow Clone seal doesn't register, the `d` panel
shows `sign: sword YY angle 90 gap 0.10`: both hands need `Y` (index + middle out,
ring + pinky curled), the angle needs to be 55–125°, and the gap small. If the
Rasengan never triggers, it shows `fingers TIMRP` (T thumb, I index, M middle,
R ring, P pinky; `.` = curled), `up` and `palm-up`: you need I, M, R and P shown,
`up` above `+0.50` (palm turned toward the ceiling; a palm that only faces the
camera reads about `0`), and a steady hand for half a second.

## How it works

```
webcam frame -> mirror -> HandLandmarker (21 points per hand)
             -> gestures (open palm? palm turned up?) -> hold timer
             -> power.update() -> power.draw() -> record -> HUD -> window
```

- **Hand tracking** (`utils/tracker.py`): MediaPipe `HandLandmarker` in VIDEO
  mode. It runs synchronously and tracks hands from frame to frame, ~5 ms per
  frame on an M-series Mac. Landmarks are converted to pixel coordinates once,
  so powers never deal with normalized 0..1 values.
- **Gestures** (`utils/gestures.py`): a finger counts as extended when its tip is
  farther from the wrist than its middle joint, measured in 3D (MediaPipe's depth
  estimate), so fingers pointing at the camera still count. "Palm showing" uses the
  3D direction out of the palm (cross product of wrist→index-knuckle and
  wrist→pinky-knuckle, signed by handedness): toward the camera or up both count
  as "showing". Rasengan also needs it turned up (`PALM_UP_THRESHOLD`), so a wave
  or a "stop" hand doesn't set it off.
  Both use *ratios* and directions, so they work at any distance from the camera.
- **Layering** (`utils/occlusion.py`): back to front, you → the ball → your hand.
  The hand's pixels are copied before the ball is drawn and pasted back through
  the segmenter's skin mask afterwards.
- **Hold timer** (`HoldTrigger`): the gesture must hold for 0.5 s to turn on,
  and has to be gone for 0.15 s to turn off. One missed detection frame can't
  make the effect flicker.
- **Smoothing** (`utils/smoothing.py`): a One Euro filter on the palm position
  and size. It smooths heavily while your hand is still and very little while
  it moves fast, so there's no jitter and no lag.
- **Sound** (`utils/sfx.py`, `utils/audio.py`): every effect is synthesized at
  startup from filtered noise and sine sweeps (no recordings). Powers call
  `self.sound.play(name, t)` for one-shots and `self.sound.loop(key, name, t, gain,
  rate)` every frame for held sounds (the Rasengan whir follows its charge level).
  The calls play live through `sounddevice`; while recording they're also logged,
  then mixed again offline against the video's clock and muxed in as AAC with the
  ffmpeg that `imageio-ffmpeg` ships, so the clip's sound is in sync even if the
  speakers lagged. Listen to a sound on its own with
  `python -c "from utils.sfx import build_bank; from utils.audio import write_wav; write_wav('poof.wav', build_bank()['poof'])"`.
- **Glow** (`utils/glow.py`): effects are drawn bright on a black layer, blurred
  (bloom), then *added* onto the frame. The blur runs only on a box around the
  effect, at half resolution.

## Project layout

```
main.py                 webcam loop, menu, keys
powers/__init__.py      POWERS registry (menu order = number keys)
powers/base.py          Power base class
powers/rasengan.py      Rasengan power + RasenganFX (the ball itself, reusable)
powers/shadow_clone.py  Shadow Clone Rasengan scene (state machine + timings)
utils/segmentation.py   person cut-out + hand/arm skin mask (MediaPipe multiclass selfie segmenter)
utils/occlusion.py      draw your hand in front of an effect
utils/clone.py          the clone: frame history, mirror placement, compositing
utils/smoke.py          smoke poof
utils/fx.py             focus lines, whiteout, streaks, shockwave, shake, energy streams
utils/capture.py        debug capture (c key)
utils/tracker.py        HandLandmarker wrapper, Hand dataclass
utils/gestures.py       landmark indices, open palm, palm facing, HoldTrigger
utils/smoothing.py      One Euro filter, EMA
utils/glow.py           bloom, additive blit, easing curves
utils/hud.py            menu, debug overlay, recording indicator (never recorded)
utils/vision_overlay.py v key: hand skeleton + live readout (recorded)
utils/recorder.py       mp4 writer that keeps real-time speed
utils/sfx.py            the sound effects, synthesized (whir, charge, poof, boom...)
utils/audio.py          plays them live; mixes them into recordings
sounds/                 your own sound files (git-ignored), see sounds/README.md
utils/synthetic.py      fake hand poses for tests and previews
tools/preview_power.py  render a power with fake hands: PNGs, mp4, timing
tools/preview_scene.py  render the Shadow Clone scene over a clip/photo of you
tools/replay_capture.py replay a debug-capture session (clean frames + logged hands) offline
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

The Shadow Clone scene needs a real person to clone, so its preview takes a
clip or photo of you (record one with `r`):

```bash
python tools/preview_scene.py --background recordings/<clip>.mp4 --video
```

To tune an effect on your *real* hands and room, record a session with
`python main.py --capture`, then replay it as often as you like:

```bash
python tools/replay_capture.py --power 1      # or --power 2
```

It runs the power over the clean frames and the hand positions that were logged
live (previews/replay/). Keys you pressed aren't replayed, only gestures.

The scene preview scripts the seal, the palm and the thrust, and writes
`previews/scene_sheet.png`, `previews/scene.mp4` and per-state timing. Measured
on an M-series MacBook: 4–11 ms per frame for most beats, ~23 ms (95th
percentile) during the shot, on top of ~5–10 ms of hand tracking. All timings
live in `TIMING` at the top of `powers/shadow_clone.py`.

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
    def on_key(self, key): ...                    # optional: keys main.py doesn't use; return True if handled
    def prompt(self): ...                         # optional: "what to do next" text (shown, not recorded)
    def readout(self): ...                        # optional: code-style lines for the v overlay (recorded)
    def close(self): ...                          # optional: release models when switching away
```

Sound: `self.sound.play("boom", t)` or, every frame, `self.sound.loop("my-key",
"rasengan_loop", t, gain, rate)`. Add new sounds to `build_bank()` in `utils/sfx.py`.

For a bigger, multi-step power, `powers/shadow_clone.py` is the model to copy:
a state machine with all timings in one `TIMING` dict, `RasenganFX` reused for
the ball, and the shared effects in `utils/fx.py` and `utils/smoke.py`.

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
- To keep *yourself* in front of a generated background, use
  `utils.segmentation.PersonSegmenter`: call `submit(frame, ms)` in your power's
  `prepare()` (it runs on another thread while the hands are tracked) and
  `collect(frame, ms)` in `update()`. That gives `.mask` (you) and `.skin` (hands
  and arms); blend `frame * mask + background * (1 - mask)`.
- To put a hand in front of something you drew, see `utils/occlusion.py`:
  `grab_hand()` before drawing, `restore_hand(..., skin=segmenter.skin)` after.
- Pick a trigger the hand tracker can actually see, e.g. both hands up with
  specific fingers extended, held for 1 s. Crossed fingers are hard to detect.
  Build it from `read_palm(hand).fingers`.
- Expand the domain from the hands outward with a growing circle mask and ease
  it in (`utils/glow.py` has easing curves).

## Making the demo GIF

Record with `r`, then pick the seconds you want (`-ss` start, `-t` length) and run:

```bash
ffmpeg -ss 4.3 -t 9 -i recordings/<your-clip>.mp4 \
  -vf "fps=15,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff:max_colors=200[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" \
  -loop 0 docs/demo.gif
```

Keep it under about 8 MB so GitHub shows it on the front page. Lower `fps` or the
width if it comes out bigger.
