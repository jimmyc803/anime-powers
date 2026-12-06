# Reel 01: Shadow Clone + Rasengan (plan, not built yet)

**Idea:** I make the Shadow Clone hand sign, and a copy of me pops up next to me
in a puff of smoke. The clone helps charge a Rasengan in my hand, then I shoot it
at the camera.

Everything is generated in code, as with the rest of the repo. The reference
clip stays on my machine as inspiration and is never added to the repo.

## Beats (~8–12 s reel)

| # | Beat | What you do | What the app does |
|---|---|---|---|
| 1 | Setup | Stand off-center, leaving room for the clone | Normal camera view |
| 2 | Sign | Shadow Clone sign: both hands, index + middle fingers crossed into a "+", held ~0.5 s | Small charge-up hint around the hands |
| 3 | Pop | (hold still) | White flash + smoke burst beside you; the clone appears inside it |
| 4 | Charge | Hold out your open palm | Ball forms in your palm, bigger and slower than the solo Rasengan; energy streams run from the clone's hands into the ball; wind rings and dust |
| 5 | Shoot | Thrust your palm at the camera | Ball flies toward the lens and grows to fill the frame; screen shake, white flash, shockwave, speed lines |
| 6 | Exit | (any) | Clone vanishes in smoke; frame settles |

## Building blocks

1. **Cutting you out of the frame** (new): MediaPipe's selfie segmenter
   (`ImageSegmenter`, its download URL is already in the README). It produces a
   "this pixel is a person" mask every frame. Smooth it over time and soften its
   edges so the clone's outline doesn't shimmer.
2. **The clone** (new): copy your cut-out, shift it sideways and paste it next
   to you, with the real you drawn in front where the two overlap. Three
   options for how it moves:
   - **A. Live mirror copy:** the clone does your moves, flipped so it faces
     you. Simplest, but it obviously copies you.
   - **B. Delayed copy (recommended to start):** the same, but about 0.4 s
     behind you, so it reads as a separate person. Cheap: a short buffer of
     recent frames.
   - **C. Pre-recorded clone take:** film the clone's part first (standing on
     the other side, doing the charging hand motions), then play it back as the
     clone during the live take. Most convincing, closest to the anime scene,
     more work to line up.
3. **Shadow Clone sign detection** (new; the riskiest part): both hands with
   index + middle extended and ring + pinky curled, fingers roughly
   perpendicular and touching. Overlapping hands are exactly where MediaPipe
   tracks worst, so: test early with debug capture, and add a keyboard trigger
   as a backup so filming never depends on it.
4. **Smoke "poof"** (new): grey, soft particles that grow and fade, plus a
   white flash. Same particle approach as Rasengan's sparks.
5. **Big Rasengan** (reuse): the existing Rasengan with size, charge time and
   colors as settings, plus energy streams (curves with particles flowing
   along them) from the clone's hands to the ball.
6. **Shoot** (new): trigger when your hand size jumps quickly (palm pushed at
   the camera), plus a key as backup. Then the ball flies at the camera
   (scale-up with motion blur), and the impact: flash, radial speed lines,
   shockwave ring, and screen shake (shifting the whole frame a few pixels).
7. **Scene power** (new structure): one `Power` that runs beats 2–6 in order,
   using the same IDLE → CHARGING → ACTIVE → FADING pattern as Rasengan but
   with more stages. A reset key (`0`) to redo takes quickly.

## Filming notes

- **Vertical vs landscape:** the MacBook camera is 16:9 landscape. Cropping a
  vertical 9:16 reel out of 720p leaves only ~405×720, which is soft, and two
  people side by side is tight in vertical. Options: use an iPhone as the
  webcam (Continuity Camera, 1080p) and crop; or put the clone slightly behind
  you (smaller, a bit higher) so the pair fits a vertical frame.
- **Background:** a plain, evenly lit wall helps the cut-out. Your current room
  works, but avoid backlight from the window.
- **Sound:** none from the show. Add music and sound effects in the editor.

## Build order (each step testable on its own)

1. Selfie segmenter + clone with a fixed offset (option B), toggled by a key.
   Check the edges and fps.
2. Smoke poof + flash on the clone appearing.
3. Big Rasengan with energy streams to the clone.
4. Shoot + impact.
5. Shadow Clone sign detection (keys are the backup throughout).
6. Wrap it all into the `ShadowCloneRasengan` scene power, then film.

## Open questions

- Vertical (9:16) or landscape reel?
- Clone option A, B or C? (B to start; C if it needs to look more real)
- Shoot direction: at the camera (recommended, fills the screen) or sideways?

---

# Build plan (decided 2026-12-06, building now)

Decisions made while you were away (each is a setting I can change):

| Question | Decision | Why |
|---|---|---|
| Clone movement | **Mirror clone with a 0.25 s delay**: the clone is you reflected across a vertical line beside you | It faces you, and when you reach toward it, it reaches back, so your hands meet at the ball like in the reference. The delay makes it read as a second person, not a reflection. A `copy` mode (same orientation, no flip) is available too |
| Orientation | **Landscape 16:9**; crop to 9:16 in your editor | The MacBook camera is landscape. A built-in vertical crop of 720p would be only ~405 px wide, so it's left to the editor for now (not built) |
| Shoot | **Thrust your palm at the camera** (hand suddenly gets bigger) → ball flies into the lens → whiteout | Matches the clip's ending and fills the screen |
| Backups | **Space** advances to the next beat, **0** resets the scene | So filming never depends on gesture detection |
| Recording | Saved **un-mirrored** (like iPhone selfie video), so text on clothes reads correctly | The preview stays mirrored so it feels natural |

Style cues taken from the reference clip (nothing copied from it):
pale blue wind ribbons spiralling into the palm while charging; a dense, scribbly
ball; radial anime "focus lines" at full power; a radial white flash and a
whiteout with blue streaks on impact.

## Scene state machine (`powers/shadow_clone.py`)

```
IDLE --sign held 0.35 s / space--> SUMMON (smoke poof, clone fades in under it, 0.7 s)
READY --open palm held 0.4 s / space--> CHARGING (2.4 s: wind ribbons, streams from clone's hands)
CHARGING --done--> FULL (flash; focus lines; light shake)       palm gone > 0.5 s --> FIZZLE --> READY
FULL --thrust / space--> SHOT (0.4 s: ball flies into the lens)  palm gone > 0.8 s --> FIZZLE --> READY
SHOT --> IMPACT (whiteout + blue streaks, shockwaves, shake; clone poofs out) --> OUTRO --> IDLE
READY --sign again--> clone poofs out --> IDLE          0 --> IDLE from anywhere
```

## New modules

| File | What |
|---|---|
| `utils/segmentation.py` | `PersonSegmenter`: MediaPipe selfie segmenter (landscape model), mask cleanup, temporal smoothing |
| `utils/clone.py` | `CloneCompositor`: delay buffer of frames, masks and hands; mirror placement; compositing with you in front |
| `utils/smoke.py` | `SmokePoof`: soft white puff particles composited over the frame |
| `utils/fx.py` | focus lines, whiteout + streaks, shockwave rings, screen shake, energy streams |
| `utils/gestures.py` | `sword_pose`, `read_shadow_clone_sign` (two "sword" hands crossed into a +), `ThrustDetector` |
| `powers/rasengan.py` | refactor: `RasenganFX` (the ball itself, reusable and scalable) + the existing Rasengan power on top |
| `powers/shadow_clone.py` | `ShadowCloneRasengan`: the scene |
| `tools/preview_scene.py` | renders the whole scene over real frames of you, with scripted hands → mp4 + contact sheet + timing |

## Sign detection (`read_shadow_clone_sign`)

- Two hands, each in "sword" pose: index + middle straight, ring + pinky curled (thumb ignored).
- Finger directions roughly perpendicular (angle between them 55–125°).
- The two finger pairs cross: the closest distance between them is under ~0.45 × hand size.
- Held 0.35 s. Overlapping hands are where MediaPipe struggles most, so debug mode
  shows each part of the check, and space always works as a backup.

## Verification

- Unit tests: sign / not-sign poses, thrust, reflection math, segmenter wrapper.
- `tools/preview_scene.py` over real debug frames: look at every beat, time every frame (budget 33 ms).
- An independent code review by a separate agent before calling it done.
- Live camera test is yours: `python main.py --capture`, press 2.

## Status (end of 2026-12-06 build)

Built and committed: everything in the tables above except a built-in vertical crop.
Verified without a camera: 64 unit tests (sign, thrust, scene state machine, clone
reflection), the scene preview over a real frame of you, and the real `main()` driven by
a fake camera and scripted keys. An independent review agent fuzzed the scene (random
hands, keys, off-screen and huge sizes) and found no crashes; its six findings
(sprite-cache memory, keyboard-only charge fizzling, triggers not reset between
rounds, ball hopping between two open hands, full-frame compositing, a missing model
crashing mid-frame) are all fixed.

Not verified yet (needs your camera): whether MediaPipe tracks both hands well
enough while they're crossed in the seal, the thrust on a real fast push, and clone
edges in your lighting.
