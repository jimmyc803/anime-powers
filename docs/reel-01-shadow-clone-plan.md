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
