# anime-powers

Use your hands to do anime powers on your webcam, live. Hold your palm up and a
glowing Rasengan appears above it. Make the Shadow Clone hand sign and a copy of
you pops out of a cloud of smoke, then helps you charge a giant one and fire it
at the camera.

Every effect is drawn by the code itself, and every sound is made by the code
too: there are no images, clips, logos or sounds from any show in here.

![demo](docs/demo.gif)
<!-- Placeholder: record a clip with `r`, then make the GIF with the ffmpeg command in docs/DEVELOPING.md. -->

## What you need

- A Mac or Windows computer with a webcam. (Tested on a MacBook. Windows should
  work but hasn't been tested yet.)
- **Python 3.12** (3.11 also works; newer or older versions won't). If you don't
  have it, download it from [python.org/downloads](https://www.python.org/downloads/)
  and install it like any app. On Windows, tick **"Add python.exe to PATH"** in the
  installer.
- About 5 minutes and an internet connection for the first setup.

## Install (first time only)

### 1. Download the code

Click the green **Code** button at the top of this page, then **Download ZIP**.
Unzip it somewhere easy to find, like your Desktop.

(If you use git: `git clone https://github.com/jimmyc803/anime-powers.git`)

### 2. Open a terminal in that folder

- **Mac:** open the **Terminal** app (press `Cmd + Space`, type *Terminal*, press
  Enter). Type `cd ` (with a space after it), drag the unzipped folder into the
  Terminal window, and press Enter.
- **Windows:** open the folder in File Explorer, click the address bar, type
  `powershell` and press Enter.

### 3. Run the setup

**Mac:**

```bash
bash setup.sh
```

**Windows:**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python scripts\download_models.py
```

This installs what the app needs and downloads the hand-tracking and
person-cutout models (about 25 MB). It ends with "Setup done" (Mac) or no error
(Windows).

## Start it

In a terminal in the project folder:

**Mac:**

```bash
.venv/bin/python main.py
```

**Windows:**

```powershell
.venv\Scripts\python main.py
```

A window opens with your camera. **On a Mac, the first time,** it asks to use the
camera for your terminal app: click **Allow**. If you clicked "Don't Allow", or
the window stays black, see [Something not working?](#something-not-working)

Close it with `q`.

## The powers

Switch between them with the number keys. The menu in the top left shows which
one is on.

### 1 · Rasengan

1. Hold one hand out with the palm turned up, like you're holding a ball,
   fingers open. (A palm just facing the camera, like a wave, doesn't count.)
2. Keep it still for about half a second. The ball charges up and floats just
   above your fingertips.
3. Close your hand, or turn it away, to make it fade.

Works with both hands at once.

### 2 · Shadow Clone Rasengan

A whole scene in one take:

1. **Make the Shadow Clone sign.** On both hands, stick out your index and
   middle fingers and curl the others. Hold one pair straight up and cross the
   other pair over it sideways, making a **+** in front of your chest. Hold it
   for a moment.
2. **Your clone appears** out of a cloud of smoke next to you, on whichever side
   has more room.
3. **Hold your open palm out toward your clone.** After a moment it starts
   charging: energy flows from the clone's hands into the ball, and the ball
   grows for about 2.4 seconds until it flashes at full power.
4. **Push your palm quickly toward the camera** to fire. The ball flies into
   the lens, the screen flashes white, and the clone disappears in smoke.

If a gesture doesn't register, press `space` to jump to the next step. `0`
starts the scene over. Making the sign again while your clone is standing there
sends it away. If your palm leaves the frame for more than about half a second
while charging, the ball fizzles out and you can start again.

## Controls

| Key | What it does |
|---|---|
| `1`, `2`, … | Switch power |
| `r` | Start / stop recording a video |
| `space` | Shadow Clone: skip to the next step |
| `0` | Shadow Clone: start over |
| `v` | Show the hand-tracking skeleton and live numbers (these **are** recorded) |
| `m` | Sound on / off (only your speakers: recordings always get the sound) |
| `d` | Show the hand-tracking dots and numbers (for fixing problems) |
| `q` or `Esc` | Quit |

## Recording your clip

Press `r` to start and `r` again to stop. Videos are saved in the `recordings`
folder inside the project, named with the date and time
(`anime-powers_<date>_<time>.mp4`).

- The menu and on-screen instructions are **not** in the recording, only you
  and the effects, so the clip is ready to edit.
- The sound effects are saved in the video too, in sync with the picture. Muting
  with `m` only silences your speakers.
- Want to show the computer vision behind it? Press `v` before recording: the
  dots and lines on your hands and a small live readout (how many hands it sees,
  your gesture, the Rasengan's charge) appear on screen **and** in the video.
  Press `v` again to turn it off. The readout stays near the middle, so it's
  still in frame if you crop the clip for a split-screen reel.
- The saved video is mirrored, exactly like the preview. If you'd rather have it
  the way the camera sees you (like a phone's selfie video, so text on your shirt
  reads the right way), start with `.venv/bin/python main.py --record-true-orientation`.
- Videos are landscape (16:9). For a vertical Reel or TikTok, crop it to 9:16
  in your editor; the action stays in the middle of the frame.

## Tips for a good-looking video

- Leave an empty strip of wall on one side of you: that's where the clone stands.
- Light your face from the front and use a plain background. Avoid a bright
  window behind you.
- Wear plain clothes. The clone is a mirror image of you, so any text or logo
  on your shirt shows up reversed on it.
- Be the only person in frame. The app clones the biggest person it sees.

## Something not working?

**The window is black or says "Could not read from camera"** (Mac): open System
Settings → Privacy & Security → Camera, turn on your terminal app (Terminal,
iTerm or VS Code), then quit the terminal completely and open it again. Also
close other apps that use the camera, like FaceTime or Zoom. Using an external
webcam? Start with `.venv/bin/python main.py --camera 1`.

**"Need Python 3.11 or 3.12"** when running setup: install Python 3.12 from
[python.org/downloads](https://www.python.org/downloads/), close the terminal,
open a new one and run `bash setup.sh` again.

**The Rasengan won't appear:** open your hand fully, keep it still for a second,
and make sure your whole hand is in the frame. Press `d` to see whether the app
is tracking your hand: you should see dots on your fingers.

**It appears on the back of my hand but not my palm:** quit and start it with
`.venv/bin/python main.py --swap-handedness` (Windows:
`.venv\Scripts\python main.py --swap-handedness`).

**The Shadow Clone sign isn't recognised:** crossed fingers are the hardest
thing for hand tracking to see. Press `space` to skip to the next step.

**It's slow or choppy:** close other apps, especially ones using the camera.
You can also start it at a lower resolution:
`.venv/bin/python main.py --width 960 --height 540`.

**Want different sounds?** Drop your own audio files into the `sounds` folder;
[sounds/README.md](sounds/README.md) lists the names. They stay on your computer.

**No sound:** check your volume and that `m` shows `sound [on]` in the menu. If
the terminal says "Sound is off", another app may be holding the speakers;
recordings still get the sound either way.

**Lots of `INFO:` or `W0000` lines in the terminal when it starts:** that's
normal, you can ignore them.

## For developers

How it works, the code layout, testing without a webcam and how to add your own
power (with a Kamehameha starter) are in [docs/DEVELOPING.md](docs/DEVELOPING.md).
