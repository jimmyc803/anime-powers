"""anime-powers: anime power effects on your webcam, triggered by hand gestures.

    python main.py                  # default camera
    python main.py --camera 1       # another camera (e.g. an external webcam)

Keys:  1-9 pick a power   v vision overlay (recorded)   m sound on/off   d debug overlay
       r start/stop recording
       c debug capture (saves frames + log to debug/)   q / Esc quit
       Powers can use more keys, e.g. Shadow Clone Rasengan: space = next beat, 0 = reset
"""

from __future__ import annotations

import argparse
import inspect
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2

from powers import POWERS
from powers.base import Power
from utils import hud
from utils.audio import SoundEngine, add_audio
from utils.capture import DebugCapture
from utils.recorder import Recorder
from utils.smoothing import EMA
from utils.tracker import HandTracker
from utils.vision_overlay import VisionOverlay, mirror_hands

WINDOW = "anime-powers"


def make_power(cls, **options):
    """Create a power, passing only the options its constructor accepts."""
    params = inspect.signature(cls).parameters
    return cls(**{k: v for k, v in options.items() if k in params})


def try_make_power(cls, **options):
    """make_power, but a missing model file gives a message instead of a crash."""
    try:
        return make_power(cls, **options), None
    except FileNotFoundError as e:
        print(e, flush=True)
        return None, f"{cls.name}: model missing. Run python scripts/download_models.py"


def finish_recording(recorder: Recorder, sound: SoundEngine):
    """Stop the video and put the clip's sound into it. Returns (path, problem or None)."""
    duration = recorder.duration
    path = recorder.stop()
    samples = sound.stop_capture(duration)
    if path is None or samples is None or not len(samples):
        return path, None
    return path, add_audio(path, samples)


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    # AVFoundation is the native macOS camera backend; elsewhere let OpenCV choose.
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    # Cameras often return a few empty frames while starting up.
    for _ in range(30):
        ok, frame = cap.read()
        if ok and frame is not None:
            return cap
        time.sleep(0.05)
    cap.release()
    sys.exit(
        f"Could not read from camera {index}.\n"
        "- macOS: System Settings > Privacy & Security > Camera, allow your terminal app,\n"
        "  then quit and reopen the terminal.\n"
        "- Close other apps using the camera (Zoom, FaceTime, Photo Booth).\n"
        "- Try another index:  python main.py --camera 1"
    )


RUNNING_FILE = Path(__file__).resolve().with_name(".running.pid")


def already_running() -> int | None:
    """The process ID of another anime-powers that's still open, if there is one.
    Two copies would both use the camera and both play sounds."""
    try:
        pid = int(RUNNING_FILE.read_text().strip())
    except (OSError, ValueError):
        return None
    if pid == os.getpid() or sys.platform == "win32":  # (no cheap, safe check on Windows)
        return None
    try:
        cmd = subprocess.run(["ps", "-p", str(pid), "-o", "command="],
                             capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return pid if "main.py" in cmd else None  # a reused PID from some other program doesn't count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--capture", action="store_true",
                    help="start with debug capture on (frames + log saved to debug/)")
    ap.add_argument("--power", type=int, default=1, help="power to start with (menu number)")
    ap.add_argument("--clone-mode", choices=["mirror", "copy"], default="mirror",
                    help="Shadow Clone: mirror (faces you, reaches back) or copy (same orientation)")
    ap.add_argument("--record-true-orientation", action="store_true",
                    help="save recordings un-mirrored, like a phone's selfie video, so text on "
                         "clothes reads correctly (default: mirrored, exactly like the preview)")
    ap.add_argument("--vision", action="store_true",
                    help="start with the vision overlay on (hand skeleton + live readout, recorded; v toggles)")
    ap.add_argument("--mute", action="store_true",
                    help="start with the speakers muted (m toggles); recordings still get sound")
    ap.add_argument("--swap-handedness", action="store_true",
                    help="flip Left/Right if Rasengan triggers on the back of your hand instead of the palm")
    args = ap.parse_args()

    other = already_running()
    if other:
        sys.exit(f"anime-powers is already open (process {other}). Switch to its window, or close it "
                 f"with q, then start it again.")
    RUNNING_FILE.write_text(str(os.getpid()))

    cap = open_camera(args.camera, args.width, args.height)
    tracker = HandTracker(num_hands=2, swap_handedness=args.swap_handedness)
    recorder = Recorder(fps=30)
    capture = DebugCapture()
    vision = VisionOverlay()
    vision.on = args.vision
    sound = SoundEngine()
    sound.muted = args.mute
    Power.sound = sound  # every power plays its effects through this
    if sound.problem:
        print(sound.problem, flush=True)
    elif sound.device_name:
        print(f"Sound playing on: {sound.device_name}", flush=True)
    if sound.user_sounds:
        print("Using your sounds from sounds/: " + ", ".join(sound.user_sounds), flush=True)
    if args.capture:
        capture.start()

    options = {"clone_mode": args.clone_mode}
    power_index = min(max(args.power, 1), len(POWERS)) - 1
    power, error = try_make_power(POWERS[power_index], **options)
    if power is None:  # fall back to the first power
        power_index, power = 0, make_power(POWERS[0], **options)
    debug = False
    fps = EMA(alpha=0.1)
    last_t = time.monotonic()
    toast, toast_until = (error or ""), (time.monotonic() + 6.0 if error else 0.0)

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    print("anime-powers running. Keys: 1-9 power, v vision, m sound, d debug, r record, c capture, q quit.", flush=True)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            t = time.monotonic()
            dt = t - last_t
            last_t = t
            if dt > 0:
                fps(1.0 / dt)

            # Mirror first, then track: landmarks then line up with what you see,
            # and moving your hand right moves it right on screen, like a mirror.
            frame = cv2.flip(frame, 1)
            power.prepare(frame, t)  # e.g. start segmentation on another thread...
            hands = tracker.detect(frame, int(t * 1000))  # ...while the hands are tracked

            # Debug capture also keeps the clean camera frame, for offline replay.
            save_frame = capture.active and capture.wants_frame  # decide once per frame
            raw = frame.copy() if save_frame else None
            power.update(hands, frame, t)
            power.draw(frame)

            # The un-mirrored copy is flipped before the vision overlay is drawn, so
            # its text reads the right way round too.
            record = cv2.flip(frame, 1) if recorder.active and args.record_true_orientation else None
            if vision.on:  # skeleton + live readout: part of the picture, so it's recorded
                readout = power.readout()
                vision.draw(frame, hands, readout)
                if record is not None:
                    vision.draw(record, mirror_hands(hands, frame.shape[1]), readout)

            # Record the frame without the menu or debug overlay. Mirrored, exactly
            # like the preview, unless true orientation was asked for.
            if recorder.active:
                recorder.write(frame if record is None else record, t)

            lines = power.debug_lines()
            lines.append(f"{fps.value or 0:5.1f} fps   hands: {len(hands)}")
            if capture.active:
                # Saved frames always include the debug overlay, even if it's off on screen.
                snap = None
                if save_frame:
                    snap = frame.copy()
                    hud.draw_landmarks(snap, hands)
                    power.draw_debug(snap)
                    hud.draw_debug_text(snap, lines)
                capture.write(t, snap, fps.value or 0, hands, power.debug_lines(), raw=raw)

            if debug:
                hud.draw_landmarks(frame, hands)
                power.draw_debug(frame)
                hud.draw_debug_text(frame, lines)
            hud.draw_menu(frame, [p.name for p in POWERS], power_index, debug, capture.active, vision.on,
                          None if sound.problem else not sound.muted)
            prompt = power.prompt()
            if prompt:
                hud.draw_prompt(frame, prompt)
            if recorder.active:
                hud.draw_recording(frame, t, recorder.elapsed(t))
            if t < toast_until:
                hud.draw_toast(frame, toast)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):  # 27 = Esc
                break
            if key == ord("d"):
                debug = not debug
            elif key == ord("v"):
                toast, toast_until = ("Vision overlay ON (recorded)" if vision.toggle() else "Vision overlay off"), t + 2.0
            elif key == ord("m"):
                sound.muted = not sound.muted
                toast, toast_until = ("Sound off (still recorded)" if sound.muted else "Sound on"), t + 2.0
            elif key == ord("r"):
                if recorder.active:
                    path, problem = finish_recording(recorder, sound)
                    toast = f"Saved recordings/{path.name}"
                    print(f"Saved {path}" + (f"\n{problem}" if problem else ""), flush=True)
                else:
                    h, w = frame.shape[:2]
                    path = recorder.start((w, h), t)
                    sound.start_capture(t)
                    toast = f"Recording: {path.name}"
                    print(f"Recording to {path}", flush=True)
                toast_until = t + 3.0
            elif key == ord("c"):
                on = capture.toggle()
                toast = "Debug capture ON (saving to debug/)" if on else "Debug capture off"
                toast_until = t + 2.0
                print(toast, flush=True)
            elif ord("1") <= key <= ord("9"):
                i = key - ord("1")
                if i < len(POWERS) and i != power_index:
                    new_power, error = try_make_power(POWERS[i], **options)
                    if new_power is None:
                        toast, toast_until = error, t + 6.0
                    else:
                        sound.stop_loops(t)
                        power.close()
                        power, power_index = new_power, i
                        toast, toast_until = POWERS[i].name, t + 1.5
            elif key != 255:  # 255 = no key; anything else goes to the power (space, 0, ...)
                power.on_key(key)
            # Closing the window with its red button also quits.
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        capture.stop()
        saved, problem = finish_recording(recorder, sound)
        if saved:
            print(f"Saved {saved}" + (f"\n{problem}" if problem else ""), flush=True)
        sound.close()
        power.close()
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()
        RUNNING_FILE.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
