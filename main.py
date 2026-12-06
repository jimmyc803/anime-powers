"""anime-powers: anime power effects on your webcam, triggered by hand gestures.

    python main.py                  # default camera
    python main.py --camera 1       # another camera (e.g. an external webcam)

Keys:  1-9 pick a power   d debug overlay   r start/stop recording
       c debug capture (saves frames + log to debug/)   q / Esc quit
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2

from powers import POWERS
from utils import hud
from utils.capture import DebugCapture
from utils.recorder import Recorder
from utils.smoothing import EMA
from utils.tracker import HandTracker

WINDOW = "anime-powers"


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--capture", action="store_true",
                    help="start with debug capture on (frames + log saved to debug/)")
    ap.add_argument("--swap-handedness", action="store_true",
                    help="use if debug mode shows your right hand labeled 'Left'")
    args = ap.parse_args()

    cap = open_camera(args.camera, args.width, args.height)
    tracker = HandTracker(num_hands=2, swap_handedness=args.swap_handedness)
    recorder = Recorder(fps=30)
    capture = DebugCapture()
    if args.capture:
        capture.start()

    power_index = 0
    power = POWERS[power_index]()
    debug = False
    fps = EMA(alpha=0.1)
    last_t = time.monotonic()
    toast, toast_until = "", 0.0

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    print("anime-powers running. Keys: 1-9 power, d debug, r record, c capture, q quit.", flush=True)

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
            hands = tracker.detect(frame, int(t * 1000))

            power.update(hands, frame, t)
            power.draw(frame)

            # Record the clean frame: effect only, no menu or debug overlay.
            recorder.write(frame, t)

            lines = power.debug_lines()
            lines.append(f"{fps.value or 0:5.1f} fps   hands: {len(hands)}")
            if capture.active:
                # Saved frames always include the debug overlay, even if it's off on screen.
                snap = None
                if capture.wants_frame:
                    snap = frame.copy()
                    hud.draw_landmarks(snap, hands)
                    power.draw_debug(snap)
                    hud.draw_debug_text(snap, lines)
                capture.write(t, snap, fps.value or 0, hands, power.debug_lines())

            if debug:
                hud.draw_landmarks(frame, hands)
                power.draw_debug(frame)
                hud.draw_debug_text(frame, lines)
            hud.draw_menu(frame, [p.name for p in POWERS], power_index, debug, capture.active)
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
            elif key == ord("r"):
                h, w = frame.shape[:2]
                recording, path = recorder.toggle((w, h), t)
                toast = f"Recording to {path.name}" if recording else f"Saved {path}"
                toast_until = t + 3.0
                print(toast, flush=True)
            elif key == ord("c"):
                on = capture.toggle()
                toast = "Debug capture ON (saving to debug/)" if on else "Debug capture off"
                toast_until = t + 2.0
                print(toast, flush=True)
            elif ord("1") <= key <= ord("9"):
                i = key - ord("1")
                if i < len(POWERS) and i != power_index:
                    power_index = i
                    power = POWERS[i]()
                    toast, toast_until = POWERS[i].name, t + 1.5
            # Closing the window with its red button also quits.
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        capture.stop()
        saved = recorder.stop()
        if saved:
            print(f"Saved {saved}", flush=True)
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
