import subprocess

import cv2
import numpy as np
import pytest

from powers.rasengan import Rasengan
from tests.test_shadow_clone import make_scene
from utils.audio import Mixer, SoundEngine, add_audio, ffmpeg_exe, render_log
from utils.sfx import SR, build_bank
from utils.synthetic import OPEN_PALM, make_hand

BANK = build_bank()


def test_bank_is_clean():
    assert {"rasengan_loop", "charge", "charge_big", "poof", "boom", "fire"} <= set(BANK)
    for name, buf in BANK.items():
        assert buf.dtype == np.float32 and np.isfinite(buf).all(), name
        assert 0.3 < np.abs(buf).max() <= 1.0, name


def test_whir_loops_without_a_click():
    loop = BANK["rasengan_loop"]
    seam = abs(float(loop[0]) - float(loop[-1]))
    assert seam < 4 * np.abs(np.diff(loop)).mean()


def test_one_shot_starts_on_time_in_a_recording():
    out = render_log(BANK, [(1.0, ("play", "poof", None, 1.0, 1.0, 0.0))], duration=2.0)
    assert len(out) == 2 * SR
    first = int(np.argmax(np.abs(out) > 1e-3))
    assert abs(first - SR) < SR * 0.002  # within 2 ms
    assert np.abs(out[: SR - 100]).max() == 0


def test_held_sound_fades_out_and_is_dropped():
    mixer = Mixer(BANK)
    mixer.apply(("loop", "rasengan_loop", "a", 1.0, 1.0, 0.0))
    assert np.abs(mixer.render(4410)).max() > 0.05
    mixer.apply(("loop", "rasengan_loop", "a", 0.0, 1.0, 0.0))
    for _ in range(40):
        mixer.render(441)
    assert "a" not in mixer.loops


def _engine():
    eng = SoundEngine(live=False)
    eng.start_capture(0.0)
    return eng


def test_rasengan_makes_its_sounds():
    eng = _engine()
    r = Rasengan(seed=1, hand_layer=False)
    r.sound = eng
    frame = np.zeros((720, 1280, 3), np.uint8)
    for k in range(60):
        r.update([make_hand(OPEN_PALM, (640, 420), 130, tilt_up_deg=60)], frame, k / 30)
    names = [ev[1] for _, ev in eng._log]
    assert "charge" in names and "rasengan_loop" in names
    audio = eng.stop_capture(2.0)
    assert np.sqrt(np.mean(audio[SR:] ** 2)) > 0.03  # the whir is audible once charged


def test_shadow_clone_booms_on_impact():
    eng = _engine()
    scene = make_scene()
    scene.sound = eng
    frame = np.zeros((720, 1280, 3), np.uint8)
    t = 0.0
    for _ in range(3):             # summon, charge, shoot (space skips ahead)
        scene.on_key(ord(" "))
        for _ in range(int(3.0 * 30)):
            scene.update([], frame, t)
            t += 1 / 30
    played = [ev[1] for _, ev in eng._log if ev[0] == "play"]
    assert played[:2] == ["seal", "poof"]
    assert "charge_big" in played and "fire" in played and "boom" in played


@pytest.mark.skipif(ffmpeg_exe() is None, reason="needs ffmpeg")
def test_recording_gets_a_sound_track(tmp_path):
    video = tmp_path / "clip.mp4"
    wr = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 90))
    for _ in range(30):
        wr.write(np.zeros((90, 160, 3), np.uint8))
    wr.release()
    assert add_audio(video, BANK["poof"][:SR]) is None
    probe = subprocess.run([ffmpeg_exe(), "-i", str(video)], capture_output=True, text=True).stderr
    assert "Audio: aac" in probe and "Video:" in probe
    assert not list(tmp_path.glob("*.wav"))
