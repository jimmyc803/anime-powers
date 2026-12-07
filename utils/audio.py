"""Playing the sound effects live, and putting them into recordings.

Powers never touch audio devices. They call, with the frame's time t:

    self.sound.play("poof", t)                       # a one-shot
    self.sound.loop(key, "rasengan_loop", t, gain, rate)  # every frame, for a held sound

The same calls drive two mixers:

- live:   a SoundEngine plays them through the speakers (sounddevice).
- record: while recording, the calls are also logged with their times. When the
          recording stops, the log is mixed again offline, sample-exact against the
          video's clock, and muxed into the .mp4 as AAC with ffmpeg. So the sound in
          a clip lines up with the picture even if the speakers lagged.

If there are no speakers (or sounddevice isn't installed) it runs silently and
recordings still get their sound.

Your own sounds: put audio files in sounds/ (kept out of git) and they replace the
built-in ones at startup. See sounds/README.md for the names.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import threading
import wave
from pathlib import Path

import numpy as np

from utils.sfx import SR, build_bank

SOUNDS_DIR = Path(__file__).resolve().parent.parent / "sounds"
AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac")
LOOP_FROM_S = 1.0      # the held whir loops the last this-many seconds of rasengan.*
LOOP_XFADE_S = 0.15
DEVICE_CHECK_S = 1.5  # how often to look for a new output (AirPods connected...)
BLOCK = 441          # offline mixing step: 10 ms
STOP_FADE_S = 0.12   # a stopped one-shot fades out over this long
GAIN_SLEW_S = 0.05   # held sounds glide to a new volume (time constant ~50 ms, no zipper noise)
MASTER = 0.9


def decode(path: Path) -> np.ndarray | None:
    """Any audio file -> float32 mono at SR (via ffmpeg). None if it can't be read."""
    exe = ffmpeg_exe()
    if exe is None:
        return None
    cmd = [exe, "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    try:
        raw = subprocess.run(cmd, check=True, capture_output=True, timeout=30).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    x = np.frombuffer(raw, np.float32).copy()
    if len(x) < SR // 20 or not np.isfinite(x).all():
        return None
    return x * (0.9 / max(1e-6, float(np.abs(x).max())))


def make_loop(x: np.ndarray, length_s: float = LOOP_FROM_S, xfade_s: float = LOOP_XFADE_S) -> np.ndarray:
    """A seamless loop from the end of a sound: its last `length_s` seconds, with
    the seam crossfaded (equal power) so it repeats without a click."""
    n, f = int(length_s * SR), int(xfade_s * SR)
    n = min(n, len(x) - f)
    if n <= f:
        return x.astype(np.float32)
    seg = x[len(x) - n - f:]
    body = seg[f:f + n].copy()
    u = np.linspace(0, 1, f, dtype=np.float32)
    body[-f:] = body[-f:] * np.cos(u * np.pi / 2) + seg[:f] * np.sin(u * np.pi / 2)
    return body.astype(np.float32)


def _active_rms(x: np.ndarray) -> float:
    """Loudness of the part that's actually sounding (ignores silence and tails)."""
    a = np.abs(x)
    loud = x[a > 0.1 * a.max()] if a.max() > 0 else x
    return float(np.sqrt(np.mean(loud ** 2))) if len(loud) else 0.0


def _match_loudness(x: np.ndarray, like: np.ndarray) -> np.ndarray:
    """Scale x to sound as loud as the built-in sound it replaces. Peaks may go a
    little over 1: the mixer's soft limiter rounds them off. (No built-in sound,
    like the silent shout: left as it is.)"""
    target, have = _active_rms(like), _active_rms(x)
    if target <= 0 or have <= 0:
        return x
    return x * min(target / have, 1.6 / float(np.abs(x).max()))


def load_user_sounds(bank: dict[str, np.ndarray], folder: Path = SOUNDS_DIR) -> list[str]:
    """Replace built-in sounds with files from `folder`. A file named after a sound
    (poof.wav, boom.mp3, ...) replaces it; rasengan.* is special: it becomes the
    forming sound for both balls *and*, looped, the held whir. Returns what was used."""
    used = []
    if not Path(folder).is_dir():
        return used
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() not in AUDIO_EXTS:
            continue
        slot = path.stem.lower()
        if slot != "rasengan" and slot not in bank:
            continue
        x = decode(path)
        if x is None:
            print(f"Couldn't read sounds/{path.name}; using the built-in sound.", flush=True)
            continue
        if slot == "rasengan":
            bank["charge"] = bank["charge_big"] = x.astype(np.float32)
            bank["rasengan_loop"] = make_loop(x)
        else:
            bank[slot] = _match_loudness(x, bank[slot]).astype(np.float32)
        used.append(path.name)
    return used


def system_output_id() -> int | None:
    """macOS: the ID of the output the Mac is using right now (it changes when you
    connect AirPods, for example). None elsewhere or if it can't be read. ~1 ms."""
    if sys.platform != "darwin":
        return None
    try:
        import ctypes
        import ctypes.util

        global _coreaudio
        if "_coreaudio" not in globals():
            _coreaudio = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreAudio"))

        class Address(ctypes.Structure):
            _fields_ = [("selector", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("element", ctypes.c_uint32)]

        def code(s: str) -> int:
            return int.from_bytes(s.encode(), "big")

        # kAudioObjectSystemObject (1), kAudioHardwarePropertyDefaultOutputDevice, global scope.
        address = Address(code("dOut"), code("glob"), 0)
        device, size = ctypes.c_uint32(0), ctypes.c_uint32(4)
        status = _coreaudio.AudioObjectGetPropertyData(1, ctypes.byref(address), 0, None,
                                                       ctypes.byref(size), ctypes.byref(device))
        return int(device.value) if status == 0 else None
    except Exception:
        return None


class Mixer:
    """Voices in, samples out. Used both live and offline, so they sound the same."""

    def __init__(self, bank: dict[str, np.ndarray]) -> None:
        self.bank = bank
        self.shots: list[dict] = []              # buf, pos, gain, key, fade (samples left, or None)
        self.loops: dict[object, dict] = {}      # key -> buffer, phase, gain, target, rate

    def apply(self, ev: tuple) -> None:
        kind, name, key, gain, rate, delay = ev
        if kind == "play":
            self.shots.append({"buf": self.bank[name], "pos": -int(delay * SR), "gain": gain,
                               "key": key, "fade": None})
        elif kind == "cut":
            for shot in self.shots:
                if shot["key"] == key and shot["fade"] is None:
                    shot["fade"] = int(STOP_FADE_S * SR)
        elif kind == "loop":
            lp = self.loops.get(key)
            if lp is None:
                lp = self.loops[key] = {"phase": 0.0, "gain": 0.0, "rate": rate}
            lp.update(buf=self.bank[name], target=gain, target_rate=rate)
        elif kind == "stop":
            for lp in self.loops.values():
                lp["target"] = 0.0

    def render(self, n: int) -> np.ndarray:
        out = np.zeros(n, np.float32)
        fade_total = int(STOP_FADE_S * SR)
        for shot in self.shots:
            buf, pos = shot["buf"], shot["pos"]
            start = max(0, -pos)                 # still waiting for a delayed start
            if start < n:
                src = buf[max(0, pos):max(0, pos) + n - start] * shot["gain"]
                if shot["fade"] is not None:
                    ramp = (shot["fade"] - np.arange(len(src))) / fade_total
                    src = src * np.clip(ramp, 0, 1).astype(np.float32)
                out[start:start + len(src)] += src
            shot["pos"] = pos + n
            if shot["fade"] is not None:
                shot["fade"] -= n
        self.shots = [s for s in self.shots if s["pos"] < len(s["buf"]) and (s["fade"] is None or s["fade"] > 0)]

        step = min(1.0, n / (GAIN_SLEW_S * SR))
        for key in list(self.loops):
            lp = self.loops[key]
            g0 = lp["gain"]
            g1 = g0 + (lp["target"] - g0) * step
            lp["rate"] += (lp["target_rate"] - lp["rate"]) * step
            if g0 < 1e-3 and g1 < 1e-3:  # -60 dB: inaudible
                if lp["target"] <= 0:
                    del self.loops[key]
                continue
            buf = lp["buf"]
            idx = lp["phase"] + lp["rate"] * np.arange(n)
            i0 = idx.astype(np.int64) % len(buf)
            frac = (idx - np.floor(idx)).astype(np.float32)
            samples = buf[i0] * (1 - frac) + buf[(i0 + 1) % len(buf)] * frac
            out += np.linspace(g0, g1, n, dtype=np.float32) * samples
            lp["phase"] = (lp["phase"] + lp["rate"] * n) % len(buf)
            lp["gain"] = g1
        return np.tanh(out * MASTER)  # soft limit: loud moments squash instead of clipping


class Silent:
    """What a power has when no engine is attached (tests, previews)."""

    def play(self, name, t, gain=1.0, delay=0.0, key=None) -> None: ...
    def cut(self, key, t) -> None: ...
    def loop(self, key, name, t, gain, rate=1.0) -> None: ...
    def stop_loops(self, t) -> None: ...
    def length(self, name) -> float: return 0.0


class SoundEngine(Silent):
    def __init__(self, live: bool = True, user_sounds: Path | None = SOUNDS_DIR) -> None:
        self.bank = build_bank()
        self.user_sounds = load_user_sounds(self.bank, user_sounds) if user_sounds else []
        self.muted = False
        self._lock = threading.Lock()
        self._queue: list[tuple] = []
        self._live = Mixer(self.bank)
        self._log: list[tuple[float, tuple]] | None = None
        self._log_t0 = 0.0
        self._stream = None
        self._live_on = live
        self._device_id = None
        self._stop = threading.Event()
        self.problem = None
        self.device_name = None
        if live:
            self._open_stream()
            if self._stream is not None and sys.platform == "darwin":
                # Follow the Mac's output: if you connect AirPods (or unplug them)
                # while the app runs, the sound moves with it.
                threading.Thread(target=self._watch_output, daemon=True).start()

    def _open_stream(self, refresh: bool = False) -> None:
        try:
            import sounddevice as sd

            if refresh:  # PortAudio only sees devices that existed when it started
                sd._terminate()
                sd._initialize()
            self._device_id = system_output_id()
            stream = sd.OutputStream(samplerate=SR, channels=1, dtype="float32",
                                     blocksize=1024, latency="low", callback=self._callback)
            stream.start()
            self._stream = stream
            self.device_name = sd.query_devices(stream.device)["name"]
            self.problem = None
        except Exception as e:  # no sounddevice, no speakers, device busy...
            self._stream = None
            self.problem = f"Sound is off ({e.__class__.__name__}: {e}). Recordings still get sound."

    def _close_stream(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def _watch_output(self) -> None:
        while not self._stop.wait(DEVICE_CHECK_S):
            now = system_output_id()
            if now is None or now == self._device_id:
                continue
            self._close_stream()
            self._open_stream(refresh=True)
            if self._stream is not None:
                print(f"Sound now playing on: {self.device_name}", flush=True)

    # -- what powers call ---------------------------------------------------
    def length(self, name: str) -> float:
        """Seconds; lets a power hold back its whir until a forming sound is done."""
        buf = self.bank.get(name)
        return 0.0 if buf is None else len(buf) / SR

    def play(self, name: str, t: float, gain: float = 1.0, delay: float = 0.0, key=None) -> None:
        self._event(t, ("play", name, key, gain, 1.0, delay))

    def cut(self, key, t: float) -> None:
        """Fade out a one-shot started with play(..., key=key), e.g. a charge you let go of."""
        self._event(t, ("cut", None, key, 0.0, 1.0, 0.0))

    def loop(self, key, name: str, t: float, gain: float, rate: float = 1.0) -> None:
        self._event(t, ("loop", name, key, float(gain), float(rate), 0.0))

    def stop_loops(self, t: float) -> None:
        self._event(t, ("stop", None, None, 0.0, 1.0, 0.0))

    def _event(self, t: float, ev: tuple) -> None:
        with self._lock:
            if self._live_on:
                self._queue.append(ev)
                if len(self._queue) > 2000:  # speakers gone for a while: don't pile up
                    del self._queue[:1000]
            if self._log is not None:
                self._log.append((t, ev))

    def _callback(self, outdata, frames, time_info, status) -> None:
        with self._lock:
            events, self._queue = self._queue, []
        for ev in events:
            self._live.apply(ev)
        out = self._live.render(frames)
        outdata[:, 0] = 0.0 if self.muted else out

    # -- recording ----------------------------------------------------------
    def start_capture(self, t: float) -> None:
        with self._lock:
            self._log, self._log_t0 = [], t

    def stop_capture(self, duration: float) -> np.ndarray | None:
        """Stop logging; return the clip's sound (float32 mono at SR), `duration` long."""
        with self._lock:
            log, self._log = self._log, None
        if log is None:
            return None
        return render_log(self.bank, [(t - self._log_t0, ev) for t, ev in log], duration)

    def close(self) -> None:
        self._stop.set()
        self._close_stream()


def render_log(bank: dict[str, np.ndarray], log: list[tuple[float, tuple]], duration: float) -> np.ndarray:
    """Mix logged events offline. Each event starts at its exact sample (to the
    10 ms block it falls in; delays inside a block are kept)."""
    total = max(0, int(round(duration * SR)))
    mixer = Mixer(bank)
    out = np.zeros(total + BLOCK, np.float32)
    log = sorted(log, key=lambda e: e[0])
    i = 0
    for start in range(0, total, BLOCK):
        block_end = (start + BLOCK) / SR
        while i < len(log) and log[i][0] < block_end:
            t, ev = log[i]
            if ev[0] == "play":  # keep the exact offset inside the block
                ev = ev[:5] + (ev[5] + max(0.0, t - start / SR),)
            mixer.apply(ev)
            i += 1
        out[start:start + BLOCK] = mixer.render(BLOCK)
    return out[:total]


def ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def write_wav(path: Path, samples: np.ndarray) -> None:
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def add_audio(video: Path, samples: np.ndarray) -> str | None:
    """Put `samples` into `video` as its sound track (in place). Returns None on
    success, or a message saying where the separate .wav was left instead."""
    video = Path(video)
    wav = video.with_suffix(".wav")
    write_wav(wav, samples)
    exe = ffmpeg_exe()
    if exe is None:
        return f"No ffmpeg found: the sound is next to the video in {wav.name}"
    tmp = video.with_name(video.stem + ".tmp.mp4")
    cmd = [exe, "-y", "-loglevel", "error", "-i", str(video), "-i", str(wav),
           "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
           "-shortest", str(tmp)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    except (subprocess.SubprocessError, OSError) as e:
        tmp.unlink(missing_ok=True)
        return f"Couldn't add sound to the video ({e.__class__.__name__}); it's in {wav.name}"
    tmp.replace(video)
    wav.unlink(missing_ok=True)
    return None
