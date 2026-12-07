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
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import wave
from pathlib import Path

import numpy as np

from utils.sfx import SR, build_bank

BLOCK = 441          # offline mixing step: 10 ms
GAIN_SLEW_S = 0.05   # held sounds glide to a new volume (time constant ~50 ms, no zipper noise)
MASTER = 0.9


class Mixer:
    """Voices in, samples out. Used both live and offline, so they sound the same."""

    def __init__(self, bank: dict[str, np.ndarray]) -> None:
        self.bank = bank
        self.shots: list[list] = []              # [buffer, position, gain]
        self.loops: dict[object, dict] = {}      # key -> buffer, phase, gain, target, rate

    def apply(self, ev: tuple) -> None:
        kind, name, key, gain, rate, delay = ev
        if kind == "play":
            self.shots.append([self.bank[name], -int(delay * SR), gain])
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
        for shot in self.shots:
            buf, pos, gain = shot
            start = max(0, -pos)                 # still waiting for a delayed start
            if start < n:
                src = buf[max(0, pos):max(0, pos) + n - start]
                out[start:start + len(src)] += gain * src
            shot[1] = pos + n
        self.shots = [s for s in self.shots if s[1] < len(s[0])]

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

    def play(self, name, t, gain=1.0, delay=0.0) -> None: ...
    def loop(self, key, name, t, gain, rate=1.0) -> None: ...
    def stop_loops(self, t) -> None: ...


class SoundEngine(Silent):
    def __init__(self, live: bool = True) -> None:
        self.bank = build_bank()
        self.muted = False
        self._lock = threading.Lock()
        self._queue: list[tuple] = []
        self._live = Mixer(self.bank)
        self._log: list[tuple[float, tuple]] | None = None
        self._log_t0 = 0.0
        self._stream = None
        self.problem = None
        if live:
            try:
                import sounddevice as sd

                self._stream = sd.OutputStream(samplerate=SR, channels=1, dtype="float32",
                                               blocksize=1024, latency="low", callback=self._callback)
                self._stream.start()
            except Exception as e:  # no sounddevice, no speakers, device busy...
                self._stream = None
                self.problem = f"Sound is off ({e.__class__.__name__}: {e}). Recordings still get sound."

    # -- what powers call ---------------------------------------------------
    def play(self, name: str, t: float, gain: float = 1.0, delay: float = 0.0) -> None:
        self._event(t, ("play", name, None, gain, 1.0, delay))

    def loop(self, key, name: str, t: float, gain: float, rate: float = 1.0) -> None:
        self._event(t, ("loop", name, key, float(gain), float(rate), 0.0))

    def stop_loops(self, t: float) -> None:
        self._event(t, ("stop", None, None, 0.0, 1.0, 0.0))

    def _event(self, t: float, ev: tuple) -> None:
        with self._lock:
            if self._stream is not None:
                self._queue.append(ev)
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
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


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
