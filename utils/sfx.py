"""Sound effects, synthesized from noise and sine waves. No recordings anywhere.

Every sound is built once at startup with numpy only:

- band():       filter noise to a frequency band (FFT; circular, so loops are seamless)
- sweep_band(): a band that moves over time (whooshes rising or falling)
- tone():       a sine whose pitch glides from one frequency to another

The Rasengan's whir is the main character: wind (noise in two bands) that flutters
16 times a second like something spinning very fast, a whistle on top that swells
and fades, a low rumble underneath, and a faint high whine and crackle.
"""

from __future__ import annotations

import math

import numpy as np

SR = 44100  # samples per second


def _n(dur: float) -> int:
    return int(round(dur * SR))


def _time(n: int) -> np.ndarray:
    return np.arange(n, dtype=np.float64) / SR


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _unit(x: np.ndarray) -> np.ndarray:
    """Scale to RMS 1, so mix weights mean what they say."""
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-9)


def band(x: np.ndarray, lo: float, hi: float, soft: float = 0.25) -> np.ndarray:
    """Keep lo..hi Hz, with edges `soft` octaves wide. Circular, so a looped
    buffer stays seamless."""
    spec = np.fft.rfft(x)
    lf = np.log2(np.maximum(np.fft.rfftfreq(len(x), 1 / SR), 1.0))
    gain = _sigmoid((lf - math.log2(lo)) / soft) * _sigmoid((math.log2(hi) - lf) / soft)
    return np.fft.irfft(spec * gain, len(x))


def sweep_band(x: np.ndarray, c0: float, c1: float, width_oct: float = 0.6, curve: float = 1.0) -> np.ndarray:
    """A band centered on c0 Hz at the start and c1 Hz at the end (log glide)."""
    frame, hop = 2048, 512
    n = len(x)
    pad = np.concatenate([np.zeros(frame), x, np.zeros(frame)])
    starts = np.arange(0, len(pad) - frame, hop)
    win = np.hanning(frame)
    spec = np.fft.rfft(pad[starts[:, None] + np.arange(frame)] * win, axis=1)
    lf = np.log2(np.maximum(np.fft.rfftfreq(frame, 1 / SR), 1.0))
    u = np.clip((starts + frame / 2 - frame) / max(1, n), 0, 1) ** curve
    centers = math.log2(c0) + (math.log2(c1) - math.log2(c0)) * u
    spec *= np.exp(-0.5 * ((lf[None, :] - centers[:, None]) / width_oct) ** 2)
    back = np.fft.irfft(spec, frame, axis=1) * win
    out = np.zeros(len(pad))
    norm = np.zeros(len(pad))
    for i, s in enumerate(starts):
        out[s:s + frame] += back[i]
        norm[s:s + frame] += win ** 2
    return (out / np.maximum(norm, 1e-3))[frame:frame + n]


def tone(n: int, f0: float, f1: float | None = None, harmonics=(1.0,)) -> np.ndarray:
    """A sine (plus harmonics) gliding from f0 to f1 Hz (exponentially)."""
    f1 = f0 if f1 is None else f1
    freq = f0 * (f1 / f0) ** np.linspace(0, 1, n)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    return sum(amp * np.sin(k * phase) for k, amp in enumerate(harmonics, start=1))


def _decay(n: int, tau: float, attack: float = 0.004) -> np.ndarray:
    t = _time(n)
    return np.minimum(1.0, t / max(attack, 1e-4)) * np.exp(-t / tau)


def _norm(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    m = float(np.max(np.abs(x))) or 1.0
    return (x * (peak / m)).astype(np.float32)


def _fade_edges(x: np.ndarray, fade_in: float = 0.004, fade_out: float = 0.02) -> np.ndarray:
    a, b = _n(fade_in), _n(fade_out)
    if a:
        x[:a] *= np.linspace(0, 1, a)
    if b:
        x[-b:] *= np.linspace(1, 0, b)
    return x


# -- the sounds ---------------------------------------------------------------

def rasengan_loop(rng: np.random.Generator, dur: float = 2.0) -> np.ndarray:
    """The whir. Every modulation repeats a whole number of times in `dur`, and the
    filters are circular, so the buffer loops without a click."""
    n = _n(dur)
    t = _time(n)
    spin = 16.0                                      # flutter per second (32 in 2 s)
    flutter = 0.5 + 0.5 * np.sin(2 * np.pi * spin * t)
    flutter2 = 0.5 + 0.5 * np.sin(2 * np.pi * spin * t + 2.1)
    swell = 0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t)  # whistle swells once per loop
    wind = band(rng.standard_normal(n), 650, 2300) * (0.45 + 0.55 * flutter)
    air = band(rng.standard_normal(n), 2300, 6500, soft=0.3) * (0.5 + 0.5 * flutter2)
    whistle = band(rng.standard_normal(n), 2900, 3600, soft=0.08) * (0.25 + 0.75 * swell)
    rumble = band(rng.standard_normal(n), 35, 160) * (0.7 + 0.3 * flutter)
    # A faint whine around 1.6 kHz with a slow vibrato; both repeat exactly in 2 s.
    f0, depth, rate = 1600.0, 0.04, 0.5
    phase = 2 * np.pi * f0 * (t - depth / (2 * np.pi * rate) * np.cos(2 * np.pi * rate * t))
    whine = np.sin(phase) * (0.6 + 0.4 * flutter)
    # Crackle: sparse tiny bursts of very high noise (placed circularly).
    crackle = np.zeros(n)
    m = _n(0.006)
    burst = band(rng.standard_normal(m), 3500, 9000) * np.exp(-np.arange(m) / (0.0015 * SR))
    for pos in rng.integers(0, n, 26):
        crackle[(pos + np.arange(m)) % n] += burst * rng.uniform(0.3, 1.0)
    mix = (1.0 * _unit(wind) + 0.45 * _unit(air) + 0.55 * _unit(whistle) + 0.8 * _unit(rumble)
           + 0.12 * _unit(whine) + 0.35 * _unit(crackle))
    return _norm(mix, 0.8)


def charge(rng: np.random.Generator, dur: float = 0.8, low: float = 300, high: float = 2400,
           rumble: float = 0.4) -> np.ndarray:
    """Energy gathering: a rising whoosh with a rising tone, getting louder."""
    n = _n(dur)
    u = _time(n) / dur
    whoosh = sweep_band(rng.standard_normal(n), low, high, width_oct=0.7, curve=0.8)
    # Flutter speeds up as it spins up (from 5 to 16 per second).
    flutter_phase = 2 * np.pi * np.cumsum(5 + 11 * u) / SR
    whoosh *= 0.55 + 0.45 * (0.5 + 0.5 * np.sin(flutter_phase))
    rise = tone(n, low * 0.45, high * 0.3, harmonics=(1.0, 0.35, 0.15))
    low_end = band(rng.standard_normal(n), 35, 180)
    mix = (_unit(whoosh) + 0.25 * _unit(rise) + rumble * _unit(low_end)) * u ** 1.4
    return _norm(_fade_edges(mix, 0.01, 0.06), 0.85)


def release(rng: np.random.Generator, dur: float = 0.55) -> np.ndarray:
    """Letting go: the whir drops in pitch and blows away."""
    n = _n(dur)
    x = sweep_band(rng.standard_normal(n), 2000, 260, width_oct=0.8, curve=0.6)
    return _norm(_fade_edges(x * _decay(n, dur * 0.35, 0.01)), 0.7)


def poof(rng: np.random.Generator, dur: float = 0.8) -> np.ndarray:
    """A cloud of smoke: a soft, dull burst of air with a low thump."""
    n = _n(dur)
    air = sweep_band(rng.standard_normal(n), 2600, 420, width_oct=1.1, curve=0.5) * _decay(n, 0.16, 0.003)
    puff = band(rng.standard_normal(n), 140, 700) * _decay(n, 0.22, 0.008)
    thump = tone(n, 82, 44) * _decay(n, 0.07, 0.002)
    mix = _unit(air) + 0.7 * _unit(puff) + 1.3 * _unit(thump)
    return _norm(_fade_edges(np.tanh(mix * 0.6)), 0.9)


def seal(rng: np.random.Generator, dur: float = 0.5) -> np.ndarray:
    """The hand sign locking in: a short bright ring with a click."""
    n = _n(dur)
    ring = np.zeros(n)
    for ratio, tau, amp in ((1.0, 0.22, 1.0), (2.32, 0.12, 0.6), (4.25, 0.06, 0.4), (6.8, 0.035, 0.3)):
        ring += amp * tone(n, 1450 * ratio) * _decay(n, tau, 0.001)
    click = band(rng.standard_normal(n), 2000, 9000) * _decay(n, 0.006, 0.0005)
    click *= 0.6 / (np.max(np.abs(click)) + 1e-9)
    return _norm(_fade_edges(ring / np.max(np.abs(ring)) + click), 0.6)


def full(rng: np.random.Generator, dur: float = 1.0) -> np.ndarray:
    """Full power: a rising shimmer of high sparkles."""
    n = _n(dur)
    out = np.zeros(n)
    for _ in range(36):
        start = int(rng.uniform(0, 0.75) * n)
        length = n - start
        f = rng.uniform(2200, 6000)
        out[start:] += rng.uniform(0.3, 1.0) * tone(length, f, f * 1.06) * _decay(length, rng.uniform(0.04, 0.12), 0.002)
    swell = band(rng.standard_normal(n), 1500, 5000) * np.sin(np.pi * _time(n) / dur) ** 2
    return _norm(_fade_edges(_unit(out) + 0.6 * _unit(swell), 0.01, 0.1), 0.5)


def fire(rng: np.random.Generator, dur: float = 0.42) -> np.ndarray:
    """Shot into the lens: a fast whoosh rising toward you, loudest at the end."""
    n = _n(dur)
    u = _time(n) / dur
    x = sweep_band(rng.standard_normal(n), 500, 5000, width_oct=0.8, curve=1.4)
    rise = tone(n, 260, 1300, harmonics=(1.0, 0.3))
    return _norm(_fade_edges((_unit(x) + 0.2 * _unit(rise)) * u ** 1.8, 0.005, 0.01), 0.9)


def boom(rng: np.random.Generator, dur: float = 2.3) -> np.ndarray:
    """Impact: a deep drop, a burst of debris and a long rumble."""
    n = _n(dur)
    sub = tone(n, 100, 30, harmonics=(1.0, 0.4)) * _decay(n, 0.55, 0.002)
    punch = sweep_band(rng.standard_normal(n), 3000, 160, width_oct=1.2, curve=0.4) * _decay(n, 0.13, 0.002)
    crack = band(rng.standard_normal(n), 1500, 9000) * _decay(n, 0.03, 0.0005)
    tail = band(rng.standard_normal(n), 30, 380) * _decay(n, 0.85, 0.05)
    mix = 1.6 * _unit(sub) + _unit(punch) + 0.6 * _unit(crack) + 0.9 * _unit(tail)
    return _norm(_fade_edges(np.tanh(mix * 0.45), 0.002, 0.2), 0.95)


def fizzle(rng: np.random.Generator, dur: float = 0.9) -> np.ndarray:
    """Losing it: the whir sputters, crackles and dies."""
    n = _n(dur)
    gate = np.zeros(n)
    pos = 0
    while pos < n:
        length = int(rng.uniform(0.012, 0.045) * SR)
        if rng.random() < 0.6:
            gate[pos:pos + length] = rng.uniform(0.4, 1.0)
        pos += length
    noise = sweep_band(rng.standard_normal(n), 1800, 500, width_oct=0.9) * gate
    drop = tone(n, 520, 120)
    return _norm(_fade_edges((_unit(noise) + 0.3 * _unit(drop)) * _decay(n, 0.35, 0.01)), 0.6)


def build_bank(seed: int = 7) -> dict[str, np.ndarray]:
    """All sounds by name, float32 mono at SR. Same seed, same sounds."""
    rng = np.random.default_rng(seed)
    return {
        "rasengan_loop": rasengan_loop(rng),
        "charge": charge(rng),
        "charge_big": charge(rng, dur=2.4, low=180, high=2200, rumble=0.9),
        "release": release(rng),
        "poof": poof(rng),
        "seal": seal(rng),
        "full": full(rng),
        "fire": fire(rng),
        "boom": boom(rng),
        "fizzle": fizzle(rng),
        # A voice line for the throw. Nothing built in (the code doesn't do voices):
        # silent unless you put shout.mp3 in sounds/.
        "shout": np.zeros(_n(0.05), np.float32),
    }
