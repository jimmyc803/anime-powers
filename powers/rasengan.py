"""Rasengan: a spinning ball of blue-white energy held in your palm.

Trigger: open palm turned up (like holding a ball), held ~0.5 s. Close your hand to let it fade.
Works with both hands at once (one ball per hand).

How it's drawn (all procedural, see utils/glow.py for the blending idea):
  1. Body sprite:  a pre-rendered radial gradient (soft aura, translucent sphere,
                   bright rim, white-hot core). Cached per size, so per-frame
                   cost is a single additive copy.
  2. Swirl streaks: spiral curves spinning inside the sphere.
  3. Orbit rings:  partial ellipses whose tilt and squash change over time,
                   which reads as rings spinning in 3D.
  4. Particles:    sparks that spiral in while charging, fly off while active,
                   and scatter when it fades.
  Layers 2-4 are drawn on a black layer, bloomed (blur + add) and added on.

Lifecycle, one `level` value per hand going 0 -> 1 -> 0:
  IDLE -> CHARGING (palm held; ball pops in, sparks rush inward)
       -> ACTIVE   (full effect; a flash + shockwave marks the moment it's done)
       -> FADING   (palm closed or hand lost; ball shrinks and dims, sparks scatter)
       -> IDLE
  Re-opening your palm mid-fade charges back up from the current level.
"""

from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

import cv2
import numpy as np

from powers.base import Power
from utils.gestures import HoldTrigger, PalmReading, distance, bob, float_point, hand_size, palm_center, read_palm
from utils.glow import blit_additive, bloom, darken_under, ease_out_back, ease_out_cubic, scale_color
from utils.occlusion import grab_hand, restore_hand
from utils.smoothing import OneEuroFilter
from utils.tracker import Hand
from utils.trail import WindTrail

# ---- tuning knobs ---------------------------------------------------------
HOLD_S = 0.5            # how long the palm must be held open to trigger
CHARGE_S = 0.7          # charge-up animation length
FADE_S = 0.45           # fade-out length
RADIUS_PER_HAND = 0.62  # ball radius as a fraction of hand size (wrist -> middle knuckle)
SPIN = 11.0             # swirl speed, radians per second
SHADOW = 0.45           # how much to dim the background under the ball (helps on bright walls)
LABEL_STICKINESS = 0.97 # 0..1: how hard a tracked hand holds on to its Left/Right label

# Color grade applied to everything the ball draws, as BGR gains: keeps it blue
# instead of white-hot at full charge (white reads as a blur at Reel size).
TINT = (1.0, 0.82, 0.45)

# Colors as BGR (OpenCV order).
STREAK = (255, 245, 215)  # near-white with a cyan tint
RING = (255, 230, 170)
SPARK = (255, 235, 190)
RIBBON = (255, 225, 175)  # pale blue wind

IDLE, CHARGING, ACTIVE, FADING = "idle", "charging", "active", "fading"


_REF_RADIUS = 200


def _bucket_radius(R: float) -> int:
    """Round a radius to 5 % steps. The ball's size changes every frame while
    charging; without buckets every frame would build (and cache) a new sprite,
    and big ones are several MB each."""
    k = round(math.log(max(R, 4.0)) / math.log(1.05))
    return max(4, int(round(1.05 ** k)))


@lru_cache(maxsize=32)
def _body_sprite(radius: int) -> np.ndarray:
    """The ball body at one radius (pixels).

    Computing the gradient with numpy costs ~9 ms at large sizes, and during
    charge-up the size changes every frame. So it is computed once at a large
    reference size, and every other size is a cheap resize of that.
    """
    ref = _reference_sprite()
    size = max(8, int(ref.shape[0] * radius / _REF_RADIUS) // 2 * 2)
    interp = cv2.INTER_AREA if radius < _REF_RADIUS else cv2.INTER_LINEAR
    return cv2.resize(ref, (size, size), interpolation=interp)


@lru_cache(maxsize=32)
def _body_shadow(radius: int) -> np.ndarray:
    """Single-channel soft mask matching the body sprite, for darken_under()."""
    return _body_sprite(radius).max(axis=2)


@lru_cache(maxsize=1)
def _reference_sprite() -> np.ndarray:
    """Radial-gradient image of the ball body, at _REF_RADIUS."""
    R = float(_REF_RADIUS)
    S = int(R * 2.3) + 2
    yy, xx = np.mgrid[-S:S, -S:S].astype(np.float32)
    d = np.sqrt(xx * xx + yy * yy) / R  # distance from center, in ball radii

    aura = np.exp(-((d / 1.5) ** 2) * 1.6) * 0.75
    aura = np.clip(aura - aura[0, S], 0, None)              # reach zero at the sprite edge: no visible box
    inside = np.clip((1.0 - d) / 0.06 + 0.5, 0, 1)           # soft-edged disc
    body = inside * (0.26 + 0.5 * d**4)                      # see-through middle, brighter toward the edge
    rim = np.exp(-(((d - 1.0) / 0.07) ** 2)) * 0.55          # thin bright outline
    core = np.exp(-((d / 0.33) ** 2) * 2.0)                  # white-hot center

    b = aura * 1.00 + body * 1.00 + rim * 1.00 + core * 1.00
    g = aura * 0.45 + body * 0.72 + rim * 0.90 + core * 1.00
    r = aura * 0.12 + body * 0.30 + rim * 0.75 + core * 0.95
    tinted = np.stack([b * TINT[0], g * TINT[1], r * TINT[2]], axis=-1)
    return np.clip(tinted * 255, 0, 255).astype(np.uint8)


class _Particles:
    """Sparks stored in polar coordinates around the ball, in units of the ball radius.

    Storing them relative to the ball means they follow the hand and scale with
    it for free. `spin` acts like angular momentum: as a spark falls inward its
    angular speed grows (spin / r^1.5), which gives the whirlpool look.
    """

    FIELDS = ("r", "theta", "spin", "vr", "life", "max_life", "size", "bright")

    def __init__(self) -> None:
        self.data = np.zeros((0, len(self.FIELDS)), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.data)

    def spawn(self, rng: np.random.Generator, n: int, r, spin, vr, life, size, bright) -> None:
        """Each argument is a (low, high) range to draw uniformly from."""
        if n <= 0:
            return

        def u(rng_range):
            lo, hi = rng_range
            return rng.uniform(lo, hi, n)

        life_v = u(life)
        new = np.stack(
            [u(r), rng.uniform(0, 2 * math.pi, n), u(spin), u(vr), life_v, life_v, u(size), u(bright)],
            axis=1,
        ).astype(np.float32)
        self.data = np.concatenate([self.data, new])[-500:]  # hard cap

    def push_outward(self, rng: np.random.Generator, low: float, high: float) -> None:
        if len(self.data):
            self.data[:, 3] += rng.uniform(low, high, len(self.data))

    def step(self, dt: float) -> None:
        if not len(self.data):
            return
        d = self.data
        d[:, 0] += d[:, 3] * dt
        d[:, 1] += d[:, 2] / np.maximum(d[:, 0], 0.25) ** 1.5 * dt
        d[:, 4] -= dt
        keep = (d[:, 4] > 0) & (d[:, 0] > 0.15) & (d[:, 0] < 6)
        self.data = d[keep]

    @property
    def max_r(self) -> float:
        return float(self.data[:, 0].max()) if len(self.data) else 0.0

    def draw(self, layer: np.ndarray, c: tuple[float, float], unit: float) -> None:
        """Draw each spark as a short streak from where it was a moment ago."""
        if not len(self.data):
            return
        r, th, spin, vr, life, max_life, size, bright = self.data.T
        omega = spin / np.maximum(r, 0.25) ** 1.5
        r_tail = np.maximum(r - vr * 0.04, 0.05)
        th_tail = th - omega * 0.04
        hx = c[0] + np.cos(th) * r * unit
        hy = c[1] + np.sin(th) * r * unit
        tx = c[0] + np.cos(th_tail) * r_tail * unit
        ty = c[1] + np.sin(th_tail) * r_tail * unit
        fade = np.clip(life / max_life, 0, 1) * bright
        # Fixed-point coords (shift=4 -> 1/16 px) keep slow sparks from jittering.
        k = 16
        for i in range(len(r)):
            color = scale_color(SPARK, float(fade[i]))
            cv2.line(
                layer,
                (int(tx[i] * k), int(ty[i] * k)),
                (int(hx[i] * k), int(hy[i] * k)),
                color,
                max(1, int(size[i])),
                cv2.LINE_AA,
                4,
            )


class RasenganFX:
    """The ball itself: charge/active/fade animation, sparks and drawing.

    It knows nothing about hands. Each frame, call step() with whether it should
    be on, then draw() with where it is and how big. That makes it reusable:
    the solo Rasengan drives it from a palm, the Shadow Clone scene drives a
    bigger one, and the shot draws it flying at the camera.

    streaks:  swirl lines inside the ball (more = denser, scribblier look)
    ribbons:  translucent wind bands spiralling in while charging (0 = none)
    """

    def __init__(self, rng: np.random.Generator, streaks: int = 14, ribbons: int = 0,
                 charge_s: float = CHARGE_S, fade_s: float = FADE_S, thin: bool = False) -> None:
        self.rng = rng
        self.charge_s = charge_s
        self.fade_s = fade_s
        self.level = 0.0
        self.state = IDLE
        self.flash = 0.0
        self.particles = _Particles()

        k = streaks  # swirl streaks, each with its own fixed random shape
        self.streaks = {
            "phase": rng.uniform(0, 2 * math.pi, k),
            "speed": rng.uniform(0.75, 1.3, k),
            "r_in": rng.uniform(0.08 if thin else 0.12, 0.35, k),
            "r_out": rng.uniform(0.72, 0.97, k),
            "twist": rng.uniform(1.3, 2.9 if thin else 2.6, k),
            "bright": rng.uniform(0.45, 1.0, k),
            "thick": rng.choice([1, 1, 2] if thin else [1, 2, 2, 3], k),
        }
        self.rings = [
            {"tilt": rng.uniform(0, 180), "tilt_speed": rng.uniform(25, 60) * rng.choice([-1, 1]),
             "squash_phase": rng.uniform(0, 2 * math.pi), "squash_speed": rng.uniform(1.5, 3.0),
             "arc_speed": rng.uniform(500, 800), "extent": rng.uniform(150, 240)}
            for _ in range(4)
        ]
        self.ribbons = [
            {"phase": rng.uniform(0, 2 * math.pi), "speed": rng.uniform(0.45, 0.8),
             "tilt": rng.uniform(-0.35, 0.35), "bright": rng.uniform(0.25, 0.45)}
            for _ in range(ribbons)
        ]

    # -- logic --------------------------------------------------------------
    def step(self, t: float, dt: float, active: bool, gathering: bool = False) -> None:
        """Advance one frame. `gathering`: show faint sparks while a trigger builds up."""
        rng = self.rng
        if active:
            self.level = min(1.0, self.level + dt / self.charge_s)
            new_state = ACTIVE if self.level >= 1.0 else CHARGING
        else:
            self.level = max(0.0, self.level - dt / self.fade_s)
            new_state = FADING if self.level > 0 else IDLE

        old = self.state
        if new_state != old:
            if new_state == CHARGING and old == IDLE:
                # Opening burst: a ring of sparks far out, rushing in.
                self.particles.spawn(rng, 70, r=(2.0, 3.3), spin=(1.5, 3.0), vr=(-4.2, -3.0),
                                     life=(0.9, 1.2), size=(1, 2.6), bright=(0.6, 1.0))
            elif new_state == ACTIVE:
                self.flash = 1.0
                self.particles.spawn(rng, 30, r=(0.9, 1.1), spin=(2, 5), vr=(2.0, 4.0),
                                     life=(0.3, 0.5), size=(1, 2.6), bright=(0.8, 1.0))
            elif new_state == FADING:
                self.particles.push_outward(rng, 1.5, 3.5)
                self.particles.spawn(rng, 35, r=(0.5, 1.0), spin=(2, 4), vr=(1.5, 3.5),
                                     life=(0.3, 0.6), size=(1, 2.6), bright=(0.6, 1.0))
            self.state = new_state

        def rate(per_s: float) -> int:
            return int(rng.poisson(per_s * dt))

        if gathering and not active:
            # Faint hint while a trigger is still building: something is gathering.
            self.particles.spawn(rng, rate(30), r=(1.5, 2.3), spin=(1.0, 2.0), vr=(-2.0, -1.2),
                                 life=(0.6, 0.9), size=(1, 1.8), bright=(0.4, 0.65))
        elif self.state == CHARGING:
            self.particles.spawn(rng, rate(110), r=(1.8, 3.0), spin=(1.5, 3.0), vr=(-4.5, -3.0),
                                 life=(0.6, 0.9), size=(1, 2.6), bright=(0.6, 1.0))
        elif self.state == ACTIVE:
            self.particles.spawn(rng, rate(40), r=(0.92, 1.08), spin=(4, 7), vr=(0.3, 1.3),
                                 life=(0.25, 0.55), size=(1, 2.2), bright=(0.6, 1.0))

        self.flash = max(0.0, self.flash - dt / 0.3)
        self.particles.step(dt)

    def kill(self) -> None:
        """Vanish instantly (e.g. the ball was thrown and is now drawn elsewhere)."""
        self.level = 0.0
        self.state = IDLE
        self.flash = 0.0
        self.particles = _Particles()

    @property
    def finished(self) -> bool:
        return self.state == IDLE and not len(self.particles)

    # -- drawing ------------------------------------------------------------
    def shape(self, t: float) -> tuple[float, float]:
        """(scale, intensity) of the ball for the current state."""
        if self.state == CHARGING:
            return ease_out_back(self.level), ease_out_cubic(min(1.0, self.level * 1.4))
        if self.state == ACTIVE:
            return 1.0 + 0.03 * math.sin(t * 14), 1.0
        if self.state == FADING:
            return 0.55 + 0.45 * self.level, self.level**1.3
        return 0.0, 0.0

    def draw(self, frame: np.ndarray, center, unit: float, t: float,
             scale: float | None = None, intensity: float | None = None, shadow: float = SHADOW) -> None:
        """Draw at `center` with full-size radius `unit` (pixels). `scale` and
        `intensity` override the state's own values (used by the thrown ball)."""
        if center is None or unit <= 1:
            return
        if self.level <= 0 and not len(self.particles) and scale is None:
            return
        own_scale, own_intensity = self.shape(t)
        scale = own_scale if scale is None else scale
        intensity = own_intensity if intensity is None else intensity
        R = unit * scale
        cx, cy = float(center[0]), float(center[1])

        # 1. Body
        if R >= 3 and intensity > 0:
            flicker = 0.94 + 0.06 * math.sin(t * 41) * math.sin(t * 17)
            radius = _bucket_radius(R)
            darken_under(frame, _body_shadow(radius), (cx, cy), shadow * min(1.0, intensity))
            blit_additive(frame, _body_sprite(radius), (cx, cy), intensity * flicker + self.flash * 0.7)

        # 2-5. Dynamic layer, sized to whatever reaches farthest out.
        ribbon_out = self._ribbon_outer() if self.ribbons else 0.0
        shock_r = R * (1.0 + 1.8 * (1.0 - self.flash)) if self.flash > 0 else 0.0
        reach = max(R * 1.4, unit * (self.particles.max_r + 0.2), shock_r + 6, R * (ribbon_out + 0.3))
        S = int(reach) + 6
        # Only the part of that box that's on screen: a hand close to the camera
        # makes a huge box, and blurring off-screen pixels is wasted work.
        fh, fw = frame.shape[:2]
        x0, y0 = max(0, int(cx) - S), max(0, int(cy) - S)
        x1, y1 = min(fw, int(cx) + S), min(fh, int(cy) + S)
        if x1 <= x0 or y1 <= y0:
            return
        layer = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint8)
        c = (cx - x0, cy - y0)  # ball center in layer coordinates
        if R >= 3 and intensity > 0:
            if self.ribbons and self.state in (CHARGING, ACTIVE):
                self._draw_ribbons(layer, c, R, t, intensity, ribbon_out)
            self._draw_streaks(layer, c, R, t, intensity)
            self._draw_rings(layer, c, R, t, intensity)
        if self.flash > 0:
            cv2.circle(layer, (int(c[0] * 16), int(c[1] * 16)), int(shock_r * 16),
                       scale_color((255, 250, 235), self.flash), max(1, int(1 + 4 * self.flash)), cv2.LINE_AA, 4)
        self.particles.draw(layer, c, unit)
        layer = bloom(layer, sigma=max(2.0, R * 0.08), strength=1.4)
        layer = cv2.multiply(layer, (*TINT, 0.0))
        frame[y0:y1, x0:x1] = cv2.add(frame[y0:y1, x0:x1], layer)

    def _ribbon_outer(self) -> float:
        """How far out (in ball radii) the wind ribbons start: wide early in the
        charge, pulled in tight once it's full."""
        return 1.5 + 1.8 * (1.0 - self.level) if self.state == CHARGING else 1.55

    def _draw_ribbons(self, layer, c, R, t, intensity, outer) -> None:
        """Translucent wind bands spiralling into the ball, seen slightly from
        above (flattened vertically), like wind wrapping around a held palm."""
        s = np.linspace(0.0, 1.0, 36, dtype=np.float32)
        thick = max(2, int(R * 0.13))
        for rb in self.ribbons:
            radius = R * (1.02 + (outer - 1.02) * (1.0 - s))
            angle = rb["phase"] - SPIN * rb["speed"] * t + 2.6 * (1.0 - s)
            x = np.cos(angle) * radius
            y = np.sin(angle) * radius * 0.42
            # A small per-ribbon tilt so they don't all lie in one plane.
            xr = x * math.cos(rb["tilt"]) - y * math.sin(rb["tilt"])
            yr = x * math.sin(rb["tilt"]) + y * math.cos(rb["tilt"])
            pts = (np.stack([c[0] + xr, c[1] + yr], axis=-1) * 16).astype(np.int32)
            # Brighter toward the ball, fading at the far end.
            for a, b, k in ((0, 12, 0.45), (11, 24, 0.75), (23, 36, 1.0)):
                color = scale_color(RIBBON, rb["bright"] * k * intensity)
                cv2.polylines(layer, [pts[a:b]], False, color, thick, cv2.LINE_AA, 4)

    def _draw_streaks(self, layer, c, R, t, intensity) -> None:
        st = self.streaks
        s = np.linspace(0.0, 1.0, 20, dtype=np.float32)[None, :]                    # (1, 20)
        radius = R * (st["r_in"][:, None] + (st["r_out"] - st["r_in"])[:, None] * s)  # (K, 20)
        angle = st["phase"][:, None] + SPIN * st["speed"][:, None] * t + st["twist"][:, None] * s
        xs = c[0] + np.cos(angle) * radius
        ys = c[1] + np.sin(angle) * radius
        pts = (np.stack([xs, ys], axis=-1) * 16).astype(np.int32)                     # (K, 20, 2)
        line_scale = max(1.0, R / 70)  # thicker lines on a bigger ball
        for i in range(len(pts)):
            color = scale_color(STREAK, st["bright"][i] * intensity)
            cv2.polylines(layer, [pts[i]], False, color, max(1, round(st["thick"][i] * line_scale)), cv2.LINE_AA, 4)

    def _draw_rings(self, layer, c, R, t, intensity) -> None:
        center = (int(c[0] * 16), int(c[1] * 16))
        for ring in self.rings:
            major = R * 1.06
            minor = major * (0.15 + 0.85 * abs(math.sin(ring["squash_phase"] + t * ring["squash_speed"])))
            start = (t * ring["arc_speed"]) % 360
            cv2.ellipse(layer, center, (int(major * 16), int(minor * 16)),
                        ring["tilt"] + t * ring["tilt_speed"], start, start + ring["extent"],
                        scale_color(RING, 0.75 * intensity), max(2, round(R / 45)), cv2.LINE_AA, 4)


class _Orb:
    """The solo Rasengan for one hand: trigger, smoothing, label, and a RasenganFX."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.trigger = HoldTrigger(hold_s=HOLD_S, release_s=0.15, grace_s=0.1)
        # Position: smooth when still, responsive on fast moves (beta is per px/s).
        self.pos_filter = OneEuroFilter(min_cutoff=1.5, beta=0.02)
        self.size_filter = OneEuroFilter(min_cutoff=0.8, beta=0.004)
        self.center: np.ndarray | None = None   # middle of the hand (for tracking)
        self.size = 0.0
        self.ball_filter = OneEuroFilter(min_cutoff=1.5, beta=0.02)
        self.ball_pos: np.ndarray | None = None  # where the ball floats, above the hand
        self.reading: PalmReading | None = None
        self.last_seen = -1e9
        self.label_vote: float | None = None
        self.fx = RasenganFX(rng)
        self.trail = WindTrail(rng)

    @property
    def state(self) -> str:
        return self.fx.state

    def vote_label(self, hand: Hand) -> str:
        """The hand's Left/Right label, smoothed over time.

        MediaPipe's label can flip for a frame or two on the same physical hand,
        and the palm-facing test depends on it. A tracked hand doesn't change
        which hand it is, so its label only changes after many frames agree.
        """
        signed = hand.score if hand.handedness == "Right" else -hand.score
        if self.label_vote is None:
            self.label_vote = signed
        else:
            self.label_vote = LABEL_STICKINESS * self.label_vote + (1 - LABEL_STICKINESS) * signed
        return "Right" if self.label_vote >= 0 else "Left"

    @property
    def label(self) -> str:
        if self.label_vote is None:
            return "?"
        return "Right" if self.label_vote >= 0 else "Left"

    def observe(self, reading: PalmReading | None, t: float) -> None:
        self.reading = reading
        self.trigger.update(reading is not None and reading.is_palm_up, t)
        if reading is None:
            return
        if t - self.last_seen > 0.4:  # hand came back after a gap: don't glide from the old spot
            self.pos_filter.reset()
            self.size_filter.reset()
            self.ball_filter.reset()
        self.center = self.pos_filter(reading.hold_point if reading.hold_point is not None else reading.center, t)
        self.size = self.size_filter(reading.size, t)
        if reading.points is not None:
            self.ball_pos = self.ball_filter(float_point(reading.points, reading.size * RADIUS_PER_HAND), t)
        self.last_seen = t

    def step(self, t: float, dt: float) -> None:
        gathering = self.trigger.progress > 0 and self.reading is not None
        self.fx.step(t, dt, self.trigger.active, gathering=gathering)

    @property
    def finished(self) -> bool:
        return self.fx.finished and self.trigger.progress == 0

    def ball_center(self, t: float) -> np.ndarray | None:
        """The ball hovers above the hand rather than sitting in the palm."""
        pos = self.ball_pos if self.ball_pos is not None else self.center
        if pos is None:
            return None
        radius = self.size * RADIUS_PER_HAND
        center = pos + bob(radius, t)
        center[1] = max(center[1], 0.85 * radius)  # hand near the top: stay on screen
        return center

    def draw(self, frame: np.ndarray, t: float, skin: np.ndarray | None = None) -> None:
        # Layers, back to front: you -> the ball -> your hand (only while it's seen).
        points = self.reading.points if self.reading is not None else None
        grab = grab_hand(frame, points, self.size) if self.fx.level > 0 else None
        center = self.ball_center(t)
        radius = self.size * RADIUS_PER_HAND
        if self.fx.level > 0 and center is not None:
            self.trail.push(t, center)
            self.trail.draw(frame, t, radius, strength=self.fx.level)
        else:
            self.trail.clear()
        self.fx.draw(frame, center, radius, t)
        restore_hand(frame, grab, points, self.size, skin=skin)

    def debug_line(self, label: str) -> str:
        rd = self.reading
        if rd is None:
            return f"{label}: not seen  [{self.state}]"
        fingers = "".join(ch if rd.fingers[name] else "." for ch, name in
                          zip("TIMRP", ("thumb", "index", "middle", "ring", "pinky")))
        return (f"{label}: fingers {fingers}  facing {rd.facing:+.2f}  up {rd.up:+.2f}  depth {rd.curl_z:+.2f}  "
                f"palm-up {'YES' if rd.is_palm_up else 'no '}  hold {self.trigger.progress:4.0%}  "
                f"[{self.state}]")

    def draw_debug(self, frame: np.ndarray) -> None:
        if self.center is None or self.reading is None:
            return
        cx, cy = int(self.center[0]), int(self.center[1])
        cv2.drawMarker(frame, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 14, 2)
        r = int(self.size * RADIUS_PER_HAND)
        cv2.circle(frame, (cx, cy), r, (0, 200, 255), 1, cv2.LINE_AA)
        p = self.trigger.progress
        if 0 < p < 1:  # hold progress as a filling arc
            cv2.ellipse(frame, (cx, cy), (r + 8, r + 8), -90, 0, 360 * p, (0, 255, 255), 3, cv2.LINE_AA)


def after_forming(form_len: float, form_t: float | None, t: float, overlap: float = 0.35) -> float:
    """0 while a forming sound is playing, rising to 1 over its last `overlap` seconds."""
    if form_t is None or form_len <= 0:
        return 1.0
    return float(np.clip((t - form_t - (form_len - overlap)) / overlap, 0.0, 1.0))


class Rasengan(Power):
    name = "Rasengan"
    hint = "Rasengan: open palm turned up, hold ~0.5 s; close it or turn it to release"

    def __init__(self, seed: int | None = None, segmenter=None, hand_layer: bool = True) -> None:
        self.rng = np.random.default_rng(seed)
        self._orbs: list[_Orb] = []
        self._t: float | None = None
        _reference_sprite()  # build the ball image now, not on the first trigger
        # The skin mask (from the person segmenter) gives the exact outline of the
        # hand to draw in front of the ball. Without the model, a landmark-drawn
        # hand shape is used instead.
        self._segmenter = segmenter
        self._hand_layer = hand_layer
        self._submitted = False
        self.skin: np.ndarray | None = None

    def _get_segmenter(self):
        if self._segmenter is None and self._hand_layer:
            try:
                from utils.segmentation import PersonSegmenter
                self._segmenter = PersonSegmenter(refine=False)
            except FileNotFoundError:
                self._hand_layer = False
        return self._segmenter

    def _ball_showing(self) -> bool:
        return any(o.fx.level > 0 or o.trigger.progress > 0 for o in self._orbs)

    def prepare(self, frame: np.ndarray, t: float | None = None) -> None:
        # Only pay for segmentation while a ball is (about to be) on screen.
        self._submitted = False
        if self._ball_showing() and self._get_segmenter() is not None:
            self._segmenter.submit(frame, int(self.now(t) * 1000))
            self._submitted = True

    def close(self) -> None:
        if self._segmenter is not None and hasattr(self._segmenter, "close"):
            self._segmenter.close()
            self._segmenter = None

    def reset(self) -> None:
        self._orbs.clear()
        if self._t is not None:
            self.sound.stop_loops(self._t)
        self._t = None

    def update(self, hands: list[Hand], frame: np.ndarray, t: float | None = None) -> None:
        t = self.now(t)
        dt = 1 / 30 if self._t is None else min(0.1, max(1e-3, t - self._t))
        self._t = t
        self.skin = None
        if self._submitted:
            self._segmenter.collect(frame, int(t * 1000))
            self.skin = self._segmenter.skin
            self._submitted = False

        # Match each hand to the orb nearest to it (tracking by position, not by
        # MediaPipe's Left/Right label, which can flip from frame to frame).
        unmatched = [o for o in self._orbs if o.center is not None]
        for hand in hands:
            c, size = palm_center(hand), hand_size(hand)
            best, best_d = None, max(1.5 * size, 80.0)
            for orb in unmatched:
                d = distance(orb.center, c)
                if d < best_d:
                    best, best_d = orb, d
            if best is None:
                best = _Orb(self.rng)
                self._orbs.append(best)
            else:
                unmatched.remove(best)
            label = best.vote_label(hand)
            best.observe(read_palm(replace(hand, handedness=label)), t)

        for orb in unmatched:
            orb.observe(None, t)
        for orb in list(self._orbs):
            orb.step(t, dt)
            self._sounds(orb, t)
            if orb.finished and t - orb.last_seen > 1.0:
                self._orbs.remove(orb)

    def _sounds(self, orb: "_Orb", t: float) -> None:
        """The forming sound as it appears, then the whir while it's out, a falling
        whoosh when you let go. The whir waits for the forming sound to finish
        (it can be a few seconds long if it's your own file in sounds/)."""
        state, level = orb.fx.state, orb.fx.level
        heard = getattr(orb, "heard", IDLE)
        form_key = ("form", id(orb))
        if state != heard:
            if state == CHARGING and heard in (IDLE, FADING):
                self.sound.play("charge", t, gain=0.9, key=form_key)
                orb.form_t = t
            elif state == FADING and heard in (CHARGING, ACTIVE):
                self.sound.cut(form_key, t)
                orb.form_t = None
                self.sound.play("release", t, gain=0.5 * max(level, 0.4))
            orb.heard = state
        whir = level * after_forming(self.sound.length("charge"), getattr(orb, "form_t", None), t)
        self.sound.loop(id(orb), "rasengan_loop", t, gain=whir, rate=0.85 + 0.15 * level)

    def draw(self, frame: np.ndarray) -> None:
        if self._t is None:
            return
        for orb in self._orbs:
            orb.draw(frame, self._t, self.skin)

    def debug_lines(self) -> list[str]:
        lines = [self.hint]
        for orb in sorted(self._orbs, key=lambda o: o.label):
            lines.append(orb.debug_line(orb.label))
        return lines

    def readout(self) -> list[str]:
        lines = []
        for orb in sorted(self._orbs, key=lambda o: o.label):
            name = orb.label.lower()
            if orb.fx.level > 0:
                lines.append(f"> rasengan[{name}].charge = {orb.fx.level:.2f}")
            elif orb.trigger.progress > 0:
                lines.append(f"> rasengan[{name}]: holding {orb.trigger.progress:.0%}")
        return lines or ["> rasengan: waiting for palm up"]

    def draw_debug(self, frame: np.ndarray) -> None:
        for orb in self._orbs:
            orb.draw_debug(frame)
