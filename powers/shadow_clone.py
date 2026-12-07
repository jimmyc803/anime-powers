"""Shadow Clone Rasengan: the reel-01 scene.

Make the Shadow Clone seal -> a clone of you pops out of a smoke cloud beside you
-> hold your palm out toward it and it helps you charge a big Rasengan -> thrust
your palm at the camera to fire it -> whiteout, shockwave, the clone vanishes.

Keys (handled here): space = do the next beat now (backup for any gesture),
0 = reset the scene.

The scene is a state machine. Each state lasts a fixed time or waits for a
gesture; `self.state` and `self.state_t` (seconds since it started) drive
every effect, so timings are easy to tune in one place (TIMING below).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from powers.base import Power
from powers.rasengan import ACTIVE as BALL_ACTIVE
from powers.rasengan import RasenganFX, after_forming
from utils import fx
from utils.clone import CloneCompositor
from utils.gestures import HoldTrigger, ThrustDetector, bob, distance, float_point, read_palm, read_shadow_clone_sign
from utils.glow import blit_additive, ease_out_cubic
from utils.smoke import SmokePoof
from utils.occlusion import grab_hand, restore_hand
from utils.smoothing import OneEuroFilter
from utils.tracker import Hand
from utils.trail import WindTrail

IDLE, SUMMON, READY, CHARGING, FULL, FIZZLE, SHOT, IMPACT, DISMISS = (
    "idle", "summon", "ready", "charging", "full", "fizzle", "shot", "impact", "dismiss")

TIMING = {
    "sign_hold": 0.35,     # seal held this long to summon
    "summon": 0.75,        # smoke + clone appearing
    "clone_in": (0.12, 0.42),  # clone fades in between these times (under the smoke)
    "palm_hold": 0.4,      # open palm held this long to start charging
    "charge": 2.4,         # charge-up length
    "palm_lost_charge": 0.6,  # palm missing this long while charging -> fizzle
    "palm_lost_full": 0.9,
    "shot": 0.42,          # ball flying into the lens
    "impact": 1.5,         # whiteout + shockwave, clone poofs out during it
    "clone_out_at": 0.55,  # when (into the impact) the clone vanishes
    "dismiss": 0.9,
}
BALL_PER_HAND = 0.85       # big Rasengan radius as a fraction of hand size (solo is 0.62)
WHITEOUT_TINT = (255, 246, 234)  # BGR: white with a hint of blue


def _smoothstep(a: float, b: float, x: float) -> float:
    if b <= a:
        return 1.0 if x >= b else 0.0
    u = min(max((x - a) / (b - a), 0.0), 1.0)
    return u * u * (3 - 2 * u)


class ShadowCloneRasengan(Power):
    name = "Shadow Clone Rasengan"
    hint = "Shadow Clone: cross index+middle fingers into a + (space = next beat, 0 = reset)"

    def __init__(self, seed: int | None = None, clone_mode: str = "mirror", segmenter=None) -> None:
        self.rng = np.random.default_rng(seed)
        if segmenter is None:  # injectable for tests; otherwise load the model now
            from utils.segmentation import PersonSegmenter
            segmenter = PersonSegmenter()  # raises FileNotFoundError if the model is missing
        self._segmenter = segmenter
        self.clone = CloneCompositor(delay_s=0.25, mode=clone_mode)
        self.smoke = SmokePoof(self.rng)
        self.ball = RasenganFX(self.rng, streaks=42, ribbons=6, charge_s=TIMING["charge"], fade_s=0.5, thin=True)
        self.trail = WindTrail(self.rng, streaks=34)
        self.sign_trigger = HoldTrigger(hold_s=TIMING["sign_hold"], release_s=0.2, grace_s=0.12)
        self.palm_trigger = HoldTrigger(hold_s=TIMING["palm_hold"], release_s=0.25, grace_s=0.12)
        self.thrust = ThrustDetector(window_s=0.3, growth=1.3)
        self.pos_filter = OneEuroFilter(min_cutoff=1.5, beta=0.02)
        self.size_filter = OneEuroFilter(min_cutoff=0.8, beta=0.004)
        self.reset()

    # -- lifecycle ------------------------------------------------------------
    def reset(self) -> None:
        self.state = IDLE
        self.state_t = 0.0
        self._t: float | None = None
        self._advance = False
        self._sign_was_active = False
        self._clone_poofed = False
        self._key_charge = False   # charge started with space: don't fizzle for lack of a palm
        self.sign = read_shadow_clone_sign([])
        self.mask: np.ndarray | None = None
        self.skin: np.ndarray | None = None  # hands/arms (segmenter), to layer the hand over the ball
        self.palm = None            # (center, size) of the hand holding the ball, raw
        self.palm_points = None     # its landmarks, to keep the fingers in front of the ball
        self.palm_seen_t = -1e9
        self.ball_center: np.ndarray | None = None
        self.ball_size = 0.0
        self.visibility = 0.0       # clone opacity 0..1
        self.flash = 0.0
        self.flash_at: tuple[float, float] | None = None
        self.shot_from: tuple[np.ndarray, float] | None = None
        self.impact_center = None
        self.shake_amp = 0.0
        self.frame_size: tuple[int, int] | None = None
        self.clone.clear()
        self.smoke.clear()
        self.ball.kill()
        self.sign_trigger.reset()
        self.palm_trigger.reset()
        self.thrust.reset()
        self.pos_filter.reset()
        self.size_filter.reset()

    def prepare(self, frame: np.ndarray, t: float | None = None) -> None:
        # Segmentation is the slow part (~15 ms): start it now, while hands are tracked.
        if hasattr(self.segmenter, "submit"):
            self.segmenter.submit(frame, int(self.now(t) * 1000))

    def close(self) -> None:
        if self._segmenter is not None and hasattr(self._segmenter, "close"):
            self._segmenter.close()
            self._segmenter = None

    @property
    def segmenter(self):
        if self._segmenter is None:
            from utils.segmentation import PersonSegmenter
            self._segmenter = PersonSegmenter()
        return self._segmenter

    def on_key(self, key: int) -> bool:
        if key == ord(" "):
            self._advance = True
            return True
        if key == ord("0"):
            self.reset()
            return True
        return False

    def _go(self, state: str) -> None:
        self.state = state
        self.state_t = 0.0
        self._sound_for(state)

    def _sound_for(self, state: str) -> None:
        t = self._t
        if t is None:
            return
        if state != CHARGING and getattr(self, "_form_t", None) is not None:
            if state != FULL or t - self._form_t < self.sound.length("charge_big") - 0.35:
                self.sound.cut("form-big", t)  # let go, fizzled or skipped: stop the build-up
            self._form_t = None
        if state == SUMMON:      # the seal locks in, then the smoke bursts
            self.sound.play("seal", t, gain=0.6)
            self.sound.play("poof", t, gain=0.5, delay=0.08)
        elif state == CHARGING:
            self.sound.play("charge_big", t, gain=1.2, key="form-big")
            self._form_t = t
        elif state == FULL:
            self.sound.play("full", t, gain=0.6)
        elif state == FIZZLE:
            self.sound.play("fizzle", t, gain=0.8)
        elif state == SHOT:
            self.sound.play("fire", t, gain=0.9)
            self.sound.play("shout", t, gain=1.0)   # your voice line, if sounds/ has one
        elif state == IMPACT:
            self.sound.play("boom", t, gain=1.0)
        elif state == DISMISS:
            self.sound.play("poof", t, gain=0.45)

    # -- per-frame logic ------------------------------------------------------
    def update(self, hands: list[Hand], frame: np.ndarray, t: float | None = None) -> None:
        t = self.now(t)
        dt = 1 / 30 if self._t is None else min(0.1, max(1e-3, t - self._t))
        self._t = t
        self.state_t += dt
        h, w = frame.shape[:2]
        self.frame_size = (w, h)
        advance, self._advance = self._advance, False

        # The person mask and a history of frames are needed for the clone, which
        # appears ~0.25 s "late", so keep them running in every state.
        self.mask = self.segmenter.collect(frame, int(t * 1000)) if hasattr(self.segmenter, "collect") \
            else self.segmenter.segment(frame, int(t * 1000))
        self.skin = getattr(self.segmenter, "skin", None)
        self.clone.push(t, frame, self.mask, hands)

        self.sign = read_shadow_clone_sign(hands)
        sign_on = self.sign_trigger.update(self.sign.is_sign, t)
        sign_fired = sign_on and not self._sign_was_active  # rising edge only
        self._sign_was_active = sign_on

        self._track_palm(hands, t)
        palm_ready = self.palm_trigger.update(self.palm is not None, t)
        thrust = self.thrust.update(self.palm[1] if self.palm is not None else None, t)

        s = self.state
        if s == IDLE:
            if (sign_fired or advance) and self.clone.place(self.mask):
                self._start_summon()
        elif s == SUMMON:
            if self.state_t >= TIMING["summon"]:
                self._go(READY)
        elif s == READY:
            if sign_fired:
                self._start_dismiss()
            elif palm_ready or advance:
                self._key_charge = self.palm is None
                if self.palm is None:  # space with no palm: charge where the clone's hands meet yours
                    self._fallback_palm()
                self._go(CHARGING)
        elif s == CHARGING:
            if self.ball.state == BALL_ACTIVE:
                self._go(FULL)
                self.shake_amp = 2.0
                self.thrust.reset()  # growth during the charge must not count as a thrust
            elif advance:  # space while charging: skip to full power
                self.ball.level = 0.999
                self.palm_seen_t = t
            elif not self._key_charge and t - self.palm_seen_t > TIMING["palm_lost_charge"]:
                self._go(FIZZLE)
        elif s == FULL:
            if thrust or advance:
                self._start_shot()
            elif not self._key_charge and t - self.palm_seen_t > TIMING["palm_lost_full"]:
                self._go(FIZZLE)
        elif s == FIZZLE:
            if self.ball.finished:
                self._key_charge = False
                self._go(READY)
        elif s == SHOT:
            if self.state_t >= TIMING["shot"]:
                self._start_impact()
        elif s == IMPACT:
            if self.state_t >= TIMING["clone_out_at"] and not self._clone_poofed and self.clone.bbox:
                self.smoke.burst(self.clone.bbox, count=30, power=0.8, shy_dir=-self.clone.side)
                self._clone_poofed = True
                self.sound.play("poof", t, gain=0.35)
            if self.state_t >= TIMING["impact"]:
                self._finish()
        elif s == DISMISS:
            if self.state_t >= TIMING["dismiss"]:
                self._finish()

        # Ball: charging while CHARGING/FULL, fading otherwise (it's drawn by the
        # shot code once thrown).
        if self.state not in (SHOT, IMPACT):
            self.ball.step(t, dt, self.state in (CHARGING, FULL))
        self._update_visibility()
        # The big ball's whir: deeper than the solo Rasengan, until it hits.
        held = self.ball.level if self.state in (CHARGING, FULL, FIZZLE, SHOT, READY) else 0.0
        held *= after_forming(self.sound.length("charge_big"), getattr(self, "_form_t", None), t)
        self.sound.loop("big", "rasengan_loop", t, gain=1.2 * held, rate=0.8 + 0.12 * held)
        self.smoke.step(dt)
        self.flash = max(0.0, self.flash - dt / 0.18)
        self.shake_amp *= math.exp(-dt * (5.0 if self.state == IMPACT else 1.0))
        if self.state == FULL:
            self.shake_amp = max(self.shake_amp, 1.6)

    def _track_palm(self, hands: list[Hand], t: float) -> None:
        """Pick the open hand holding the ball: the one it was in last frame if
        it's still there (so it can't hop between two open hands), otherwise the
        open hand nearest the clone."""
        candidates = []
        for hand in hands:
            r = read_palm(hand)
            if all(r.fingers[f] for f in ("index", "middle", "ring", "pinky")):
                candidates.append(r)
        if not candidates:
            self.palm = None
            self.palm_points = None
            return
        prev = self.palm
        r = None
        if prev is not None:
            near = [c for c in candidates if distance(c.center, prev[0]) < 1.2 * max(prev[1], 30)]
            if near:
                r = min(near, key=lambda c: distance(c.center, prev[0]))
        if r is None:
            if self.clone.mirror_x is not None:  # nearest to the mirror line
                r = min(candidates, key=lambda c: abs(c.center[0] - self.clone.mirror_x))
            elif self.clone.placed and self.clone.bbox:
                mid = (self.clone.bbox[0] + self.clone.bbox[2]) / 2
                r = min(candidates, key=lambda c: abs(c.center[0] - mid))
            else:
                r = max(candidates, key=lambda c: c.size)
            if prev is not None:
                self.thrust.reset()  # switched hands: their sizes aren't comparable
        self.palm = (r.center, r.size)
        if t - self.palm_seen_t > 0.4:
            self.pos_filter.reset()
            self.size_filter.reset()
        self.palm_seen_t = t
        self.palm_points = r.points
        # The ball floats clear above the hand, over the highest fingertip.
        target = float_point(r.points, r.size * BALL_PER_HAND)
        self.ball_size = self.size_filter(r.size, t)
        radius = self.ball_size * BALL_PER_HAND
        self.ball_center = self.pos_filter(target, t) + bob(radius, t)
        self.ball_center[1] = max(self.ball_center[1], 0.85 * radius)  # stay on screen

    def _fallback_palm(self) -> None:
        w, h = self.frame_size
        x = self.clone.mirror_x if self.clone.mirror_x is not None else w / 2
        self.ball_center = np.array([x, h * 0.62])
        self.ball_size = max(self.ball_size, h * 0.16)
        self.palm_seen_t = self._t or 0.0

    # -- transitions ----------------------------------------------------------
    def _start_summon(self) -> None:
        self._go(SUMMON)
        box = self.clone.clone_extent_box(self.mask)
        if box:
            self.smoke.burst(box, count=40, power=1.0, shy_dir=-self.clone.side)
            self.flash = 1.0
            self.flash_at = ((box[0] + box[2]) / 2, box[1] + 0.45 * (box[3] - box[1]))

    def _start_dismiss(self) -> None:
        self._go(DISMISS)
        self.palm_trigger.reset()
        self.thrust.reset()
        if self.clone.bbox:
            self.smoke.burst(self.clone.bbox, count=32, power=0.85, shy_dir=-self.clone.side)

    def _start_shot(self) -> None:
        self._go(SHOT)
        self.shot_from = (self.ball_center.copy(), self.ball_size * BALL_PER_HAND)
        self.ball.kill()

    def _start_impact(self) -> None:
        self._go(IMPACT)
        self._clone_poofed = False
        w, h = self.frame_size
        self.impact_center = (w * 0.5, h * 0.5)
        self.shake_amp = 26.0

    def _finish(self) -> None:
        self.clone.clear()
        self.visibility = 0.0
        self._key_charge = False
        self.palm_trigger.reset()
        self.thrust.reset()
        self._go(IDLE)

    def _update_visibility(self) -> None:
        s, st = self.state, self.state_t
        if s == SUMMON:
            a, b = TIMING["clone_in"]
            self.visibility = _smoothstep(a, b, st)
        elif s in (READY, CHARGING, FULL, FIZZLE, SHOT):
            self.visibility = 1.0
        elif s == IMPACT:
            out = TIMING["clone_out_at"]
            self.visibility = 1.0 - _smoothstep(out + 0.05, out + 0.25, st)
        elif s == DISMISS:
            self.visibility = 1.0 - _smoothstep(0.08, 0.3, st)
        else:
            self.visibility = 0.0

    # -- drawing --------------------------------------------------------------
    def draw(self, frame: np.ndarray) -> None:
        if self._t is None:
            return
        t, s, st = self._t, self.state, self.state_t

        # 1. The clone, behind you.
        if self.visibility > 0 and self.mask is not None:
            self.clone.compose(frame, self.mask, t, self.visibility)

        # Layers: you -> energy streams and ball -> your hand (put back at the end of step 3).
        holding = s in (CHARGING, FULL, FIZZLE) and self.palm_points is not None
        grab = grab_hand(frame, self.palm_points, self.ball_size) if holding else None

        # 2. Energy streaming from the clone's hands into the ball.
        if s in (CHARGING, FULL) and self.ball_center is not None:
            strength = ease_out_cubic(min(1.0, self.ball.level * 1.6)) * (0.8 if s == FULL else 1.0)
            for i, ch in enumerate(self._clone_palms(t)):
                if distance(ch, self.ball_center) < 4.0 * max(self.ball_size, 40):
                    fx.energy_stream(frame, ch, self.ball_center, t, strength, strands=3, seed=i + 1,
                                     width=max(2.0, self.ball_size * 0.035))

        # 3. The ball above your hand, with a wind trail when it moves.
        if s in (CHARGING, FULL, FIZZLE, READY) and self.ball_center is not None:
            radius = self.ball_size * BALL_PER_HAND
            self.trail.push(t, self.ball_center)
            self.trail.draw(frame, t, radius, strength=self.ball.level)
            self.ball.draw(frame, self.ball_center, radius, t)
        else:
            self.trail.clear()
        restore_hand(frame, grab, self.palm_points, self.ball_size, skin=self.skin)

        # 4. Smoke around the clone (behind you, like the clone), plus a flash inside it.
        self.smoke.draw(frame, behind=self.mask)
        if self.flash > 0 and self.flash_at is not None:
            self._draw_flash(frame, self.flash_at, self.flash)

        # 5. Full power: anime focus lines closing in on the ball.
        if s == FULL and self.ball_center is not None:
            pulse = 0.34 + 0.1 * math.sin(t * 9)
            fx.focus_lines(frame, self.ball_center, pulse * min(1.0, st / 0.25), self.rng,
                           count=60, inner=(0.62, 0.9))

        # 6. The shot and the impact.
        if s == SHOT:
            self._draw_shot(frame, t, st)
        elif s == IMPACT:
            self._draw_impact(frame, t, st)

        # 7. Camera shake last, so it moves everything together.
        if self.shake_amp > 0.3:
            fx.shake(frame, self.rng.normal(0, self.shake_amp), self.rng.normal(0, self.shake_amp * 0.7))

    def _clone_palms(self, t: float) -> list[np.ndarray]:
        return [read_palm(h).center for h in self.clone.clone_hands(t)]

    def _draw_flash(self, frame: np.ndarray, at, amount: float) -> None:
        w, h = self.frame_size
        blit_additive(frame, _radial_sprite(int(min(w, h) * 0.32)), at, amount)

    def _draw_shot(self, frame: np.ndarray, t: float, st: float) -> None:
        """The ball flies at the camera: it grows huge and heads for the screen center."""
        if self.shot_from is None:
            return
        w, h = self.frame_size
        start, unit0 = self.shot_from
        target = np.array([w / 2 + (start[0] - w / 2) * 0.25, h * 0.5])
        u = min(1.0, st / TIMING["shot"])
        def unit_at(uu: float) -> float:
            return unit0 * (1.0 + 13.0 * (uu * uu) ** 1.15)  # accelerating toward the lens

        # Draw the giant ball on a small canvas, then scale it up: it's a blur
        # anyway, and a full-size ball would be a 3000-pixel sprite.
        canvas_scale = min(0.35, 200.0 / unit_at(u))
        cw, ch = max(8, int(w * canvas_scale)), max(8, int(h * canvas_scale))
        canvas = np.zeros((ch, cw, 3), np.uint8)
        # A few ghost copies along the path read as motion blur.
        for k, lag in enumerate((0.16, 0.08, 0.0)):
            uu = max(0.0, u - lag)
            c = start + (target - start) * ease_out_cubic(uu)
            unit = unit_at(uu)
            inten = (0.22, 0.38, 0.85)[k]
            self.ball.draw(canvas, c * canvas_scale, unit * canvas_scale, t, scale=1.0,
                           intensity=inten, shadow=0.0)
        canvas = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.add(frame, canvas, dst=frame)
        # The launch shockwave rolls out from your palm as you fire.
        if st < 0.32:
            k = st / 0.32
            fx.shockwave(frame, start, [(unit0 * (1.2 + 7.0 * ease_out_cubic(k)), 1.0 - k, 18 * (1 - 0.5 * k))])
        fx.focus_lines(frame, target, 0.75, self.rng, count=85, inner=(0.25, 0.55))
        if u > 0.75:  # the light starts to swallow the screen just before impact
            fx.whiteout(frame, (u - 0.75) / 0.25 * 0.8, tint=WHITEOUT_TINT)

    def _draw_impact(self, frame: np.ndarray, t: float, st: float) -> None:
        # White-out: solid for two frames, then a fast fade back to the room,
        # with wind streaks racing across as it clears.
        white = 1.0 if st < 0.06 else max(0.0, 1.0 - ease_out_cubic((st - 0.06) / 0.5))
        fx.whiteout(frame, white, tint=WHITEOUT_TINT)
        fx.impact_streaks(frame, t, max(0.0, 1.0 - st / 1.1), rng_seed=3)

    # -- debug / HUD ----------------------------------------------------------
    def prompt(self) -> str | None:
        return {
            IDLE: "Make the Shadow Clone sign (or press space)",
            READY: "Hold your palm out toward your clone",
            CHARGING: "Charging...",
            FULL: "Thrust your palm at the camera to fire!",
        }.get(self.state)

    def debug_lines(self) -> list[str]:
        lines = [self.hint, f"state: {self.state} ({self.state_t:4.1f}s)  clone: {self.visibility:.2f}",
                 self.sign.describe() + f"  hold {self.sign_trigger.progress:4.0%}"]
        if self.palm is not None:
            lines.append(f"palm: size {self.palm[1]:.0f}px  hold {self.palm_trigger.progress:4.0%}  "
                         f"thrust x{self.thrust.ratio:.2f} (fires at x{self.thrust.growth:.2f})")
        else:
            lines.append("palm: no open hand")
        return lines

    def readout(self) -> list[str]:
        lines = [f"> jutsu.state = {self.state}"]
        if self.state == IDLE:
            seen = "shadow clone" if self.sign.is_sign else "none"
            lines.append(f"> hand_sign: {seen}   held {self.sign_trigger.progress:.0%}")
        if self.visibility > 0:
            lines.append(f"> clone.opacity = {self.visibility:.2f}")
        if self.ball.level > 0:
            lines.append(f"> rasengan.charge = {self.ball.level:.2f}")
        return lines

    def draw_debug(self, frame: np.ndarray) -> None:
        h = frame.shape[0]
        if self.clone.mirror_x is not None:
            x = int(self.clone.mirror_x)
            for y in range(0, h, 24):
                cv2.line(frame, (x, y), (x, y + 12), (255, 0, 255), 2)
        if self.clone.bbox:
            x0, y0, x1, y1 = self.clone.bbox
            cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 0, 255), 1)
        if self.sign.center is not None:
            color = (0, 255, 0) if self.sign.is_sign else (0, 165, 255)
            cv2.drawMarker(frame, tuple(int(v) for v in self.sign.center), color, cv2.MARKER_TILTED_CROSS, 22, 2)
        if self.ball_center is not None and self.state in (READY, CHARGING, FULL):
            cv2.circle(frame, tuple(int(v) for v in self.ball_center),
                       int(self.ball_size * BALL_PER_HAND), (0, 200, 255), 1, cv2.LINE_AA)


_SPRITES: dict[int, np.ndarray] = {}


def _radial_sprite(r: int) -> np.ndarray:
    """Soft white-blue radial glow, for the flash inside the summoning smoke."""
    if r not in _SPRITES:
        yy, xx = np.mgrid[-r:r, -r:r].astype(np.float32)
        d = np.sqrt(xx * xx + yy * yy) / r
        g = np.clip(1 - d, 0, 1) ** 2
        _SPRITES[r] = np.clip(np.stack([g * 255, g * 250, g * 235], -1), 0, 255).astype(np.uint8)
    return _SPRITES[r]
