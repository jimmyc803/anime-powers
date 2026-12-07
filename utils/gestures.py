"""Gesture helpers: turn 21 raw landmarks into answers like "is this an open palm?".

Landmark layout (MediaPipe hand model):

    0 wrist
    1-4   thumb   (CMC, MCP, IP, TIP)
    5-8   index   (MCP, PIP, DIP, TIP)
    9-12  middle  (MCP, PIP, DIP, TIP)
    13-16 ring    (MCP, PIP, DIP, TIP)
    17-20 pinky   (MCP, PIP, DIP, TIP)

MCP = knuckle where the finger meets the palm, PIP = middle joint, TIP = fingertip.

Every check here is a *ratio* of distances, never a fixed pixel count, so it keeps
working whether your hand is close to the camera or far away.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from utils.tracker import Hand

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# (pip, tip) for the four fingers. The thumb is handled separately.
FINGERS = {
    "index": (INDEX_PIP, INDEX_TIP),
    "middle": (MIDDLE_PIP, MIDDLE_TIP),
    "ring": (RING_PIP, RING_TIP),
    "pinky": (PINKY_PIP, PINKY_TIP),
}
PALM_POINTS = [WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]

# A straight finger's tip is ~1.3x farther from the wrist than its middle joint;
# a curled one is closer than its middle joint (ratio < 1).
EXTENDED_RATIO = 1.15
# Palm-showing score (see palm_facing_score): about 1 for a palm square to the camera
# or turned straight up, about -0.5 to -1 for the back of the hand.
# Measured on real frames: palms held up or forward scored >= 0.32 (89 of 90),
# backs of hands <= 0.22 (21 of 21).
FACING_THRESHOLD = 0.28
# How much an upturned palm counts. Weighting "toward the camera" in as well keeps a
# palm-down hand that is tilted away from the camera (back showing) out.
UP_TOWARD_MIX = 0.5
# Rasengan only: how far the palm must point at the ceiling (the "up" part of the palm
# direction, 1 = straight up, 0 = sideways/toward the camera). 0.5 is about 30 degrees
# above level. Measured: palms held up as if holding a ball scored >= 0.58 (86 of 90);
# palms facing the camera scored about -0.1.
PALM_UP_THRESHOLD = 0.5


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """2D distance between two points (extra z coordinate is ignored)."""
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def landmark_distance(hand: Hand, i: int, j: int) -> float:
    return distance(hand.points[i], hand.points[j])


def hand_size(hand: Hand) -> float:
    """Wrist to middle knuckle, in pixels: a stable measure of how big the hand
    appears. It doesn't change when fingers bend, unlike the fingertip span."""
    return landmark_distance(hand, WRIST, MIDDLE_MCP)


HOLD_LIFT = 0.18  # how far toward the knuckles the palm anchor sits, in hand sizes
FLOAT_GAP = 0.25  # gap between the highest fingertip and the ball, in ball radii
TIPS = [4, 8, 12, 16, 20]


def hold_point(hand: Hand) -> np.ndarray:
    """The middle of the hand for tracking: the palm center, moved a little toward
    the knuckles (the plain center drifts toward the wrist when the hand tilts back)."""
    lift = hand.points[MIDDLE_MCP, :2] - hand.points[WRIST, :2]
    return palm_center(hand) + HOLD_LIFT * lift


def float_point(points: np.ndarray, radius: float, gap: float = FLOAT_GAP) -> np.ndarray:
    """Where a ball of `radius` floats over a hand: horizontally over the hand
    (between the palm and the fingertips), vertically clear above the hand's
    highest point, with a small gap, like it's held up by the hand's energy."""
    palm_x = float(points[PALM_POINTS, 0].mean())
    tips_x = float(points[TIPS, 0].mean())
    top = float(points[:, 1].min())
    return np.array([(palm_x + tips_x) / 2, top - radius * (1.0 + gap)], np.float32)


def bob(radius: float, t: float) -> np.ndarray:
    """A slow up-and-down drift so the floating ball feels weightless."""
    return np.array([0.0, -0.06 * radius * math.sin(t * 2.4)], np.float32)


def palm_center(hand: Hand) -> np.ndarray:
    """Average of the wrist and the four knuckles: the middle of the palm."""
    return hand.points[PALM_POINTS, :2].mean(axis=0)


def distance3d(a: np.ndarray, b: np.ndarray) -> float:
    """3D distance, using MediaPipe's depth estimate (z, in the same pixel scale as x)."""
    return float(np.linalg.norm(a[:3] - b[:3]))


def finger_extended(hand: Hand, pip: int, tip: int) -> bool:
    """Measured in 3D: a finger pointing at the camera looks short on screen but
    is still straight. (In 2D, 19 of 90 real upturned palms failed this check.)"""
    wrist = hand.points[WRIST]
    return distance3d(hand.points[tip], wrist) > EXTENDED_RATIO * distance3d(hand.points[pip], wrist)


def thumb_extended(hand: Hand) -> bool:
    """Thumb is out if its tip is farther from the pinky knuckle than its IP joint."""
    pinky = hand.points[PINKY_MCP]
    return distance(hand.points[THUMB_TIP], pinky) > 1.05 * distance(hand.points[THUMB_IP], pinky)


def palm_normal(hand: Hand) -> np.ndarray:
    """Unit vector pointing out of the palm, in camera space: x right, y down, z away
    from the camera (MediaPipe's depth convention).

    Two vectors from the wrist, one to the index knuckle and one to the pinky knuckle,
    span the palm; their 3D cross product is perpendicular to it. Which way is "out of
    the palm" flips between left and right hands, so the handedness label decides.
    """
    w = hand.points[WRIST, :3]
    c = np.cross(hand.points[INDEX_MCP, :3] - w, hand.points[PINKY_MCP, :3] - w)
    norm = float(np.linalg.norm(c))
    if norm < 1e-6:
        return np.zeros(3, np.float32)
    c = c / norm
    return -c if hand.handedness == "Right" else c


def palm_up_score(hand: Hand) -> float:
    """How much the palm points at the ceiling: 1 straight up, about 0 when it faces
    the camera or the side, negative when it faces down."""
    return -float(palm_normal(hand)[1])  # screen y grows downward


def palm_facing_score(hand: Hand) -> float:
    """Positive when the palm is showing: facing the camera *or* turned up (the way
    you'd hold a ball). Negative when the back of the hand shows or the palm faces down.

    From the front, an upturned palm is nearly edge-on, so a flat 2D test can't tell
    it from the back of the hand. The 3D palm direction can.
    """
    n = palm_normal(hand)
    toward = -float(n[2])  # palm pointing at the camera
    up = -float(n[1])      # palm pointing at the ceiling (screen y grows downward)
    return max(toward, up + UP_TOWARD_MIX * toward)


@dataclass
class PalmReading:
    """Everything a power might want to know about one hand, computed once per frame."""

    center: np.ndarray        # (x, y) pixels
    size: float               # wrist to middle knuckle, pixels
    fingers: dict[str, bool]  # index/middle/ring/pinky/thumb -> extended?
    facing: float             # palm_facing_score: > 0 when the palm shows (forward or up)
    is_open: bool             # all four fingers extended and the palm showing
    up: float = 0.0           # palm_up_score: 1 = palm to the ceiling, ~0 = facing the camera
    curl_z: float = 0.0       # see fingertip_depth_score; candidate palm-vs-back cue
    hold_point: np.ndarray | None = None  # where a held ball sits: palm center, nudged toward the knuckles
    points: np.ndarray | None = None      # the hand's 21 landmarks (pixels), for finger occlusion

    @property
    def is_palm_up(self) -> bool:
        """Open and turned up, the way you'd hold a ball (not just facing the camera)."""
        return self.is_open and self.up > PALM_UP_THRESHOLD

    @property
    def extended_count(self) -> int:
        return sum(self.fingers.values())


def fingertip_depth_score(hand: Hand) -> float:
    """How much closer to the camera the fingertips are than the knuckles, per hand size.

    Fingers naturally curl toward the palm side. So with the palm toward the camera
    the tips tend to be *closer* (positive score); showing the back of the hand they
    tend to be farther (negative). MediaPipe's z is a rough estimate, so this needs
    checking against real data before anything relies on it.
    """
    size = hand_size(hand)
    if size < 1e-6:
        return 0.0
    tips = hand.points[[INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP], 2]
    knuckles = hand.points[[INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP], 2]
    return float((knuckles - tips).mean() / size)


def read_palm(hand: Hand) -> PalmReading:
    fingers = {name: finger_extended(hand, pip, tip) for name, (pip, tip) in FINGERS.items()}
    fingers["thumb"] = thumb_extended(hand)
    facing = palm_facing_score(hand)
    # The thumb is ignored for "open": seen from the front it is often foreshortened
    # and its reading is unreliable. Four straight fingers is the clear signal.
    four_out = all(fingers[name] for name in FINGERS)
    return PalmReading(
        center=palm_center(hand),
        size=hand_size(hand),
        fingers=fingers,
        facing=facing,
        is_open=four_out and facing > FACING_THRESHOLD,
        up=palm_up_score(hand),
        curl_z=fingertip_depth_score(hand),
        hold_point=hold_point(hand),
        points=hand.points,
    )


def is_open_palm(hand: Hand) -> bool:
    return read_palm(hand).is_open


class HoldTrigger:
    """Turns a flickery per-frame True/False into a steady on/off with timing.

    - Turns ON once the condition has held for `hold_s` seconds.
    - Turns OFF only after the condition has been false for `release_s` seconds,
      so a single missed detection frame doesn't kill the effect.
    - While building up, gaps shorter than `grace_s` don't reset the timer.
    """

    def __init__(self, hold_s: float = 0.5, release_s: float = 0.15, grace_s: float = 0.1) -> None:
        self.hold_s = hold_s
        self.release_s = release_s
        self.grace_s = grace_s
        self.active = False
        self._on_since: float | None = None
        self._off_since: float | None = None
        self._t = 0.0

    def update(self, condition: bool, t: float) -> bool:
        self._t = t
        if condition:
            self._off_since = None
            if self._on_since is None:
                self._on_since = t
            if not self.active and t - self._on_since >= self.hold_s:
                self.active = True
        else:
            if self._off_since is None:
                self._off_since = t
            off_for = t - self._off_since
            if self.active and off_for >= self.release_s:
                self.active = False
                self._on_since = None
            elif not self.active and off_for >= self.grace_s:
                self._on_since = None
        return self.active

    @property
    def progress(self) -> float:
        """0..1 of the way to turning on (1 while active)."""
        if self.active:
            return 1.0
        if self._on_since is None:
            return 0.0
        return min(1.0, (self._t - self._on_since) / self.hold_s)

    def reset(self) -> None:
        self.active = False
        self._on_since = None
        self._off_since = None


# ---------------------------------------------------------------------------
# Shadow Clone sign: both hands in "sword" pose (index + middle straight, ring +
# pinky curled), one pair vertical and one horizontal, crossed into a "+".
# ---------------------------------------------------------------------------

SIGN_MIN_ANGLE = 55.0   # degrees between the two finger pairs (90 = a perfect +)
SIGN_MAX_ANGLE = 125.0
SIGN_MAX_GAP = 0.45     # closest distance between the finger pairs, in hand sizes
SWORD_EXTENDED = 1.10   # a bit looser than EXTENDED_RATIO: crossed fingers foreshorten


def sword_pose(hand: Hand) -> bool:
    """Index and middle extended, ring curled.

    The pinky and thumb are ignored. In the seal they're tucked behind the other
    hand, so MediaPipe has to guess them, and it usually guesses "half straight":
    on real recorded attempts a curled pinky passed a "curled" check only 31% of
    the time, while the ring finger read correctly 97-99% of the time.
    """
    wrist = hand.points[WRIST]

    def ratio(pip: int, tip: int) -> float:
        return distance(hand.points[tip], wrist) / max(1e-6, distance(hand.points[pip], wrist))

    two_out = ratio(INDEX_PIP, INDEX_TIP) > SWORD_EXTENDED and ratio(MIDDLE_PIP, MIDDLE_TIP) > SWORD_EXTENDED
    ring_in = ratio(RING_PIP, RING_TIP) < 1.08  # lenient: a half-curled ring finger is common
    return two_out and ring_in


def two_finger_segment(hand: Hand) -> tuple[np.ndarray, np.ndarray]:
    """The index+middle pair as one line segment: knuckles midpoint -> fingertips midpoint."""
    base = hand.points[[INDEX_MCP, MIDDLE_MCP], :2].mean(axis=0)
    tip = hand.points[[INDEX_TIP, MIDDLE_TIP], :2].mean(axis=0)
    return base, tip


def segment_distance(p1, p2, q1, q2) -> tuple[float, np.ndarray]:
    """Shortest distance between segments p1-p2 and q1-q2, and the midpoint of the
    closest pair of points (where the segments 'cross'). 0 if they intersect."""
    p1, p2, q1, q2 = (np.asarray(v, dtype=np.float64) for v in (p1, p2, q1, q2))
    d1, d2, r = p2 - p1, q2 - q1, p1 - q1
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a < 1e-9 or e < 1e-9:
        return float(np.linalg.norm(r)), (p1 + q1) / 2
    c, b = d1 @ r, d1 @ d2
    denom = a * e - b * b
    s = np.clip((b * f - c * e) / denom, 0.0, 1.0) if denom > 1e-9 else 0.0
    t = (b * s + f) / e
    if t < 0:
        t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
    elif t > 1:
        t, s = 1.0, np.clip((b - c) / a, 0.0, 1.0)
    cp, cq = p1 + d1 * s, q1 + d2 * t
    return float(np.linalg.norm(cp - cq)), (cp + cq) / 2


@dataclass
class SignReading:
    """How close the current hands are to the Shadow Clone sign, part by part."""

    hands: int
    swords: tuple[bool, ...] = ()
    angle: float = 0.0        # degrees between finger pairs
    gap: float = 99.0         # closest distance between finger pairs, in hand sizes
    center: np.ndarray | None = None  # where the fingers cross (pixels)
    is_sign: bool = False

    def describe(self) -> str:
        if self.hands < 2:
            return f"sign: need 2 hands (see {self.hands})"
        sw = "".join("Y" if s else "n" for s in self.swords)
        return (f"sign: sword {sw}  angle {self.angle:3.0f}  gap {self.gap:4.2f}  "
                f"{'SIGN' if self.is_sign else '-'}")


def read_shadow_clone_sign(hands: list[Hand]) -> SignReading:
    if len(hands) < 2:
        return SignReading(hands=len(hands))
    # With more than 2 hands (rare), use the two closest together.
    best = None
    for i in range(len(hands)):
        for j in range(i + 1, len(hands)):
            a, b = hands[i], hands[j]
            gap_px, center = segment_distance(*two_finger_segment(a), *two_finger_segment(b))
            if best is None or gap_px < best[0]:
                best = (gap_px, center, a, b)
    gap_px, center, a, b = best
    size = (hand_size(a) + hand_size(b)) / 2
    da = np.subtract(*two_finger_segment(a)[::-1])
    db = np.subtract(*two_finger_segment(b)[::-1])
    cos = abs(float(da @ db)) / max(1e-6, float(np.linalg.norm(da) * np.linalg.norm(db)))
    angle = math.degrees(math.acos(min(1.0, cos)))  # 0..90, folded: direction sign doesn't matter
    swords = (sword_pose(a), sword_pose(b))
    gap = gap_px / max(1e-6, size)
    is_sign = all(swords) and SIGN_MIN_ANGLE <= angle <= SIGN_MAX_ANGLE and gap <= SIGN_MAX_GAP
    return SignReading(hands=len(hands), swords=swords, angle=angle, gap=gap, center=center, is_sign=is_sign)


class ThrustDetector:
    """Fires once when a hand is pushed quickly toward the camera.

    A hand moving toward the camera looks bigger, so: the hand's size now is at
    least `growth` times its smallest size within the last `window_s` seconds.

    A fast thrust often motion-blurs the hand and the tracker drops it mid-push.
    So a hand that vanishes right after clearly growing (`lost_growth`) also counts.
    """

    def __init__(self, window_s: float = 0.3, growth: float = 1.3, cooldown_s: float = 0.6,
                 lost_growth: float = 1.12, lost_within_s: float = 0.2) -> None:
        self.window_s = window_s
        self.growth = growth
        self.cooldown_s = cooldown_s
        self.lost_growth = lost_growth
        self.lost_within_s = lost_within_s
        self._last_seen = -1e9
        self._hist: list[tuple[float, float]] = []
        self._until = -1e9
        self.ratio = 1.0  # latest size / window minimum, for the debug overlay

    def update(self, size: float | None, t: float) -> bool:
        if size is None or size <= 0:
            fired = (bool(self._hist) and self.ratio >= self.lost_growth
                     and t - self._last_seen <= self.lost_within_s and t >= self._until)
            self._hist.clear()
            self.ratio = 1.0
            if fired:
                self._until = t + self.cooldown_s
            return fired
        self._last_seen = t
        self._hist.append((t, size))
        self._hist = [(ht, hs) for ht, hs in self._hist if t - ht <= self.window_s]
        self.ratio = size / min(hs for _, hs in self._hist)
        if t >= self._until and self.ratio >= self.growth:
            self._until = t + self.cooldown_s
            self._hist.clear()
            return True
        return False

    def reset(self) -> None:
        self._hist.clear()
        self.ratio = 1.0
