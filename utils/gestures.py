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
# Palm-facing score: cross product normalized by hand size squared.
# ~0.5 for a flat palm square to the camera, ~0 when the hand is edge-on.
FACING_THRESHOLD = 0.15


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """2D distance between two points (extra z coordinate is ignored)."""
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def landmark_distance(hand: Hand, i: int, j: int) -> float:
    return distance(hand.points[i], hand.points[j])


def hand_size(hand: Hand) -> float:
    """Wrist to middle knuckle, in pixels: a stable measure of how big the hand
    appears. It doesn't change when fingers bend, unlike the fingertip span."""
    return landmark_distance(hand, WRIST, MIDDLE_MCP)


def palm_center(hand: Hand) -> np.ndarray:
    """Average of the wrist and the four knuckles: the middle of the palm."""
    return hand.points[PALM_POINTS, :2].mean(axis=0)


def finger_extended(hand: Hand, pip: int, tip: int) -> bool:
    wrist = hand.points[WRIST]
    return distance(hand.points[tip], wrist) > EXTENDED_RATIO * distance(hand.points[pip], wrist)


def thumb_extended(hand: Hand) -> bool:
    """Thumb is out if its tip is farther from the pinky knuckle than its IP joint."""
    pinky = hand.points[PINKY_MCP]
    return distance(hand.points[THUMB_TIP], pinky) > 1.05 * distance(hand.points[THUMB_IP], pinky)


def palm_facing_score(hand: Hand) -> float:
    """Positive when the palm faces the camera, negative when the back of the hand does.

    Take two vectors from the wrist, one to the index knuckle and one to the pinky
    knuckle. The sign of their 2D cross product says which way the hand is turned
    (clockwise or counter-clockwise). A right palm and a left back-of-hand look
    alike in this test, so the handedness label decides which sign means "palm".
    """
    w = hand.points[WRIST, :2]
    a = hand.points[INDEX_MCP, :2] - w
    b = hand.points[PINKY_MCP, :2] - w
    cross = float(a[0] * b[1] - a[1] * b[0])
    size = hand_size(hand)
    if size < 1e-6:
        return 0.0
    score = cross / (size * size)
    return score if hand.handedness == "Right" else -score


@dataclass
class PalmReading:
    """Everything a power might want to know about one hand, computed once per frame."""

    center: np.ndarray        # (x, y) pixels
    size: float               # wrist to middle knuckle, pixels
    fingers: dict[str, bool]  # index/middle/ring/pinky/thumb -> extended?
    facing: float             # palm_facing_score
    is_open: bool             # all four fingers extended and palm toward camera
    curl_z: float = 0.0       # see fingertip_depth_score; candidate palm-vs-back cue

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
        curl_z=fingertip_depth_score(hand),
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
