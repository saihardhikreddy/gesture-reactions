"""Hand-sign classification from MediaPipe hand landmarks.

Works on the 21 landmarks MediaPipe returns per hand (x, y in 0..1 image
coordinates, y pointing down). Everything is measured relative to the size of
the hand, so it does not matter how far you sit from the camera.

Landmark indices (MediaPipe convention):
    0 wrist
    1-4   thumb  (CMC, MCP, IP, TIP)
    5-8   index  (MCP, PIP, DIP, TIP)
    9-12  middle
    13-16 ring
    17-20 pinky
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Sequence

WRIST = 0
THUMB_MCP, THUMB_IP, THUMB_TIP = 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

FINGERS = {
    "index": (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_TIP),
}

# Per-hand gestures
THUMBS_UP = "thumbs_up"
THUMBS_DOWN = "thumbs_down"
PEACE = "peace"
ROCK = "rock"

# Reactions (what gets shown), matching macOS
REACTION_THUMBS_UP = "thumbs_up"
REACTION_THUMBS_DOWN = "thumbs_down"
REACTION_FIREWORKS = "fireworks"
REACTION_RAIN = "rain"
REACTION_BALLOONS = "balloons"
REACTION_CONFETTI = "confetti"
REACTION_LASERS = "lasers"
REACTION_HEARTS = "hearts"

ALL_REACTIONS = [
    REACTION_THUMBS_UP,
    REACTION_THUMBS_DOWN,
    REACTION_FIREWORKS,
    REACTION_RAIN,
    REACTION_BALLOONS,
    REACTION_CONFETTI,
    REACTION_LASERS,
    REACTION_HEARTS,
]


def _xy(p: Any) -> tuple[float, float]:
    """Accept MediaPipe landmark objects or plain (x, y[, z]) tuples."""
    if hasattr(p, "x"):
        return p.x, p.y
    return p[0], p[1]


def _dist(a: Any, b: Any) -> float:
    """Euclidean distance between two 2D points in normalized space."""
    ax, ay = _xy(a)
    bx, by = _xy(b)
    return math.hypot(ax - bx, ay - by)


def hand_size(lm: Sequence[Any]) -> float:
    """Wrist to middle-finger knuckle: a stable scale for the hand."""
    return max(_dist(lm[WRIST], lm[MIDDLE_MCP]), 1e-6)


def finger_extended(lm: Sequence[Any], finger: str) -> bool:
    """A finger is straight when its tip is clearly farther from the wrist
    than its middle joint, and well away from the palm."""
    mcp, pip, tip = FINGERS[finger]
    s = hand_size(lm)
    tip_d = _dist(lm[tip], lm[WRIST])
    pip_d = _dist(lm[pip], lm[WRIST])
    return tip_d > pip_d * 1.12 and _dist(lm[tip], lm[mcp]) > 0.55 * s


def finger_folded(lm: Sequence[Any], finger: str) -> bool:
    """A finger is curled when its tip is no farther from the wrist than its
    middle joint (tip tucked into the palm)."""
    mcp, pip, tip = FINGERS[finger]
    return _dist(lm[tip], lm[WRIST]) < _dist(lm[pip], lm[WRIST]) * 1.05


def thumb_extended(lm: Sequence[Any]) -> bool:
    """Thumb sticks out: tip far from the index knuckle and from its own base.
    The second limit is loose because a thumb pointing at the camera looks short."""
    s = hand_size(lm)
    return (
        _dist(lm[THUMB_TIP], lm[INDEX_MCP]) > 0.6 * s
        and _dist(lm[THUMB_TIP], lm[THUMB_MCP]) > 0.35 * s
    )


def classify_hand(lm: Sequence[Any]) -> str | None:
    """Classify the static gesture made by a single set of 21 MediaPipe hand landmarks.

    Uses palm-scale normalized euclidean distances to achieve distance-invariant
    classification across varying user camera depths.

    Args:
        lm: Sequence of 21 MediaPipe NormalizedLandmark objects or (x, y) tuples.

    Returns:
        One of 'thumbs_up', 'thumbs_down', 'peace', 'rock', or None if unclassified.
    """
    s = hand_size(lm)
    ext = {f: finger_extended(lm, f) for f in FINGERS}
    fold = {f: finger_folded(lm, f) for f in FINGERS}

    # Thumbs up / down: fist with only the thumb out, pointing vertically.
    if all(fold.values()) and thumb_extended(lm):
        tx, ty = _xy(lm[THUMB_TIP])
        mx, my = _xy(lm[THUMB_MCP])
        dx, dy = tx - mx, ty - my
        if abs(dy) > abs(dx) * 1.2 and abs(dy) > 0.3 * s:
            # The thumb tip must also clear the curled fingers.
            knuckles_y = [_xy(lm[i])[1] for i in (INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP)]
            if dy < 0 and ty < min(knuckles_y):
                return THUMBS_UP
            if dy > 0 and ty > max(knuckles_y):
                return THUMBS_DOWN

    # Peace / victory: index + middle out and spread apart, ring + pinky curled.
    if ext["index"] and ext["middle"] and fold["ring"] and fold["pinky"]:
        if _dist(lm[INDEX_TIP], lm[MIDDLE_TIP]) > 0.3 * s:
            return PEACE

    # Rock on / horns: index + pinky out, middle + ring curled.
    if ext["index"] and ext["pinky"] and fold["middle"] and fold["ring"]:
        return ROCK

    return None


def is_heart(lm_a: Sequence[Any], lm_b: Sequence[Any]) -> bool:
    """Two hands forming a heart: thumb tips touch at the bottom, index tips
    touch at the top, with an opening in between."""
    s = (hand_size(lm_a) + hand_size(lm_b)) / 2
    # Two different hands: in a heart the wrists sit about two hand sizes apart. MediaPipe can
    # report one hand twice, and two copies of a raised open hand have touching thumb and index
    # tips with the thumbs below, which used to read as a heart.
    if _dist(lm_a[WRIST], lm_b[WRIST]) < 1.0 * s:
        return False
    thumbs_close = _dist(lm_a[THUMB_TIP], lm_b[THUMB_TIP]) < 0.55 * s
    index_close = _dist(lm_a[INDEX_TIP], lm_b[INDEX_TIP]) < 0.55 * s
    if not (thumbs_close and index_close):
        return False
    # Index tips above thumb tips (heart's top lobes over its point), with a gap.
    ia = _xy(lm_a[INDEX_TIP])
    ib = _xy(lm_b[INDEX_TIP])
    ta = _xy(lm_a[THUMB_TIP])
    tb = _xy(lm_b[THUMB_TIP])
    index_y = (ia[1] + ib[1]) / 2
    thumb_y = (ta[1] + tb[1]) / 2
    return thumb_y - index_y > 0.5 * s


def same_hand(lm_a: Sequence[Any], lm_b: Sequence[Any]) -> bool:
    """MediaPipe sometimes reports one hand twice, as two near-identical skeletons. Two real
    hands can't share a wrist and a palm: even two fists pressed together keep their wrists
    about a hand size apart, so a third of one is a safe limit."""
    s = (hand_size(lm_a) + hand_size(lm_b)) / 2
    return (_dist(lm_a[WRIST], lm_b[WRIST]) < 0.35 * s
            and _dist(lm_a[MIDDLE_MCP], lm_b[MIDDLE_MCP]) < 0.35 * s)


def classify_frame(hands: Sequence[Sequence[Any]]) -> str | None:
    """Map detected hands in a video frame to an interactive macOS-style reaction name.

    Evaluates cooperative dual-hand gestures (e.g., hearts, fireworks, rain, lasers, confetti)
    before falling back to isolated single-hand triggers (balloons, thumbs up, thumbs down).

    Args:
        hands: Sequence of hands detected in the frame, each having 21 landmarks.

    Returns:
        Reaction name string (matching ALL_REACTIONS) or None if no reaction triggered.
    """
    hands = list(hands[:2])
    if len(hands) == 2 and same_hand(hands[0], hands[1]):
        # One thumbs-up reported twice used to count as two and fire fireworks (likewise rain,
        # confetti and lasers). Treat it as the single hand it is.
        hands = hands[:1]
    if len(hands) >= 2 and is_heart(hands[0], hands[1]):
        return REACTION_HEARTS

    gestures = [classify_hand(h) for h in hands]
    counts = Counter(g for g in gestures if g)

    if counts[THUMBS_UP] >= 2:
        return REACTION_FIREWORKS
    if counts[THUMBS_DOWN] >= 2:
        return REACTION_RAIN
    if counts[PEACE] >= 2:
        return REACTION_CONFETTI
    if counts[ROCK] >= 2:
        return REACTION_LASERS
    # Single-hand reactions only when the other hand isn't doing something else.
    if len(counts) == 1:
        if counts[THUMBS_UP] == 1:
            return REACTION_THUMBS_UP
        if counts[THUMBS_DOWN] == 1:
            return REACTION_THUMBS_DOWN
        if counts[PEACE] == 1:
            return REACTION_BALLOONS
    return None


@dataclass
class ReactionTrigger:
    """Debounces per-frame guesses so a reaction fires only when a gesture is
    held steadily, and not again until a cooldown has passed."""

    hold_seconds: float = 0.45
    cooldown_seconds: float = 3.0
    agreement: float = 0.75
    _history: deque = field(default_factory=deque)
    _last_fire: float = -1e9

    def __post_init__(self) -> None:
        # Bad settings used to be accepted and fail quietly: agreement above 1 (or a hold of
        # 0 or nan) never fired, agreement 0 fired on a single stray frame.
        if not (math.isfinite(self.hold_seconds) and self.hold_seconds > 0):
            raise ValueError(f"hold_seconds must be above 0, got {self.hold_seconds}")
        if not (math.isfinite(self.cooldown_seconds) and self.cooldown_seconds >= 0):
            raise ValueError(f"cooldown_seconds must be 0 or more, got {self.cooldown_seconds}")
        if not (0 < self.agreement <= 1):
            raise ValueError(f"agreement must be above 0 and at most 1, got {self.agreement}")

    def reset(self) -> None:
        """Forget the frames seen so far (e.g. after detection was paused), so a
        gesture has to be held for the full window again before it fires."""
        self._history.clear()

    def update(self, reaction: str | None, now: float) -> str | None:
        # After a long gap with no frames (the camera stalled, or the loop was blocked), the
        # last frame before it is stale: kept, it let a single fresh frame complete the "hold"
        # and fire at once. A gap this long is far slower than any usable frame rate.
        if self._history and now - self._history[-1][0] > max(1.0, 2 * self.hold_seconds):
            self._history.clear()
        self._history.append((now, reaction))
        # Drop frames that are older than the window, but keep the last one
        # before it: at a low frame rate (3 fps or less with the default hold)
        # trimming every old frame would leave too short a span to ever fire.
        while len(self._history) > 1 and now - self._history[1][0] >= self.hold_seconds:
            self._history.popleft()

        if reaction is None or now - self._last_fire < self.cooldown_seconds:
            return None
        # Need a full window of history before deciding.
        if now - self._history[0][0] < self.hold_seconds * 0.8:
            return None
        votes = sum(1 for _, r in self._history if r == reaction)
        if votes / len(self._history) >= self.agreement:
            self._last_fire = now
            self._history.clear()
            return reaction
        return None
