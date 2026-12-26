"""Whether a video was saved slowed down, told by the steps: 120 or 240 frames a second played at 30 look like
any video of 30, and the file does not say so (Apple's playback hint is the same for both). But who sprints or
starts takes about four steps a second, which slowed down four or eight times nobody running does.
"""

from __future__ import annotations

import math

import numpy as np

from sprintsplit.core.contacts import leg_length
from sprintsplit.core.model import Joint, PoseSequence, Side

_RECORDED = (120.0, 240.0)
"""Frames a second slow motion is recorded with."""
_SLOWEST = 3.5
"""A smaller factor (240 played at 120) is not told from somebody jogging."""
_STEPS = 2.8, 5.5
"""Steps a second of somebody running; sprinting takes 3.5 to 5."""
_USUAL = 4.4
_IMPOSSIBLE = 11.0
"""Steps a second nobody takes: two such in a row were not slowed down. A single one is an error of the
poses."""
_APART = 0.25
"""Leg lengths the ankles must be apart for one leg to count as in front."""


def slow_motion_factor(sequence: PoseSequence) -> float:
    """How many times slower than reality `sequence` (the athlete, in the times of the file) runs; 1 if it
    does not or that cannot be told, also if only a part of the clip is slowed down."""
    rate, leg = sequence.frame_rate, leg_length(sequence)
    factors = [f for recorded in _RECORDED if rate > 0 and (f := recorded / rate) >= _SLOWEST]
    if not factors or not leg > 0:
        return 1.0
    left, right = (sequence.track_array(Joint.ankle(side))[:, 0] for side in Side)
    ahead = (left - right) / leg
    changes, front = [], 0.0
    for time, gap in zip(sequence.times, ahead, strict=True):
        if abs(gap) > _APART and np.sign(gap) != front:  # not where an ankle is missing (NaN)
            changes.append(time)
            front = np.sign(gap)
    # The first is no change of legs, only where one is seen in front first.
    if len(changes) < 4:
        return 1.0
    between = np.diff(changes[1:])
    steps = 1 / float(np.median(between))
    fitting = [f for f in factors if _STEPS[0] <= steps * f <= _STEPS[1]]
    if not fitting:
        return 1.0
    factor = min(fitting, key=lambda f: abs(math.log(steps * f / _USUAL)))
    if np.any(np.maximum(between[1:], between[:-1]) * _IMPOSSIBLE < factor):
        return 1.0
    whole = round(factor)  # 29.97 frames a second are meant as 30
    return float(whole) if abs(factor / whole - 1) < 0.01 else factor
