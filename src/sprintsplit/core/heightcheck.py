"""The athlete's height as the calibration measures it, in several parts of the picture: a check of the
calibration, and with the frame rate the accuracy of an analysis.

A calibration that has the camera and the perspective right measures the same person about the same wherever
they are in the picture. How tall that is stays free (`placement`), and compared with their true height tells
how accurate the measurement is.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

import numpy as np

from sprintsplit.core.model import Joint, PoseCandidate, PoseSequence, Side

_SHARES = (0.228, 0.244, 0.308, 0.093)
"""Ankle–knee, knee–hip, middle of the hips–neck and neck–nose as shares of the body height. From the ankle to
the nose, not the legs alone: somebody with long legs for their height would measure too tall (by 5 % one
athlete did), over the whole body such differences even out.

shortcut: proportions of the pose model's keypoints on four clips of two athletes of known height, each
athlete counting the same; near the textbook's. Fit them anew once more athletes' heights are known.
"""
_LEGS = 2
"""The first of `_SHARES`, without which there is no height; trunk and head count where they are seen."""
_REGIONS = 4
_FEWEST = 8
"""Frames a part of the picture needs for a height."""
_CONSISTENT = 0.25
"""How far (share) a segment may differ from its usual length and count: a skeleton found with a bone much
longer or shorter has a keypoint in the wrong place."""
_FULL_FRAME_RATE = 200.0
"""Frames per second from which the times are as accurate as this analysis gets."""
_CONTACT = 0.1
"""Seconds, about a ground contact at top speed: the shortest time measured, which few frames harm most."""


def height_error(mean: float, spread: float, expected: float) -> float:
    """How far (share, root mean square) heights with this mean and standard deviation are off `expected`."""
    return math.hypot(mean / expected - 1, spread / expected)


def contact_time_error(frame_rate: float) -> float:
    """How far (seconds, root mean square) one contact time is off because touchdown and toe-off fall between
    frames: each is up to half a frame off, anywhere in it alike, which makes 0.41 frames for both."""
    return 1 / frame_rate / math.sqrt(6)


def accuracy_percent(frame_rate: float, error: float) -> int:
    """The accuracy of an analysis: 100 only from 200 frames per real second on and with the body height of
    the profile (`error`: `height_error`). Slower footage loses what one contact time is less exact, as a
    share of it: 1.4 % at 120, 5 % at 60 frames per second. The two have nothing to do with each other, so
    their squares add up and the larger one decides.

    Clips of 120 frames per second thinned out to 60 kept their speed within 0.3 % and their mean contact time
    within 7 %.
    """
    slow = frame_rate < _FULL_FRAME_RATE - 1  # 199.8 are meant as 200
    lost = (contact_time_error(frame_rate) - contact_time_error(_FULL_FRAME_RATE)) / _CONTACT if slow else 0.0
    percent = round(100 * max(0.0, 1 - math.hypot(error, lost)))
    return min(percent, 99) if slow else percent


@dataclass(frozen=True, slots=True)
class HeightCheck:
    regions: tuple[float, ...]
    """Metres, in the parts of the athlete's way from the left of the picture to the right."""

    @property
    def height(self) -> float:
        return statistics.median(self.regions)

    @property
    def mean(self) -> float:
        return statistics.fmean(self.regions)

    @property
    def spread(self) -> float:
        return statistics.pstdev(self.regions)

    def error(self, expected: float) -> float:
        """How far (share, root mean square over the parts) the measurement is off `expected` metres."""
        return height_error(self.mean, self.spread, expected)


def _segments(pose: PoseCandidate) -> list[tuple[int, float]]:
    pairs = [
        (i, a, b)
        for side in Side
        for i, (a, b) in enumerate(
            ((Joint.ankle(side), Joint.knee(side)), (Joint.knee(side), Joint.hip(side)))
        )
    ]
    pairs += [(2, Joint.ROOT, Joint.NECK), (3, Joint.NECK, Joint.NOSE)]
    return [
        (i, p.distance_to(q))
        for i, a, b in pairs
        if (p := pose.position(a)) is not None and (q := pose.position(b)) is not None
    ]


def _lengths(poses: Sequence[PoseCandidate]) -> list[list[float]]:
    lengths: list[list[float]] = [[] for _ in _SHARES]
    for pose in poses:
        for i, length in _segments(pose):
            lengths[i].append(length)
    return lengths


def _height(poses: Sequence[PoseCandidate], usual: Sequence[float]) -> float | None:
    lengths = [
        [length for length in found if abs(length / typical - 1) <= _CONSISTENT]
        for found, typical in zip(_lengths(poses), usual, strict=True)
    ]
    if not all(lengths[:_LEGS]):
        return None
    seen = [(float(np.median(found)), share) for found, share in zip(lengths, _SHARES, strict=True) if found]
    return sum(length for length, _ in seen) / sum(share for _, share in seen)


def check_heights(
    picture: PoseSequence, measured: PoseSequence, cut: AbstractSet[int] = frozenset()
) -> HeightCheck | None:
    """The heights from the poses `measured` on the athlete's plane (metres), by where the athlete is in the
    `picture` (the same frames, image pixels); the frames of `cut` are left out. `None` unless seen long
    enough."""
    seen = [
        (hip.x, flat.pose)
        for frame, flat in zip(picture.frames, measured.frames, strict=True)
        if frame.pose is not None
        and flat.pose is not None
        and frame.index not in cut
        and (hip := frame.pose.hip_center) is not None
    ]
    if len(seen) < _FEWEST:
        return None
    seen.sort(key=lambda found: found[0])
    usual = [float(np.median(f)) if f else 1.0 for f in _lengths([pose for _, pose in seen])]
    xs = [x for x, _ in seen]
    edges = np.linspace(xs[0], xs[-1], _REGIONS + 1)[1:-1]
    parts = np.split(np.arange(len(seen)), np.searchsorted(xs, edges))
    found = [
        h for part in parts if len(part) >= _FEWEST and (h := _height([seen[i][1] for i in part], usual))
    ]
    if not found:
        whole = _height([pose for _, pose in seen], usual)
        found = [whole] if whole else []
    return HeightCheck(tuple(found)) if found else None
