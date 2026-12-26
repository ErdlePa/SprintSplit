"""What the people in the picture tell the calibration: what is up, how far the track goes, where
the athlete ran."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from sprintsplit.core.camera import CameraSample
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.kinematics import JointAngles, RunningDirection
from sprintsplit.core.lines import ImageLine
from sprintsplit.core.model import Joint, PoseCandidate, PoseSequence, Side
from sprintsplit.core.perspective import background_offsets

type Matrix = NDArray[np.float64]
_TOP_MARGIN = 0.03
"""Share of the picture's height above the track's top in which lines are still looked for."""
_STILL = 0.15
"""Share of the picture's longer side the picture may have panned for a foot to count for the lane."""
_STRAIGHT = 160.0
"""Degrees: a knee (and hip) at least this open is a straight leg (body)."""


def _straight(pose: PoseCandidate, hips: bool) -> bool:
    angles = JointAngles(pose, RunningDirection.RIGHTWARD)
    found = [angles.knee(side) for side in Side] + ([angles.hip(side) for side in Side] if hips else [])
    return all(a is not None and a >= _STRAIGHT for a in found)


type _Back = Callable[[Vector2, int], Vector2]
"""Where a point of a frame (by index) lies in the picture of the calibration frame."""


def _unmoved(point: Vector2, index: int) -> Vector2:
    return point


def _every_frame(index: int) -> bool:
    return True


def upright_people(
    detections: Sequence[Sequence[PoseCandidate]],
    back: _Back = _unmoved,
    keep: Callable[[int], bool] = _every_frame,
    every: int = 5,
) -> list[ImageLine]:
    """Feet-to-neck lines of people standing straight, from every `every`-th frame that `keep`s, in the
    picture of the calibration frame: they point up."""
    result = []
    for index in range(0, len(detections), every):
        if not keep(index):
            continue
        for pose in detections[index]:
            neck = pose.position(Joint.NECK)
            ankles = [p for side in Side if (p := pose.position(Joint.ankle(side))) is not None]
            if neck is None or len(ankles) < 2 or not _straight(pose, hips=True):
                continue
            feet = (ankles[0] + ankles[1]) * 0.5
            if neck.y - feet.y > 40:
                result.append(ImageLine(back(feet, index), back(neck, index)))
    return result


def athlete_legs(
    sequence: PoseSequence, back: _Back = _unmoved, keep: Callable[[int], bool] = _every_frame
) -> list[ImageLine]:
    """Ankle-to-hip lines of the athlete's straight legs standing on the ground (the lower foot) in the
    frames that `keep`, in the picture of the calibration frame."""
    result = []
    for frame in sequence.frames:
        if frame.pose is None or not keep(frame.index):
            continue
        angles = JointAngles(frame.pose, RunningDirection.RIGHTWARD)
        for side in Side:
            knee, ankle, hip = angles.knee(side), frame.pose.position(Joint.ankle(side)), angles.hip_of(side)
            other = frame.pose.position(Joint.ankle(side.opposite))
            lower = ankle is not None and (other is None or ankle.y <= other.y)
            if knee is not None and knee >= _STRAIGHT and ankle is not None and hip is not None and lower:
                result.append(ImageLine(back(ankle, frame.index), back(hip, frame.index)))
    return result


def lowest_foot(pose: PoseCandidate) -> Vector2 | None:
    feet = [p for side in Side for j in (Joint.ankle(side), Joint.big_toe(side)) if (p := pose.position(j))]
    return min(feet, key=lambda p: p.y) if feet else None


def athlete_way(
    sequence: PoseSequence, back: _Back = _unmoved, keep: Callable[[int], bool] = _every_frame
) -> tuple[Vector2, Vector2] | None:
    """The athlete's first and last foot position in the frames that `keep`, in the picture of the
    calibration frame."""
    feet = [
        back(foot, f.index)
        for f in sequence.frames
        if f.pose is not None and keep(f.index) and (foot := lowest_foot(f.pose))
    ]
    return (feet[0], feet[-1]) if len(feet) >= 2 else None


def ground_top(people: Sequence[Sequence[PoseCandidate]]) -> float | None:
    """The highest foot of anybody in the picture: above it there is no track."""
    feet = [foot.y for persons in people for pose in persons if (foot := lowest_foot(pose)) is not None]
    return max(feet) if feet else None


def still_frames(camera: Sequence[CameraSample], frame_index: int, size: int) -> Callable[[int], bool]:
    """Whether the camera shows about the same view in a frame as in `frame_index`."""
    moved = background_offsets(camera, frame_index)
    return lambda index: moved(index).length < _STILL * size


def track_top(
    people: Sequence[Sequence[PoseCandidate]],
    camera: Sequence[CameraSample],
    frame_index: int,
    image_width: int,
    image_height: int,
    also: float | None = None,
) -> float | None:
    """How high up (y up) lines may lie on the track in the picture of frame `frame_index`: above the
    highest foot of anybody while the camera shows about that view, or `also` (the highest cone, say), by a
    margin for lines that slope."""
    still = still_frames(camera, frame_index, max(image_width, image_height))
    top = ground_top([found for i, found in enumerate(people) if still(i)])
    tops = [t for t in (top, also) if t is not None]
    return max(tops) + _TOP_MARGIN * image_height if tops else None
