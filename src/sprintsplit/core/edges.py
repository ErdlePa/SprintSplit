"""The athlete running into or out of the picture, as shown: whole, not squeezed against its edge.

A pose detector puts the joints of a body partly out of the picture on its edge. Running is periodic: a
joint that reached the edge is shown where it was a stride before (after, coming in), moved on by the way a
stride takes, until the whole athlete is out of the picture. Shown only: these are no measurements.
"""

from __future__ import annotations

import dataclasses
import statistics
from collections.abc import Callable

from sprintsplit.core.events import STRIDE_SPREAD
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.model import Joint, Keypoint, PoseCandidate, PoseSequence

EDGE = 0.02
"""Share of the picture's larger side along its edges in which a detected joint may be one out of it."""
_AGREE = 0.5
"""How far (shares of the athlete's size, `_spread`) a joint near the edge may lie from where the stride
before has it."""
_MOMENT = 0.1
"""Seconds over which the athlete's size is taken."""
_FADE = 0.1
"""Seconds over which a joint goes over from where it was seen last to where the stride before shows it."""


def body_at_edge(pose: PoseCandidate | None, width: float, height: float) -> bool:
    """Whether the neck or the hips lie at the picture's left or right edge: the body is running out of the
    picture (or into it), so its centre of mass is a guess and the joints still seen drift."""
    if pose is None:
        return False
    margin = EDGE * max(width, height)
    trunk = (pose.position(Joint.NECK), pose.hip_center)
    return any(p is not None and not margin <= p.x <= width - margin for p in trunk)


def touching_edge(sequence: PoseSequence) -> list[bool]:
    """Per frame whether a joint lies at the picture's left or right edge: the detector puts the joints of a
    body partly out of the picture there, so the pose is squeezed and measures nothing.

    Top and bottom do not count: with the feet close to the lower edge all clip long nothing would be left."""
    width = sequence.image_width
    margin = EDGE * max(width, sequence.image_height)
    return [
        f.pose is not None
        and any(not margin <= k.position.x <= width - margin for k in f.pose.joints.values())
        for f in sequence.frames
    ]


def through_the_edges(sequence: PoseSequence, stride: float | None) -> PoseSequence:
    """`sequence` with the athlete running whole out of the picture after the last frame seen and into it
    before the first, `stride` (seconds, two steps) apart. Unchanged without a stride or where the athlete
    neither comes in nor goes out over an edge."""
    if stride is None or stride <= 0:
        return sequence
    poses: list[dict[Joint, Keypoint] | None] = [
        None if f.pose is None else dict(f.pose.joints) for f in sequence.frames
    ]
    seen = [i for i, pose in enumerate(poses) if pose]
    if len(seen) < 2:
        return sequence
    width, height = sequence.image_width, sequence.image_height
    margin = EDGE * max(width, height)

    def near(point: Vector2) -> bool:
        x, y = point.x, point.y
        return x < margin or y < margin or x > width - margin or y > height - margin

    def out(point: Vector2) -> bool:
        return point.x < 0 or point.y < 0 or point.x > width or point.y > height

    def touching(i: int) -> bool:
        pose = poses[i]
        return pose is not None and any(near(k.position) for k in pose.values())

    for step in (1, -1):  # going out after the last frame seen, coming in before the first
        order = seen[::step]
        inside = next((n for n in range(len(order) - 1, -1, -1) if not touching(order[n])), None)
        if inside is None or inside == len(order) - 1:
            continue  # always at an edge, or not at one when last seen
        lag = _lag(sequence, poses, order[inside], step * stride)
        if lag is None:
            continue
        move = _move(sequence, poses, order[inside], lag)
        if move is None:
            continue
        onward, growth = move
        last = sequence.frames[order[-1]].time
        lost: dict[Joint, tuple[Vector2, float]] = {}
        """Joints out of the picture: how far off a stride before they were last seen, and when."""
        i = order[inside + 1]
        while 0 <= i < len(poses) and (
            step * (order[-1] - i) >= 0 or abs(sequence.frames[i].time - last) <= stride
        ):
            known, before = poses[i - lag] if 0 <= i - lag < len(poses) else None, poses[i - step]
            if not known or before is None:
                break
            time, pose = sequence.frames[i].time, poses[i] or {}
            # Near the edge the detector guesses: a joint far from where the stride before has it is lost.
            far = _AGREE * growth * _spread(known)
            for joint in known:
                if joint not in lost and (
                    joint not in pose
                    or near(pose[joint].position)
                    or (pose[joint].position - onward(known[joint].position)).length > far
                ):
                    then = poses[i - step - lag] if 0 <= i - step - lag < len(poses) else None
                    off = (
                        before[joint].position - onward(then[joint].position)
                        if joint in before and then and joint in then
                        else Vector2(0, 0)
                    )
                    lost[joint] = (off, time)
            shown = {joint: k for joint, k in pose.items() if joint not in lost}
            for joint, (off, since) in lost.items():
                if joint in known:
                    fading = max(0.0, 1 - abs(time - since) / _FADE)
                    point = onward(known[joint].position) + off * fading
                    shown[joint] = Keypoint(point, known[joint].confidence, True)
            poses[i] = shown
            if step * (i - order[-1]) > 0 and all(out(k.position) for k in shown.values()):
                break
            i += step
    frames = tuple(
        dataclasses.replace(f, pose=None if pose is None else PoseCandidate(pose))
        for f, pose in zip(sequence.frames, poses, strict=True)
    )
    return dataclasses.replace(sequence, frames=frames)


def _lag(
    sequence: PoseSequence, poses: list[dict[Joint, Keypoint] | None], at: int, stride: float
) -> int | None:
    """Frames back (forward if `stride` is negative) to the pose most like that at frame `at` about a
    stride away, the hips put together: one stride exactly, which the contacts tell only roughly."""
    here = poses[at]
    if not here or Joint.ROOT not in here:
        return None
    rate = len(sequence.frames) / max(sequence.frames[-1].time - sequence.frames[0].time, 1e-9)
    usual = round(stride * rate)
    best: tuple[float, int] | None = None
    for lag in range(
        round(usual * (1 - STRIDE_SPREAD)), round(usual * (1 + STRIDE_SPREAD)) + 1, 1 if usual > 0 else -1
    ):
        then = poses[at - lag] if lag and 0 <= at - lag < len(poses) else None
        if not then or Joint.ROOT not in then:
            continue
        shared = [j for j in here if j in then]
        unlike = sum(
            (
                (here[j].position - here[Joint.ROOT].position)
                - (then[j].position - then[Joint.ROOT].position)
            ).length
            for j in shared
        ) / max(len(shared), 1)
        if best is None or unlike < best[0]:
            best = (unlike, lag)
    return None if best is None else best[1]


def _spread(pose: dict[Joint, Keypoint]) -> float:
    """How far the joints lie from the hips, about: the athlete's size in the picture."""
    root = pose.get(Joint.ROOT)
    if root is None:
        return 0.0
    return statistics.median((k.position - root.position).length for k in pose.values())


def _move(
    sequence: PoseSequence, poses: list[dict[Joint, Keypoint] | None], at: int, lag: int
) -> tuple[Callable[[Vector2], Vector2], float] | None:
    """How the athlete moves on in the picture from one stride to the next, as from `lag` frames before
    frame `at` to it: the hips go on and the body grows (or shrinks) as it comes nearer (or goes away), as
    the trunk tells over a moment (it hardly changes in a stride). The way there and the growth."""
    a, b = poses[at - lag], poses[at]
    if not a or not b or Joint.ROOT not in a or Joint.ROOT not in b:
        return None
    then, now = _trunk(sequence, poses, at - lag, lag), _trunk(sequence, poses, at, lag)
    if then is None or now is None:
        return None
    start, end = a[Joint.ROOT].position, b[Joint.ROOT].position
    growth = now / then
    return (lambda point: end + (point - start) * growth), growth


def _trunk(
    sequence: PoseSequence, poses: list[dict[Joint, Keypoint] | None], at: int, lag: int
) -> float | None:
    """The trunk's length (neck to hips) over `_MOMENT` up to frame `at`, on the side `lag` points to."""
    lengths = []
    i = at
    while 0 <= i < len(poses) and abs(sequence.frames[i].time - sequence.frames[at].time) <= _MOMENT:
        pose = poses[i]
        if pose and Joint.NECK in pose and Joint.ROOT in pose:
            lengths.append((pose[Joint.NECK].position - pose[Joint.ROOT].position).length)
        i -= 1 if lag > 0 else -1
    return statistics.median(lengths) if lengths else None
