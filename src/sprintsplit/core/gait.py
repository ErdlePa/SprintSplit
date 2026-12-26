"""Running repeats itself: a limb is, against its hip or shoulder, where it was a stride before and will be a
stride later, as large as the athlete is then.

Keypoints of a limb missing after the clean-up are put back where the same limb was a stride before and
after, where these fit the keypoints seen at the ends of the gap and bent towards them, as far as they
lie in the picture. A
keypoint far from where its own limb was a
stride before and after, while those two agree, is wrong and put back so. Only the same limb is asked, never
the other side's: left and right may differ, and telling how is the analysis's task. Keypoints that pass stay
as they are.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from sprintsplit.core.edges import EDGE
from sprintsplit.core.events import STRIDE_SPREAD
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.model import Joint, Keypoint, PoseSequence, Side

_LIMBS: tuple[tuple[Joint, tuple[Joint, ...]], ...] = tuple(
    pair
    for side in Side
    for pair in (
        (
            Joint.hip(side),
            (
                Joint.knee(side),
                Joint.ankle(side),
                Joint.heel(side),
                Joint.big_toe(side),
                Joint.small_toe(side),
            ),
        ),
        (Joint.shoulder(side), (Joint.elbow(side), Joint.wrist(side))),
    )
)
"""Each limb's keypoints with the joint they are held against."""
_MATCH = 0.05
"""Seconds around a frame over which the limbs are matched with those a stride away."""
_OFF = 0.3
"""Leg lengths from where its limb was a stride before and after a keypoint is wrong at."""
_AGREE = 0.15
"""Leg lengths within which the strides before and after must agree to tell."""


def follow_strides(
    sequence: PoseSequence, stride: float | None, legs: NDArray[np.float64], shortest: float = 0.0
) -> tuple[PoseSequence, frozenset[tuple[int, Joint]]]:
    """`sequence` with its limbs' keypoints checked and filled against the same limb a stride (`stride`
    seconds, as the contacts tell) before and after, unchanged without a stride; and the video frames and
    keypoints the strides put out of the picture, which no gap filler may draw in. `legs`: the usual leg
    length per frame. Gaps at most `shortest` seconds long are left to the gap filler: between two
    keypoints a few frames apart a straight line is closer than another stride with its own noise."""
    times = sequence.times
    n = len(sequence)
    if stride is None or n < 3 or not stride > 0:
        return sequence, frozenset()
    if stride * (1 - STRIDE_SPREAD) >= times[-1] - times[0]:
        return sequence, frozenset()
    poses = sequence.editable()
    margin = EDGE * max(sequence.image_width, sequence.image_height)
    width, height = sequence.image_width, sequence.image_height
    joints = [j for _, limb in _LIMBS for j in limb]
    anchors = {j: anchor for anchor, limb in _LIMBS for j in limb}

    def offsets() -> NDArray[np.float64]:
        """Per frame and keypoint where it is against its anchor in leg lengths, NaN where not seen
        (filled or squeezed against the edge)."""
        result = np.full((n, len(joints), 2), np.nan)
        for i, pose in enumerate(poses):
            if pose is None or not np.isfinite(legs[i]) or not legs[i] > 0:
                continue
            for k, j in enumerate(joints):
                point, anchor = pose.get(j), pose.get(anchors[j])
                if point is None or anchor is None or point.is_interpolated:
                    continue
                if not margin <= point.position.x <= sequence.image_width - margin:
                    continue
                result[i, k] = (
                    (point.position - anchor.position).x / legs[i],
                    (point.position - anchor.position).y / legs[i],
                )
        return result

    seen = offsets()
    partners = _partners(times, seen, stride)

    def predicted(i: int, k: int) -> list[NDArray[np.float64]]:
        """Where keypoint `k` is in frame `i` against its anchor (leg lengths) as the strides before and
        after show it."""
        return [seen[p, k] for p in partners[:, i] if p >= 0 and np.isfinite(seen[p, k, 0])]

    # Wrong where far from both strides, which agree. One stride alone (at the clip's ends) tells not
    # which of the two is wrong.
    for i, pose in enumerate(poses):
        if pose is None:
            continue
        for k, j in enumerate(joints):
            if not np.isfinite(seen[i, k, 0]):
                continue
            around = predicted(i, k)
            if len(around) < 2 or np.linalg.norm(around[0] - around[1]) > _AGREE:
                continue
            if all(np.linalg.norm(seen[i, k] - p) > _OFF for p in around):
                del pose[j]
    seen = offsets()
    out: set[tuple[int, Joint]] = set()
    # Filled where missing, from the strides, bent towards the keypoints seen at the gap's ends.
    for k, j in enumerate(joints):
        guess = np.full((n, 2), np.nan)
        for i in range(n):
            around = predicted(i, k)
            if around and (len(around) < 2 or np.linalg.norm(around[0] - around[1]) <= _OFF):
                guess[i] = np.mean(around, axis=0)
        missing = [
            i
            for i, pose in enumerate(poses)
            if pose is not None and j not in pose and anchors[j] in pose and np.isfinite(guess[i, 0])
        ]
        for i in missing:
            pose = poses[i]
            assert pose is not None
            # Clearly beyond the picture's edge, not just at it, where the strides could be a little off.
            beyond = _AGREE * legs[i]
            at = pose[anchors[j]].position + Vector2(
                float(guess[i, 0] * legs[i]), float(guess[i, 1] * legs[i])
            )
            if not (-beyond <= at.x <= width + beyond and -beyond <= at.y <= height + beyond):
                out.add((sequence.frames[i].index, j))
        for start, end in runs(missing):
            if start > 0 and end < n - 1 and times[end + 1] - times[start - 1] <= shortest + 1e-9:
                continue
            ends = [
                seen[e, k] - guess[e] if 0 <= e < n and np.isfinite(seen[e, k, 0] + guess[e, 0]) else None
                for e in (start - 1, end + 1)
            ]
            # Only where the strides fit the keypoints seen at the gap's ends: this stride may differ.
            known = [r for r in ends if r is not None]
            if not known or any(np.linalg.norm(r) > _AGREE for r in known):
                continue
            for i in range(start, end + 1):
                pose = poses[i]
                assert pose is not None
                u = (i - start + 1) / (end - start + 2)
                a, b = ends
                shift = (
                    a * (1 - u) + b * u
                    if a is not None and b is not None
                    else a
                    if a is not None
                    else b
                    if b is not None
                    else np.zeros(2)
                )
                x, y = (guess[i] + shift) * legs[i]
                anchor = pose[anchors[j]]
                point = anchor.position + Vector2(float(x), float(y))
                # Out of the picture it would be a guess measured; showing it is `edges`' task.
                if margin <= point.x <= width - margin and 0 <= point.y <= height:
                    pose[j] = Keypoint(point, anchor.confidence, True)
    return sequence.with_joints(poses), frozenset(out)


def _partners(times: NDArray[np.float64], seen: NDArray[np.float64], stride: float) -> NDArray[np.int64]:
    """Per frame, the frames a stride back and forward whose limbs are most like those around it, within
    `STRIDE_SPREAD` of `stride` seconds; -1 where none can be told."""
    n = len(times)
    step = float(np.median(np.diff(times)))
    result = np.full((2, n), -1, dtype=np.int64)
    best = np.full((2, n), np.inf)
    # The frames within `_MATCH` seconds of each, as index ranges for running sums.
    first = np.searchsorted(times, times - _MATCH - 1e-9)
    last = np.searchsorted(times, times + _MATCH + 1e-9)
    for duration in np.arange(stride * (1 - STRIDE_SPREAD), stride * (1 + STRIDE_SPREAD) + step / 2, step):
        for row, sign in ((0, -1.0), (1, 1.0)):
            wanted = times + sign * duration
            near = np.clip(np.searchsorted(times, wanted), 1, n - 1)
            near = np.where(np.abs(times[near - 1] - wanted) <= np.abs(times[near] - wanted), near - 1, near)
            valid = np.abs(times[near] - wanted) <= step / 2
            unlike = np.linalg.norm(seen - seen[near], axis=2)
            shared = np.isfinite(unlike) & valid[:, None]
            total = np.concatenate([[0.0], np.cumsum(np.where(shared, unlike, 0.0).sum(axis=1))])
            count = np.concatenate([[0.0], np.cumsum(shared.sum(axis=1))])
            sums, counts = total[last] - total[first], count[last] - count[first]
            cost = np.where(valid & (counts >= 4), sums / np.maximum(counts, 1), np.inf)
            better = cost < best[row]
            best[row, better] = cost[better]
            result[row, better] = near[better]
    return result


def runs(indices: Sequence[int]) -> list[tuple[int, int]]:
    """Consecutive indices as first and last of each run."""
    found: list[tuple[int, int]] = []
    for i in indices:
        if found and i == found[-1][1] + 1:
            found[-1] = (found[-1][0], i)
        else:
            found.append((i, i))
    return found
