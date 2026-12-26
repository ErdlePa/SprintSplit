"""Left and right limbs whose labels the detector has exchanged."""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sprintsplit.core.geometry import Vector2
from sprintsplit.core.model import Joint, Keypoint, PoseCandidate, PoseSequence, Side

type _Joints = dict[Joint, Keypoint]


@dataclass(frozen=True, slots=True)
class LeftRightCorrector:
    """Repairs left/right label swaps of the limbs over the whole clip.

    In side view the far leg or arm is partly hidden, and pose detectors exchange the labels of both limbs
    for some frames, mostly where the limbs cross, and keep them exchanged for a while. But a limb does not
    turn back halfway: the rear leg swinging forward passes the other one. So per limb group the order of
    the two limbs along the image's x axis (left minus right) is followed; it swings smoothly through zero
    where they cross, and a swap turns its sign. Each frame is kept or swapped such that the order
    accelerates least over the whole clip (Viterbi over pairs of neighbouring frames; an acceleration needs
    three): where the limbs overlap a swap costs nothing, a limb turning back there costs much, a swap
    while they are apart is a jump. Each swapped frame costs `prior` (in leg lengths, squared), so of two
    equally smooth labellings the detected one wins.

    Legs are not exchanged while the detector's left or right foot rests where it is: a swap of the detector
    would have made that label jump. A start needs this, where one foot stays in the block while the other
    passes it and stops, which looks just as smooth the other way round.

    And a footprint belongs to one foot, whichever toe the detector finds on it: where the label on it
    changes, the detector has exchanged the legs, and the labelling changes with it. That tells the swaps in
    the middle of a contact, where the other leg passes and the order says nothing. Frames of a contact with
    neither toe on the footprint have lost the foot, and their legs are dropped: left as they are, the outlier
    filter could take them for the way of the foot and drop the rest of the contact instead.
    """

    prior: float = 0.03
    duplicate: float = 0.1
    """Joints of both limbs closer than this (in leg lengths) tell nothing about their order."""
    cap: float = 0.5
    """Largest acceleration of one joint's order per frame that counts, in leg lengths."""
    rest: float = 0.08
    """A foot whose big toe or ankle stays within this distance (in leg lengths) for `rest_window` seconds
    around a frame rests: the ankle moves on as the foot rolls over the toes, a hidden toe is restless."""
    rest_window: float = 0.1
    rest_share: float = 0.75
    """Share of the frames of `rest_window` in which a toe, left or right, is seen on a footprint."""

    def apply(self, sequence: PoseSequence) -> PoseSequence:
        poses = sequence.editable()
        leg = _leg_length(poses)
        times = sequence.times
        reach = self.rest * leg
        footprints, strays = _footprints(poses, times, reach, self.rest_window, self.rest_share)
        for group in (Joint.leg(Side.LEFT), Joint.arm(Side.LEFT)):
            pairs = [(j, j.mirrored) for j in group]
            order = [_order(pose, pairs[1:], self.duplicate * leg) for pose in poses]
            changes: dict[int, bool] = {}
            if group == Joint.leg(Side.LEFT):
                for joint in (Joint.big_toe, Joint.ankle):
                    changes.update(
                        dict.fromkeys(_resting(poses, times, joint, reach, self.rest_window), False)
                    )
                changes |= footprints
            for i in _swapped(order, times, (self.prior * leg) ** 2, (self.cap * leg) ** 2, changes):
                pose = poses[i]
                if pose is not None:
                    _exchange(pose, pairs)
        for i in strays:
            pose = poses[i]
            if pose is None:
                continue
            for side in Side:
                for lost in Joint.leg(side):
                    if lost is not Joint.hip(side):
                        pose.pop(lost, None)
        return sequence.with_joints(poses)


def _exchange(pose: _Joints, pairs: list[tuple[Joint, Joint]]) -> None:
    for left, right in pairs:
        a, b = pose.pop(left, None), pose.pop(right, None)
        if b is not None:
            pose[left] = b
        if a is not None:
            pose[right] = a


def _off(point: Vector2, place: Vector2) -> float:
    return max(abs(point.x - place.x), abs(point.y - place.y))


def _footprints(
    poses: list[_Joints | None], times: NDArray[np.float64], reach: float, window: float, share: float
) -> tuple[dict[int, bool], frozenset[int]]:
    """Where a big toe, left or right, stays on one place for `window` seconds but for few frames: per frame
    of it whether the label on the place changes there (frames on which two footprints disagree are left
    out), and the frames in which both toes are seen elsewhere."""
    toes = [
        {s: k.position for s in Side if pose is not None and (k := pose.get(Joint.big_toe(s))) is not None}
        for pose in poses
    ]
    changes: dict[int, bool] = {}
    disputed: set[int] = set()
    strays: set[int] = set()
    for centre, time in enumerate(times):
        first = int(np.searchsorted(times, time - window / 2 - 1e-9))
        last = int(np.searchsorted(times, time + window / 2 + 1e-9))
        if times[last - 1] - times[first] < 0.8 * window:
            continue
        for place in toes[centre].values():
            on: dict[int, dict[Side, Vector2]] = {}
            for _ in range(2):  # around the toe first, then around where the toes on it are
                on = {
                    i: near
                    for i in range(first, last)
                    if (near := {s: p for s, p in toes[i].items() if _off(p, place) <= reach})
                }
                there = [p for near in on.values() for p in near.values()]
                if not there:
                    break
                place = Vector2(
                    float(np.median([p.x for p in there])), float(np.median([p.y for p in there]))
                )
            if len(on) < max(3, share * (last - first)):
                continue
            told = sorted((i, next(iter(near))) for i, near in on.items() if len(near) == 1)
            if len(told) < 2:
                continue
            # Both toes on it often: the feet stand together, and which of them is seen alone tells nothing.
            if len(on) - len(told) > (1 - share) * len(on) and len({side for _, side in told}) > 1:
                continue
            strays.update(i for i in range(told[0][0], told[-1][0]) if i not in on and len(toes[i]) == 2)
            for (before, side), (after, other) in itertools.pairwise(told):
                for i in range(before + 1, after + 1):
                    change = i == after and side is not other
                    if changes.setdefault(i, change) != change:
                        disputed.add(i)
    for i in disputed:
        del changes[i]
    return changes, frozenset(strays)


def _leg_length(poses: list[_Joints | None]) -> float:
    """Median hip-to-ankle length in pixels, 100 without any leg."""
    lengths = [
        hip.position.distance_to(ankle.position)
        for pose in poses
        if pose is not None
        for side in Side
        if (hip := pose.get(Joint.hip(side))) is not None
        and (ankle := pose.get(Joint.ankle(side))) is not None
    ]
    return float(np.median(lengths)) if lengths else 100.0


def _resting(
    poses: list[_Joints | None],
    times: NDArray[np.float64],
    joint: Callable[[Side], Joint],
    reach: float,
    window: float,
) -> frozenset[int]:
    """Frames around which the left or the right `joint` stays within `reach` pixels for `window` seconds."""
    found: set[int] = set()
    for side in Side:
        places = [None if p is None else p.get(joint(side)) for p in poses]
        for i, time in enumerate(times):
            first = int(np.searchsorted(times, time - window / 2 - 1e-9))
            last = int(np.searchsorted(times, time + window / 2 + 1e-9))
            seen = [k.position for k in places[first:last] if k is not None]
            # Seen all the way: a rest cannot be told across a gap or at an end of the clip.
            if len(seen) < last - first or times[last - 1] - times[first] < 0.8 * window:
                continue
            across = max(p.x for p in seen) - min(p.x for p in seen)
            up = max(p.y for p in seen) - min(p.y for p in seen)
            if max(across, up) <= reach:
                found.add(i)
    return frozenset(found)


def _order(pose: _Joints | None, pairs: list[tuple[Joint, Joint]], apart: float) -> list[float]:
    """Per pair, how far the left joint is right of the right one in the image; NaN without both, or with
    both closer than `apart` pixels: crossing there, or the detector put both on one limb, they tell
    nothing about the order."""
    found = [(pose.get(a), pose.get(b)) if pose is not None else (None, None) for a, b in pairs]
    return [
        math.nan
        if p is None or q is None or p.position.distance_to(q.position) < apart
        else p.position.x - q.position.x
        for p, q in found
    ]


def _swapped(
    order: list[list[float]],
    times: NDArray[np.float64],
    prior: float,
    cap: float,
    changes: dict[int, bool],
) -> list[int]:
    """The frames whose labels are to be exchanged, from the order of the limbs' joints per frame. Frames
    without any order follow the frame before. A joint's squared acceleration counts at most `cap`: one
    joint the detector put on the wrong limb must not outweigh all the others. At a frame in `changes` the
    labelling changes against the frame before or stays, as given there."""
    known = [i for i, values in enumerate(order) if not all(math.isnan(v) for v in values)]
    if len(known) < 3:
        return []
    values = np.array([order[i] for i in known], dtype=float)  # frames × pairs
    steps = np.diff(times[known])
    step = float(np.median(steps))
    signs = np.array((1.0, -1.0))

    def velocity(first: slice, second: slice, gaps: NDArray[np.float64]) -> NDArray[np.float64]:
        """frames × state of the first × state of the second × pairs, per frame interval."""
        moved: NDArray[np.float64] = (
            signs[None, None, :, None] * values[second][:, None, None]
            - signs[None, :, None, None] * values[first][:, None, None]
        )
        return moved * (step / gaps)[:, None, None, None]

    before = velocity(slice(0, -2), slice(1, -1), steps[:-1])
    after = velocity(slice(1, -1), slice(2, None), steps[1:])
    # cost[k, a, b, c] for the states of frames k, k + 1 and k + 2; a pair missing in one of them counts not.
    cost = np.nansum(np.minimum((after[:, None, :, :, :] - before[:, :, :, None, :]) ** 2, cap), axis=4)
    present = np.isfinite(values).sum(axis=1)
    unary = np.outer(present, (0.0, prior))

    def allowed(n: int) -> NDArray[np.float64]:
        """The cost of the states of the known frames n - 1 and n, from the changes between them."""
        flips = sum(bool(changes.get(i)) for i in range(known[n - 1] + 1, known[n] + 1))
        if flips % 2:
            return np.array(((_NEVER, 0.0), (0.0, _NEVER)))
        if flips or changes.get(known[n]) is False:
            return np.array(((0.0, _NEVER), (_NEVER, 0.0)))
        return np.zeros((2, 2))

    total = unary[0][:, None] + unary[1][None, :] + allowed(1)  # states of the first two frames
    back = []
    for k in range(len(cost)):
        options = total[:, :, None] + cost[k] + allowed(k + 2)[None, :, :]
        back.append(np.argmin(options, axis=0))
        total = np.min(options, axis=0) + unary[k + 2][None, :]
    b, c = np.unravel_index(int(np.argmin(total)), total.shape)
    states = [int(c), int(b)]
    for choice in reversed(back):
        states.append(int(choice[states[-1], states[-2]]))
    states.reverse()
    swapped = []
    # Back from the first frame with an order over the changes before and at it.
    state = states[0] ^ sum(bool(changes.get(i)) for i in range(1, known[0] + 1)) % 2
    by_frame = dict(zip(known, states, strict=True))
    for i in range(len(order)):
        # A frame without any order follows the frame before, or changes where a footprint says so.
        state = by_frame[i] if i in by_frame else state ^ bool(changes.get(i))
        if state:
            swapped.append(i)
    return swapped


_NEVER = 1e18
"""The cost of what must not happen."""


def exchange_legs(sequence: PoseSequence, frames: frozenset[int]) -> PoseSequence:
    """`sequence` with the labels of the legs exchanged in these video frames."""
    if not frames:
        return sequence

    def exchanged(pose: PoseCandidate) -> PoseCandidate:
        legs = set(Joint.leg(Side.LEFT)) | set(Joint.leg(Side.RIGHT))
        return PoseCandidate({(j.mirrored if j in legs else j): k for j, k in pose.joints.items()})

    return dataclasses.replace(
        sequence,
        frames=tuple(
            dataclasses.replace(f, pose=exchanged(f.pose)) if f.index in frames and f.pose is not None else f
            for f in sequence.frames
        ),
    )
