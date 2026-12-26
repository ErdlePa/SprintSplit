"""Keypoints that cannot be where they are: dropped, and put back on their way where that is told."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from sprintsplit.core.configuration import PostProcessingSettings
from sprintsplit.core.errors import InvalidDataError
from sprintsplit.core.gait import runs
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.model import Joint, Keypoint, PoseSequence, Side

type _Joints = dict[Joint, Keypoint]


def _position(poses: list[_Joints | None], index: int, joint: Joint) -> Vector2 | None:
    pose = poses[index]
    keypoint = pose.get(joint) if pose is not None else None
    return keypoint.position if keypoint is not None else None


_BONES: tuple[tuple[Joint, Joint], ...] = tuple(
    pair
    for side in Side
    for pair in (
        (Joint.hip(side), Joint.knee(side)),
        (Joint.knee(side), Joint.ankle(side)),
        (Joint.ankle(side), Joint.heel(side)),
        (Joint.ankle(side), Joint.big_toe(side)),
        (Joint.big_toe(side), Joint.small_toe(side)),
        (Joint.shoulder(side), Joint.elbow(side)),
        (Joint.elbow(side), Joint.wrist(side)),
    )
)
"""Limb bones from the body outwards: a bone too long drops its outer joint."""
_MINIMUM_NEIGHBOURS = 4
_TRIMMED = 0.75
"""Share of a keypoint's neighbours the robust fit starts from."""
_DISTORTION = 0.75
"""A bone shorter than this share of its usual length (a quarter shorter), or longer than its inverse (a
third longer), is distorted."""


@dataclass(frozen=True, slots=True)
class OutlierFilter:
    """Drops keypoints that cannot be where they are, so that the gap filler puts them back on their way.

    A keypoint off the path of its neighbours in time (a robust quadratic fit, which a few wrong neighbours do
    not pull along) by more than `outlier_deviation_ratio` leg lengths jumped there for a frame or two.
    Keypoints that jump off by more than `long_outlier_deviation_ratio` and back within
    `long_outlier_window` seconds, off the way bridging them, with a limb bone at them a quarter shorter
    or a third longer than usual somewhere in between, stayed off for those frames.

    A limb bone `maximum_bone_stretch` times longer than usual around that time has a wrong end: the outer
    one, unless the bone before it is distorted too. Shorter is allowed: a bone may point towards the
    camera.

    Legs no body can take are dropped first, so that they are no anchors: a knee bent forward (against the way
    knees bend in the clip), a heel or toe far from its ankle, a leg drawn on top of the other one.

    A foot's keypoint dropped for at most `outlier_refill_duration` seconds, a limb's for at most
    `outlier_window`, is put back where it was against its parent joint before and after, moving along
    with it: a toe stays on its foot, and a knee is not made up for a whole step.
    """

    settings: PostProcessingSettings = field(default_factory=PostProcessingSettings)

    def apply(self, sequence: PoseSequence) -> PoseSequence:
        times = sequence.times
        legs = self.usual_legs(sequence)
        if not np.isfinite(legs).any():
            return sequence
        poses = sequence.editable()
        dropped: dict[Joint, set[int]] = {joint: set() for joint in Joint}
        # Legs no body can take are no anchors for anything else, and are not rebuilt from their neighbours;
        # only a foot is put back on its ankle, as it keeps its shape.
        for i, joints in enumerate(_impossible_legs(times, poses, legs)):
            pose = poses[i]
            for joint in joints:
                if pose is not None and pose.pop(joint, None) is not None and joint in _FOOT:
                    dropped[joint].add(i)
        distorted = self._distorted(times, poses)
        for blocks in (True, False):  # the blocks first: their neighbours seem off the way otherwise
            current = sequence.with_joints(poses)
            for joint in Joint:
                track = current.track_array(joint)
                if blocks:  # all of a block, if a bone at it is distorted anywhere in it
                    hits = [
                        i
                        for block in self._blocks(times, track, legs)
                        if distorted[joint][block].any()
                        for i in block
                    ]
                else:
                    hits = self._jumps(
                        times,
                        track,
                        legs,
                        self.settings.outlier_window,
                        2,
                        self.settings.outlier_deviation_ratio,
                    )
                for i in hits:
                    pose = poses[i]
                    assert pose is not None
                    del pose[joint]
                    dropped[joint].add(i)
        bones = self._bone_ratios(times, poses)
        for parent, child in _BONES:
            usual_length = bones[parent, child][1]
            lengths = usual_length * bones[parent, child][0]
            stretched = lengths > np.maximum(
                self.settings.maximum_bone_stretch * usual_length, usual_length + 0.1 * legs
            )
            # The wrong end is the parent if the bone before it is distorted then too, else the child.
            above = _PARENT_OF.get(parent)
            for i in np.flatnonzero(stretched).tolist():
                pose = poses[i]
                assert pose is not None
                wrong = child
                if above is not None and _distortion(bones[above, parent][0][i]):
                    wrong = parent
                if wrong in pose:
                    del pose[wrong]
                    dropped[wrong].add(i)
        for parent, child in _BONES:
            self._refill(times, poses, parent, child, dropped[child])
        return sequence.with_joints(poses)

    def _blocks(
        self, times: NDArray[np.float64], track: NDArray[np.float64], legs: NDArray[np.float64]
    ) -> list[range]:
        """Runs of keypoints entered and left by a jump and off the cubic way bridging them, by more than
        `long_outlier_deviation_ratio` leg lengths. A jump is off every line through two of the three
        keypoints before (or after): on one of them, the third is the wrong one, not the run."""
        n = len(track)
        present = np.isfinite(track[:, 0])
        seen = np.flatnonzero(present)
        result: list[range] = []

        def jumps(i: int, step: int, limit: float) -> bool:
            """Against the keypoints before (`step` -1) or after (1), of which the next two are seen."""
            if np.linalg.norm(track[i] - (2 * track[i + step] - track[i + 2 * step])) <= limit:
                return False
            beyond = seen[seen < i][:-4:-1] if step < 0 else seen[seen > i][:3]
            near = [
                k for k in beyond.tolist() if abs(times[k] - times[i]) <= self.settings.long_outlier_window
            ]
            return all(
                np.linalg.norm(track[i] - (track[p] + (track[p] - track[q]) * ((i - p) / (p - q)))) > limit
                for p, q in itertools.combinations(near, 2)
            )

        a = 2
        while a < n - 2:
            limit = self.settings.long_outlier_deviation_ratio * legs[a]
            if not (present[a - 2 : a + 1].all() and limit > 0) or not jumps(a, -1, limit):
                a += 1
                continue
            found = None
            b = a
            while (
                b + 2 < n
                and times[b] - times[a] <= self.settings.long_outlier_window + 1e-9
                and present[b : b + 3].all()
            ):
                if jumps(b, 1, limit) and self._off_bridge(times, track, a, b, limit):
                    found = b
                    break
                b += 1
            if found is None:
                a += 1
                continue
            result.append(range(a, found + 1))
            a = found + 1
        return result

    @staticmethod
    def _off_bridge(
        times: NDArray[np.float64], track: NDArray[np.float64], a: int, b: int, limit: float
    ) -> bool:
        """Whether every keypoint from `a` to `b` is off the cubic Hermite curve from the keypoint before
        `a` to the one after `b`, with the speeds there."""
        t0, t1 = times[a - 1], times[b + 1]
        span = t1 - t0
        if not (times[a - 1] > times[a - 2] and times[b + 2] > times[b + 1] and span > 0):
            return False  # frames with the same time tell no speed
        p0, p1 = track[a - 1], track[b + 1]
        m0 = (track[a - 1] - track[a - 2]) / (times[a - 1] - times[a - 2]) * span
        m1 = (track[b + 2] - track[b + 1]) / (times[b + 2] - times[b + 1]) * span
        u = ((times[a : b + 1] - t0) / span)[:, None]
        bridge = (
            (2 * u**3 - 3 * u**2 + 1) * p0
            + (u**3 - 2 * u**2 + u) * m0
            + (-2 * u**3 + 3 * u**2) * p1
            + (u**3 - u**2) * m1
        )
        return bool((np.linalg.norm(track[a : b + 1] - bridge, axis=1) > limit).all())

    def _bone_ratios(
        self, times: NDArray[np.float64], poses: list[_Joints | None]
    ) -> dict[tuple[Joint, Joint], tuple[NDArray[np.float64], NDArray[np.float64]]]:
        """Per limb bone and frame, its length as a share of its usual length then, and that usual length."""
        result = {}
        for parent, child in _BONES:
            lengths = np.full(len(poses), np.nan)
            for i in range(len(poses)):
                a, b = _position(poses, i, parent), _position(poses, i, child)
                if a is not None and b is not None:
                    lengths[i] = a.distance_to(b)
            usual = _rolling_median(times, lengths, self.settings.bone_length_window)
            result[parent, child] = (lengths / usual, usual)
        return result

    def _distorted(
        self, times: NDArray[np.float64], poses: list[_Joints | None]
    ) -> dict[Joint, NDArray[np.bool_]]:
        """Per joint and frame, whether a limb bone at it is distorted then."""
        result = {joint: np.zeros(len(poses), dtype=bool) for joint in Joint}
        for (parent, child), (ratio, _) in self._bone_ratios(times, poses).items():
            off = _distortion(ratio)
            result[parent] |= off
            result[child] |= off
        return result

    def _refill(
        self,
        times: NDArray[np.float64],
        poses: list[_Joints | None],
        parent: Joint,
        child: Joint,
        dropped: set[int],
    ) -> None:
        """Puts `child` back into runs of frames it was dropped from, with the parent seen throughout: where
        it was against the parent before and after (turned between), or else where it usually is against the
        bone before the parent (a toe against the shank)."""
        grandparent = _PARENT_OF.get(parent)
        template = None if grandparent is None else _usual_offset(poses, grandparent, parent, child)
        # A foot keeps its shape against the ankle; a limb turns at its joint within a fraction of a second.
        longest = self.settings.outlier_refill_duration if child in _FOOT else self.settings.outlier_window
        for start, end in runs(sorted(dropped)):
            if times[end] - times[start] > longest + 1e-9:
                continue
            bases = [_position(poses, k, parent) for k in range(start, end + 1)]
            if any(q is None for q in bases):
                continue
            first, last = start - 1, end + 1
            ends = [
                (_position(poses, k, child), _position(poses, k, parent))
                if 0 <= k < len(poses)
                else (None, None)
                for k in (first, last)
            ]
            (a, pa), (b, pb) = ends
            for k, base in zip(range(start, end + 1), bases, strict=True):
                assert base is not None
                pose = poses[k]
                assert pose is not None
                confidence = pose[parent].confidence
                if a is not None and pa is not None and b is not None and pb is not None:
                    u = float((times[k] - times[first]) / (times[last] - times[first]))
                    pose[child] = Keypoint(base + _turned(a - pa, b - pb, u), confidence, True)
                elif template is not None and grandparent is not None:
                    above = _position(poses, k, grandparent)
                    if above is not None and (bone := base - above).length > 0:
                        along = bone / bone.length
                        offset = along * template.x + Vector2(-along.y, along.x) * template.y
                        pose[child] = Keypoint(base + offset, confidence, True)

    def usual_legs(self, sequence: PoseSequence) -> NDArray[np.float64]:
        """The leg length (thigh and shank) usual around each frame."""
        legs = np.full(len(sequence), np.nan)
        for i, frame in enumerate(sequence.frames):
            pose = frame.pose
            found = [] if pose is None else [n for s in Side if (n := pose.leg_length(s)) is not None]
            if found:
                legs[i] = max(found)
        usual = _rolling_median(sequence.times, legs, self.settings.bone_length_window)
        known = np.isfinite(usual)
        if not known.any():
            return usual
        return np.where(known, usual, float(np.median(usual[known])))

    def _jumps(
        self,
        times: NDArray[np.float64],
        track: NDArray[np.float64],
        legs: NDArray[np.float64],
        window: float,
        degree: int,
        deviation: float,
    ) -> list[int]:
        """The keypoints off a robust fit of the given degree to their neighbours within `window` seconds by
        more than `deviation` leg lengths."""
        present = np.flatnonzero(np.isfinite(track[:, 0]))
        result = []
        suspects = self._suspects(times, track, legs, window, degree, deviation)
        for i in present[suspects[present]]:
            near = present[(np.abs(times[present] - times[i]) <= window + 1e-9) & (present != i)]
            if len(near) < degree + 2 or not (near < i).any() or not (near > i).any():
                continue
            limit = deviation * legs[i]
            if not limit > 0:
                continue
            dt = times[near] - times[i]
            basis = np.column_stack([dt**p for p in range(degree + 1)])
            values = track[near]
            # Started without the worst quarter of the neighbours (refitted until they stay the same), so
            # that a few frames off together do not pull the fit their way; then Tukey's bisquare.
            weights = np.ones(len(near))
            for _ in range(4):
                w = basis * weights[:, None]
                coefficients = np.linalg.lstsq(w.T @ basis, w.T @ values, rcond=None)[0]
                residuals = np.linalg.norm(values - basis @ coefficients, axis=1)
                kept = residuals <= np.quantile(residuals, _TRIMMED)
                if (kept == (weights > 0)).all():
                    break
                weights = kept.astype(float)
            for _ in range(5):
                w = basis * weights[:, None]
                coefficients = np.linalg.lstsq(w.T @ basis, w.T @ values, rcond=None)[0]
                residuals = np.linalg.norm(values - basis @ coefficients, axis=1)
                weights = np.clip(1 - (residuals / limit) ** 2, 0, None) ** 2
                if weights.sum() < degree + 1:
                    break
            if weights.sum() >= degree + 1 and float(np.linalg.norm(track[i] - coefficients[0])) > limit:
                result.append(int(i))
        return result

    def _suspects(
        self,
        times: NDArray[np.float64],
        track: NDArray[np.float64],
        legs: NDArray[np.float64],
        window: float,
        degree: int,
        deviation: float,
    ) -> NDArray[np.bool_]:
        """Keypoints worth the robust fit: off a plain fit to their neighbours by more than a third of the
        limit, which a few frames off together pull towards them (fitted at once for evenly spaced frames)."""
        steps = np.diff(times)
        if len(times) < 3 or not (steps > 0).all():
            return np.ones(len(times), dtype=bool)
        step = float(np.median(steps))
        half = max(1, round(window / step + 1e-9))
        shifts = [k for k in range(-half, half + 1) if k != 0]
        basis = np.array([[(k * step) ** p for p in range(degree + 1)] for k in shifts])  # (K, degree + 1)
        padded = np.pad(track, ((half, half), (0, 0)), constant_values=np.nan)
        values = np.stack([padded[half + k : half + k + len(track)] for k in shifts], axis=1)  # (n, K, 2)
        seen = np.isfinite(values[:, :, 0])
        filled = np.where(seen[:, :, None], values, 0.0)
        # The plain least-squares fit of each keypoint's neighbours, all keypoints at once.
        normal = np.einsum("nk,ka,kb->nab", seen.astype(float), basis, basis)
        right = np.einsum("ka,nkc->nac", basis, filled)
        before = seen[:, : len(shifts) // 2].any(axis=1)
        after = seen[:, len(shifts) // 2 :].any(axis=1)
        enough = (seen.sum(axis=1) >= max(_MINIMUM_NEIGHBOURS, degree + 2)) & before & after
        prediction = np.full_like(track, np.nan)
        if enough.any():
            prediction[enough] = np.linalg.solve(normal[enough], right[enough])[:, 0, :]
        off = np.linalg.norm(track - prediction, axis=1)
        uneven = np.abs(np.diff(times, prepend=times[0] - step) - step) > 0.25 * step
        # Without enough neighbours the robust fit does not judge either.
        return (enough & (off > 0.3 * deviation * legs)) | uneven


_PARENT_OF = {child: parent for parent, child in _BONES}
_FOOT = frozenset(j for side in Side for j in (Joint.heel(side), Joint.big_toe(side), Joint.small_toe(side)))
_HINGE = math.radians(25)
"""How far a knee may seem bent the wrong way (forward) before its knee and ankle count as wrong: a leg
turned out of the side view, or seen obliquely, bends a little the wrong way in the picture."""
_BENT = math.radians(30)
"""A knee bent this much shows which way knees bend in the clip."""
_ONE_WAY = 0.8
"""The share of such knees that must bend the same way for the clip to tell it."""
_ON_ONE = 0.12
"""Leg lengths within which both knees and both ankles lie when both legs are drawn on one."""
_LOOK = 0.2
"""Seconds around such frames within which the legs are seen apart to tell which one is drawn twice."""
_FOOT_REACH = 0.4
"""Leg lengths a heel or toe lies from its ankle at most (a foot is some 0.22 of the leg): farther, it is
the other foot's."""


def _bend(pose: _Joints, side: Side) -> float | None:
    """The knee's angle in the picture from the thigh's direction to the shank's, signed."""
    hip, knee, ankle = (pose.get(j) for j in (Joint.hip(side), Joint.knee(side), Joint.ankle(side)))
    if hip is None or knee is None or ankle is None:
        return None
    t, s = knee.position - hip.position, ankle.position - knee.position
    return math.atan2(t.x * s.y - t.y * s.x, t.x * s.x + t.y * s.y)


def _bent_knees(poses: list[_Joints | None]) -> list[set[Joint]]:
    """Per frame, knee and ankle of a knee bent forward: against the way knees bend in the clip."""
    result: list[set[Joint]] = [set() for _ in poses]
    bends = [[_bend(p, side) if p is not None else None for side in Side] for p in poses]
    clear = [b for frame in bends for b in frame if b is not None and abs(b) > _BENT]
    # Only where knees clearly bend one way in the picture: a side view of one run.
    share = float(np.mean(np.sign(clear))) if clear else 0.0
    way = float(np.sign(share)) if abs(share) >= 2 * _ONE_WAY - 1 else 0.0
    for i, frame in enumerate(bends):
        for side, b in zip(Side, frame, strict=True):
            if way and b is not None and b * way < -_HINGE:
                result[i] |= {Joint.knee(side), Joint.ankle(side)}
    return result


def _far_feet(poses: list[_Joints | None], legs: NDArray[np.float64]) -> list[set[Joint]]:
    """Per frame, the heels and toes far from their ankle while another point of the same foot is near it
    (all of a foot far from its ankle tells of a wrong ankle, which the jumps show)."""
    result: list[set[Joint]] = [set() for _ in poses]
    for k, pose in enumerate(poses):
        if pose is None or not np.isfinite(legs[k]):
            continue
        for side in Side:
            ankle = pose.get(Joint.ankle(side))
            if ankle is None:
                continue
            reach = {
                j: ankle.position.distance_to(point.position) <= _FOOT_REACH * legs[k]
                for j in _FOOT
                if j.side is side and (point := pose.get(j)) is not None
            }
            if any(reach.values()):
                result[k] |= {j for j, near in reach.items() if not near}
    return result


def without_impossible(sequence: PoseSequence, legs: NDArray[np.float64]) -> PoseSequence:
    """The sequence without knees and ankles of knees bent forward, and without heels and toes far from
    their ankle."""
    poses = sequence.editable()
    wrong = [a | b for a, b in zip(_bent_knees(poses), _far_feet(poses, legs), strict=True)]
    for pose, joints in zip(poses, wrong, strict=True):
        for joint in joints:
            if pose is not None:
                pose.pop(joint, None)
    return sequence.with_joints(poses)


def _impossible_legs(
    times: NDArray[np.float64], poses: list[_Joints | None], legs: NDArray[np.float64]
) -> list[set[Joint]]:
    """Per frame, the keypoints of legs no body can take: a knee bent forward (against the way knees bend
    in the clip), a heel or toe far from its ankle, and a leg drawn on top of the other one, which the
    frames around show elsewhere."""
    result = [a | b for a, b in zip(_bent_knees(poses), _far_feet(poses, legs), strict=True)]
    lower = {side: (Joint.knee(side), Joint.ankle(side)) for side in Side}

    def on_one(k: int) -> bool:
        pose = poses[k]
        if pose is None or not np.isfinite(legs[k]):
            return False
        near = []
        for a, b in zip(lower[Side.LEFT], lower[Side.RIGHT], strict=True):
            p, q = pose.get(a), pose.get(b)
            near.append(
                p is not None and q is not None and p.position.distance_to(q.position) < _ON_ONE * legs[k]
            )
        return all(near)

    doubled = [k for k in range(len(poses)) if on_one(k)]
    for start, end in runs(doubled):
        apart = {
            k: min(abs(times[k] - times[start]), abs(times[k] - times[end]))
            for k in range(len(poses))
            if not start <= k <= end and not on_one(k)
        }
        # The leg drawn twice is the one seen far from there just before or after.
        off: dict[Side, float] = {}
        for side in Side:
            seen = [
                (gap, a, here)
                for k, gap in apart.items()
                if gap <= _LOOK
                and (a := _position(poses, k, Joint.ankle(side))) is not None
                and (here := _position(poses, start if k < start else end, Joint.ankle(side))) is not None
            ]
            if seen:
                _, a, here = min(seen, key=lambda found: found[0])
                off[side] = a.distance_to(here)
        if len(off) < len(Side):
            continue
        twice = max(off, key=lambda side: off[side])
        # Feet side by side (standing) leave both legs close: only one leg clearly elsewhere tells.
        if off[twice] - min(off.values()) <= _ON_ONE * float(np.nanmedian(legs[start : end + 1])):
            continue
        for k in range(start, end + 1):
            result[k] |= {*lower[twice], *(j for j in _FOOT if j.side is twice)}
    return result


def _distortion[T: (float, NDArray[np.float64])](ratio: T) -> T:
    """Whether a bone of `ratio` times its usual length is distorted (False where unknown)."""
    return (ratio > 1 / _DISTORTION) | (ratio < _DISTORTION)  # type: ignore[return-value]


def _turned(first: Vector2, second: Vector2, share: float) -> Vector2:
    """Between two offsets: turned and stretched from the first to the second (the shorter way round), as a
    limb does."""
    a0, a1 = math.atan2(first.y, first.x), math.atan2(second.y, second.x)
    angle = a0 + math.remainder(a1 - a0, math.tau) * share
    length = first.length + (second.length - first.length) * share
    return Vector2(math.cos(angle), math.sin(angle)) * length


def _usual_offset(
    poses: list[_Joints | None], grandparent: Joint, parent: Joint, child: Joint
) -> Vector2 | None:
    """The median of where `child` is against `parent`, along and across the bone from `grandparent`."""
    found = []
    for k in range(len(poses)):
        g, p, c = (_position(poses, k, j) for j in (grandparent, parent, child))
        if g is not None and p is not None and c is not None and (bone := p - g).length > 0:
            along, offset = bone / bone.length, c - p
            found.append((offset.x * along.x + offset.y * along.y, offset.y * along.x - offset.x * along.y))
    if len(found) < 5:
        return None
    x, y = np.median(np.array(found), axis=0).tolist()
    return Vector2(x, y)


def _rolling_median(
    times: NDArray[np.float64], values: NDArray[np.float64], window: float
) -> NDArray[np.float64]:
    """The median of the finite values within `window / 2` seconds of each time; NaN with fewer than five."""
    result = np.full(len(values), np.nan)
    if (np.diff(times) < 0).any():  # never for frames in order of their presentation times
        raise InvalidDataError("frame times out of order")
    if not len(values):
        return result
    starts = np.searchsorted(times, times - window / 2, side="left")
    stops = np.searchsorted(times, times + window / 2, side="right")
    # All windows at once, one row each: sorted, what is missing goes to the end.
    columns = starts[:, None] + np.arange(int((stops - starts).max()))
    near = np.where(columns < stops[:, None], values[np.minimum(columns, len(values) - 1)], np.nan)
    near = np.sort(np.where(np.isfinite(near), near, np.nan), axis=1)
    counts = np.isfinite(near).sum(axis=1)
    rows = np.flatnonzero(counts >= 5)
    middle = counts[rows] // 2
    result[rows] = (near[rows, middle - (counts[rows] % 2 == 0)] + near[rows, middle]) / 2
    return result
