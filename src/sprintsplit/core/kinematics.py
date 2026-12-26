"""Sagittal-plane kinematics of single poses: angles, running direction and centre of mass.

All angles are in degrees. Segment angles are measured against the running direction, so values are
comparable regardless of the side the athlete was filmed from.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from sprintsplit.core.geometry import ZERO, Vector2
from sprintsplit.core.model import Joint, PoseCandidate, PoseSequence, Side


class RunningDirection(StrEnum):
    """Horizontal direction the athlete moves across the image."""

    RIGHTWARD = "rightward"
    LEFTWARD = "leftward"

    @property
    def sign(self) -> float:
        """+1 for rightward, -1 for leftward."""
        return 1.0 if self is RunningDirection.RIGHTWARD else -1.0

    @staticmethod
    def detect(
        sequence: PoseSequence,
        minimum_displacement: float = 10.0,
        background: Callable[[int], Vector2] = lambda index: ZERO,
    ) -> RunningDirection | None:
        """Direction from the net horizontal displacement of the hips against the `background`, by its
        movement per video frame (`background_offsets`): with a camera panning along they may stay or even
        drift back in the picture.

        Compares the medians of the first and last fifth of the hip positions (robust against outliers).
        Returns `None` if the hips move less than `minimum_displacement` pixels, e.g. in a clip that only
        shows the set position.
        """
        xs = [
            c.x - background(f.index).x
            for f in sequence.frames
            if f.pose is not None and (c := f.pose.hip_center) is not None
        ]
        if len(xs) < 2:
            return None
        n = max(1, len(xs) // 5)
        dx = statistics.median(xs[-n:]) - statistics.median(xs[:n])
        if abs(dx) < minimum_displacement:
            return None
        return RunningDirection.RIGHTWARD if dx > 0 else RunningDirection.LEFTWARD


def inner_angle(a: Vector2, vertex: Vector2, b: Vector2) -> float | None:
    """Angle at `vertex` between the rays to `a` and `b`, in 0..180°; 180° means fully extended.

    `None` if a ray has zero length.
    """
    return angle_between((vertex, a), (vertex, b))


def segment_angle(start: Vector2, end: Vector2, direction: RunningDirection) -> float | None:
    """Angle of the segment `start → end` against the forward horizontal, counter-clockwise, in -180..180°.

    0° points forward (in running direction), 90° straight up, 180° backward. `None` for a zero-length
    segment.
    """
    d = end - start
    if d.length_squared == 0:
        return None
    return math.degrees(math.atan2(d.y, d.x * direction.sign))


def angle_between(a: tuple[Vector2, Vector2], b: tuple[Vector2, Vector2]) -> float | None:
    """Angle between the directed segments `a` and `b`, in 0..180°. `None` if a segment has zero length."""
    u = a[1] - a[0]
    v = b[1] - b[0]
    if u.length_squared == 0 or v.length_squared == 0:
        return None
    return math.degrees(math.atan2(abs(u.cross(v)), u.dot(v)))


@dataclass(frozen=True, slots=True)
class JointAngles:
    """Sprint-relevant joint and segment angles of a single pose (degrees, side view).

    - knee: hip-knee-ankle, 180° = straight
    - hip: shoulder-hip-knee, 180° = straight body line
    - ankle: knee-ankle-big toe (needs foot keypoints)
    - elbow: shoulder-elbow-wrist
    - trunk lean: hip→neck line against the vertical, positive = leaning forward
    - shank: ankle→knee against the forward horizontal (90° = vertical, > 90° = knee behind ankle)
    - thigh: hip→knee against the forward horizontal (0° = horizontal forward, -90° = vertical down)
    - thigh separation: angle between both thighs

    Every value is `None` if a required landmark is missing.
    """

    pose: PoseCandidate
    direction: RunningDirection

    def shoulder_of(self, side: Side) -> Vector2 | None:
        """Shoulder of a side, falling back to the neck (the far shoulder is often hidden)."""
        shoulder = self.pose.position(Joint.shoulder(side))
        return shoulder if shoulder is not None else self.pose.position(Joint.NECK)

    def hip_of(self, side: Side) -> Vector2 | None:
        """Hip of a side, falling back to the hip centre."""
        hip = self.pose.position(Joint.hip(side))
        return hip if hip is not None else self.pose.hip_center

    def _shoulder_center(self) -> Vector2 | None:
        left = self.pose.position(Joint.LEFT_SHOULDER)
        right = self.pose.position(Joint.RIGHT_SHOULDER)
        if left is not None and right is not None:
            return (left + right) / 2
        return left if left is not None else right

    def _inner(self, a: Vector2 | None, vertex: Vector2 | None, b: Vector2 | None) -> float | None:
        if a is None or vertex is None or b is None:
            return None
        return inner_angle(a, vertex, b)

    def _segment(self, start: Vector2 | None, end: Vector2 | None) -> float | None:
        if start is None or end is None:
            return None
        return segment_angle(start, end, self.direction)

    def knee(self, side: Side) -> float | None:
        p = self.pose.position
        return self._inner(self.hip_of(side), p(Joint.knee(side)), p(Joint.ankle(side)))

    def hip(self, side: Side) -> float | None:
        return self._inner(self.shoulder_of(side), self.hip_of(side), self.pose.position(Joint.knee(side)))

    def ankle(self, side: Side) -> float | None:
        p = self.pose.position
        return self._inner(p(Joint.knee(side)), p(Joint.ankle(side)), p(Joint.big_toe(side)))

    def elbow(self, side: Side) -> float | None:
        p = self.pose.position
        return self._inner(p(Joint.shoulder(side)), p(Joint.elbow(side)), p(Joint.wrist(side)))

    def trunk_top(self) -> Vector2 | None:
        """The neck, else the middle of the shoulders."""
        neck = self.pose.position(Joint.NECK)
        return neck if neck is not None else self._shoulder_center()

    def trunk_lean(self) -> float | None:
        angle = self._segment(self.pose.hip_center, self.trunk_top())
        return None if angle is None else 90.0 - angle

    def shank(self, side: Side) -> float | None:
        return self._segment(self.pose.position(Joint.ankle(side)), self.pose.position(Joint.knee(side)))

    def thigh(self, side: Side) -> float | None:
        return self._segment(self.hip_of(side), self.pose.position(Joint.knee(side)))

    def thigh_separation(self) -> float | None:
        hl, kl = self.hip_of(Side.LEFT), self.pose.position(Joint.LEFT_KNEE)
        hr, kr = self.hip_of(Side.RIGHT), self.pose.position(Joint.RIGHT_KNEE)
        if hl is None or kl is None or hr is None or kr is None:
            return None
        return angle_between((hl, kl), (hr, kr))


class Sex(StrEnum):
    MALE = "male"
    FEMALE = "female"


@dataclass(frozen=True, slots=True)
class _SegmentTable:
    """Segment mass (percent of body mass) and CoM position (fraction of length from the proximal end)."""

    head: float
    trunk: float
    trunk_com: float
    upper_arm: tuple[float, float]
    forearm: tuple[float, float]
    hand: float
    thigh: tuple[float, float]
    shank: tuple[float, float]
    foot: tuple[float, float]


# de Leva (1996), Table 4.
_DE_LEVA = {
    Sex.MALE: _SegmentTable(
        6.94,
        43.46,
        0.4486,
        (2.71, 0.5772),
        (1.62, 0.4574),
        0.61,
        (14.16, 0.4095),
        (4.33, 0.4459),
        (1.37, 0.4415),
    ),
    Sex.FEMALE: _SegmentTable(
        6.68,
        42.57,
        0.4151,
        (2.55, 0.5754),
        (1.38, 0.4559),
        0.56,
        (14.78, 0.3612),
        (4.81, 0.4416),
        (1.29, 0.4014),
    ),
}


@dataclass(frozen=True, slots=True)
class CenterOfMassModel:
    """Whole-body centre of mass from a 2D segment model.

    Segment masses and CoM locations follow de Leva (1996), adapted to the available landmarks: the neck
    stands in for the cervicale, the head CoM sits between the ears (or at one ear or the nose), hand mass at
    the wrist and, without heel and big toe, foot mass at the ankle. Missing segments are left out and the
    remaining masses renormalised; trunk and both thighs are required.
    """

    sex: Sex = Sex.MALE

    def center_of_mass(self, pose: PoseCandidate) -> Vector2 | None:
        t = _DE_LEVA[self.sex]
        p = pose.position
        neck, hips = p(Joint.NECK), pose.hip_center
        if neck is None or hips is None:
            return None
        parts: list[tuple[float, Vector2]] = [(t.trunk, Vector2.lerp(neck, hips, t.trunk_com))]

        left_ear, right_ear = p(Joint.LEFT_EAR), p(Joint.RIGHT_EAR)
        if left_ear is not None and right_ear is not None:
            parts.append((t.head, (left_ear + right_ear) / 2))
        else:
            head = next((v for v in (left_ear, right_ear, p(Joint.NOSE)) if v is not None), None)
            if head is not None:
                parts.append((t.head, head))

        thighs = 0
        for s in Side:
            hip = p(Joint.hip(s))
            hip = hip if hip is not None else hips
            knee = p(Joint.knee(s))
            if knee is not None:
                parts.append((t.thigh[0], Vector2.lerp(hip, knee, t.thigh[1])))
                thighs += 1
                ankle = p(Joint.ankle(s))
                if ankle is not None:
                    parts.append((t.shank[0], Vector2.lerp(knee, ankle, t.shank[1])))
                    heel, toe = p(Joint.heel(s)), p(Joint.big_toe(s))
                    foot = (
                        Vector2.lerp(heel, toe, t.foot[1]) if heel is not None and toe is not None else ankle
                    )
                    parts.append((t.foot[0], foot))
            shoulder, elbow = p(Joint.shoulder(s)), p(Joint.elbow(s))
            if shoulder is not None and elbow is not None:
                parts.append((t.upper_arm[0], Vector2.lerp(shoulder, elbow, t.upper_arm[1])))
                wrist = p(Joint.wrist(s))
                if wrist is not None:
                    parts.append((t.forearm[0], Vector2.lerp(elbow, wrist, t.forearm[1])))
                    parts.append((t.hand, wrist))
        if thighs != 2:
            return None

        total = sum(mass for mass, _ in parts)
        x = sum(mass * at.x for mass, at in parts) / total
        y = sum(mass * at.y for mass, at in parts) / total
        return Vector2(x, y)


def body_centre(pose: PoseCandidate) -> Vector2 | None:
    """The centre of mass, or the hips where too little is seen to tell it.

    shortcut: the male model for everyone, while the centre of mass drawn in the video follows the athlete's
    sex; pass the sex on once the difference matters."""
    return CenterOfMassModel().center_of_mass(pose) or pose.hip_center
