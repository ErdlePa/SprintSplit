"""Synthetic running stick figure for tests.

Sinusoidal hip/knee motion with the legs in anti-phase, moving across a 1920x1080 image. Units: pixels, y up.
"""

import dataclasses
import math
import random
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from sprintsplit.core.geometry import ZERO, Vector2
from sprintsplit.core.kinematics import RunningDirection
from sprintsplit.core.model import Joint, Keypoint, PoseCandidate, PoseFrame, PoseSequence, Side
from sprintsplit.core.perspective import PinholeCamera


def with_poses(seq: PoseSequence, poses: Mapping[int, PoseCandidate | None]) -> PoseSequence:
    """The sequence with the poses of some frames, by position, exchanged."""
    frames = tuple(dataclasses.replace(f, pose=poses[i]) if i in poses else f for i, f in enumerate(seq))
    return dataclasses.replace(seq, frames=frames)


def placed(
    pose: PoseCandidate, shift: Vector2 = ZERO, scale: float = 1, about: Vector2 = ZERO
) -> PoseCandidate:
    """The pose scaled about a point and moved."""
    return PoseCandidate(
        {
            j: dataclasses.replace(k, position=about + (k.position - about) * scale + shift)
            for j, k in pose.joints.items()
        }
    )


def mirrored(pose: PoseCandidate) -> PoseCandidate:
    """The pose with left and right exchanged, as the detector does at times."""
    return PoseCandidate({j.mirrored if j.side else j: k for j, k in pose.joints.items()})


def oblique_camera() -> PinholeCamera:
    """1.3 m high, 7 m beside the lane, turned 20° towards its start and tilted 8° down."""
    yaw, pitch = math.radians(-20), math.radians(8)
    ahead = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), -math.sin(pitch)])
    right = np.cross(ahead, [0, 0, 1])
    right /= np.linalg.norm(right)
    rows = (tuple(right.tolist()), tuple(np.cross(right, ahead).tolist()), tuple(ahead.tolist()))
    return PinholeCamera(1500, Vector2(960, 540), rows, (7.5, -7.0, 1.3))


def seen(camera: PinholeCamera, x: float, y: float, z: float = 0) -> Vector2:
    point = camera.project(x, y, z)
    assert point is not None
    return point


@dataclass(frozen=True)
class SyntheticRunner:
    frame_rate: float = 120.0
    duration: float = 1.0
    speed_pixels_per_second: float = 600.0
    step_frequency: float = 4.5  # steps per second; stride frequency is half of it
    start_x: float = 200.0
    hip_height: float = 500.0
    thigh_length: float = 180.0
    shank_length: float = 180.0
    direction: RunningDirection = RunningDirection.RIGHTWARD
    left_knee_bend: float = 0.0  # degrees the left knee bends more than the right one

    def pose(self, t: float) -> PoseCandidate:
        s = self.direction.sign
        hip = Vector2(self.start_x + s * self.speed_pixels_per_second * t, self.hip_height)
        phase = 2 * math.pi * (self.step_frequency / 2) * t
        j: dict[Joint, Vector2] = {Joint.ROOT: hip}
        j[Joint.LEFT_HIP] = hip + Vector2(-4 * s, 0)
        j[Joint.RIGHT_HIP] = hip + Vector2(4 * s, 0)
        neck = hip + Vector2(s * 60, 300)  # forward lean
        j[Joint.NECK] = neck
        j[Joint.NOSE] = neck + Vector2(s * 30, 60)
        j[Joint.LEFT_EAR] = neck + Vector2(s * 10, 55)
        j[Joint.RIGHT_EAR] = neck + Vector2(s * 14, 55)
        j[Joint.LEFT_SHOULDER] = neck + Vector2(-2, -10)
        j[Joint.RIGHT_SHOULDER] = neck + Vector2(2, -10)
        for side in Side:
            off = 0.0 if side is Side.LEFT else math.pi
            thigh_angle = -90 + 40 * math.sin(phase + off)  # degrees against the forward horizontal
            knee_flex = 50 + 40 * math.sin(phase + off + math.pi / 2)  # 10..90° flexion
            knee_flex += self.left_knee_bend if side is Side.LEFT else 0.0
            ta = math.radians(thigh_angle)
            knee = j[Joint.hip(side)] + Vector2(s * math.cos(ta), math.sin(ta)) * self.thigh_length
            sa = math.radians(thigh_angle - knee_flex)
            j[Joint.knee(side)] = knee
            j[Joint.ankle(side)] = knee + Vector2(s * math.cos(sa), math.sin(sa)) * self.shank_length
            elbow = j[Joint.shoulder(side)] + Vector2(s * 60 * math.sin(-phase - off), -80)
            j[Joint.elbow(side)] = elbow
            j[Joint.wrist(side)] = elbow + Vector2(s * 70, 20)
        return PoseCandidate({joint: Keypoint(p, confidence=0.9) for joint, p in j.items()})

    @property
    def times(self) -> list[float]:
        return [i / self.frame_rate for i in range(int(self.duration * self.frame_rate))]

    def sequence(self) -> PoseSequence:
        frames = tuple(PoseFrame(i, t, self.pose(t)) for i, t in enumerate(self.times))
        return PoseSequence(frames, self.frame_rate, 1920, 1080)


@dataclass(frozen=True)
class SyntheticSprinter:
    """Running with real ground contacts at known times: a planted foot stands still, the swing foot follows
    an arc to its next footprint and the knee follows from hip and ankle. Pixels, y up."""

    frame_rate: float = 120.0
    duration: float = 1.6
    speed: float = 2000.0
    step_time: float = 0.23
    contact_time: float = 0.11
    first_touchdown: float = 0.2
    ground: float = 100.0
    slope: float = 0.0  # rise of the ground per pixel (tilted camera)
    feet: bool = True  # heel and toe keypoints
    upright: float = 0.0
    """Seconds before the toe leaves the ground that the foot stands upright on it, the heel turned up about
    the toe; 0: the foot stays flat."""

    def contacts(self, side: Side) -> list[tuple[float, float]]:
        """Touchdown and toe-off times of one foot, including those outside the clip."""
        offset = 0.0 if side is Side.LEFT else self.step_time
        starts = (self.first_touchdown + offset + 2 * self.step_time * k for k in range(-2, 8))
        return [(t, t + self.contact_time) for t in starts]

    def footprints(self, side: Side) -> list[tuple[float, float, float]]:
        """Contacts with the horizontal position of the ankle: below the hip in mid contact."""
        return [(d, o, self.speed * (d + self.contact_time / 2)) for d, o in self.contacts(side)]

    def swing_progress(self, previous_contact: int, u: float) -> float:
        """Share of the way to the next footprint after the share `u` of the swing time."""
        return u

    def _ankle(self, t: float, side: Side) -> Vector2:
        prints = self.footprints(side)
        i = max(i for i, (down, _, _) in enumerate(prints) if down <= t)
        (_, off, x0), (down, _, x1) = prints[i], prints[min(i + 1, len(prints) - 1)]
        u = max(0.0, (t - off) / (down - off)) if down > off else 0.0
        x = x0 + (x1 - x0) * self.swing_progress(i, u)
        return Vector2(x, self.ground + self.slope * x + 40 + 150 * math.sin(math.pi * u))

    def _turn(self, t: float, side: Side) -> float:
        """How far (radians) the heel is turned up about the toe."""
        if not self.upright:
            return 0.0
        for _, off in self.contacts(side):
            # Turned up over twice `upright`, upright until as long after the toe-off, as long back.
            since = (t - off + 3 * self.upright) / (2 * self.upright)
            if 0 <= since <= 4:
                return math.pi / 2 * min(1.0, since, 4 - since)
        return 0.0

    def hip(self, t: float) -> Vector2:
        x = self.speed * t
        return Vector2(x, self.ground + self.slope * x + 360 + 8 * math.cos(2 * math.pi * t / self.step_time))

    def upper_body(self, t: float) -> dict[Joint, Vector2]:
        neck = self.hip(t) + Vector2(40, 260)
        shoulders = {Joint.shoulder(side): neck for side in Side}
        return {Joint.NECK: neck, Joint.NOSE: neck + Vector2(20, 60), **shoulders}

    def pose(self, t: float) -> PoseCandidate:
        hip = self.hip(t)
        j = {Joint.ROOT: hip, **self.upper_body(t)}
        for side in Side:
            ankle = self._ankle(t, side)
            leg = ankle - hip
            d = min(math.sqrt(leg.length_squared), 359.9)
            bend = math.acos(d / 360)  # thigh and shank 180 each; the knee points forward
            angle = math.atan2(leg.y, leg.x) + bend
            j[Joint.hip(side)] = hip
            j[Joint.knee(side)] = hip + Vector2(math.cos(angle), math.sin(angle)) * 180
            j[Joint.ankle(side)] = ankle
            if self.feet:
                toe = ankle + Vector2(40, -40)
                turn = self._turn(t, side)
                j[Joint.heel(side)] = toe + Vector2(-60 * math.cos(turn), 60 * math.sin(turn))
                j[Joint.big_toe(side)] = toe
        return PoseCandidate({joint: Keypoint(p, confidence=0.9) for joint, p in j.items()})

    def sequence(self, noise: float = 0.0, seed: int = 0) -> PoseSequence:
        rng = random.Random(seed)
        frames = []
        for i in range(int(self.duration * self.frame_rate)):
            pose = self.pose(i / self.frame_rate)
            joints = {
                joint: Keypoint(k.position + Vector2(rng.gauss(0, noise), rng.gauss(0, noise)), k.confidence)
                for joint, k in pose.joints.items()
            }
            frames.append(PoseFrame(i, i / self.frame_rate, PoseCandidate(joints)))
        return PoseSequence(tuple(frames), self.frame_rate, 4000, 1080)


@dataclass(frozen=True)
class SyntheticStarter(SyntheticSprinter):
    """A block start: still in the set position with the hands on the ground, then accelerating. The left foot
    is in the front block, the right one leaves first."""

    duration: float = 2.0
    onset: float = 0.8
    acceleration: float = 2500.0

    REAR_EXIT = 0.18
    FRONT_EXIT = 0.34
    # Touchdown, toe-off (seconds after the onset) of the first steps: right, left, right, left.
    STEPS = ((0.38, 0.57), (0.62, 0.80), (0.86, 1.02), (1.08, 1.23), (1.30, 1.44), (1.51, 1.65))

    def _moved(self, t: float) -> float:
        return float(0.5 * self.acceleration * max(0.0, t - self.onset) ** 2)

    def footprints(self, side: Side) -> list[tuple[float, float, float]]:
        t0 = self.onset
        block = (
            (-1.0, t0 + self.FRONT_EXIT, -80.0) if side is Side.LEFT else (-1.0, t0 + self.REAR_EXIT, -220.0)
        )
        own = self.STEPS[1::2] if side is Side.LEFT else self.STEPS[0::2]
        return [block, *((t0 + d, t0 + o, self._moved(t0 + (d + o) / 2)) for d, o in own)]

    def contacts(self, side: Side) -> list[tuple[float, float]]:
        return [(d, o) for d, o, _ in self.footprints(side)[1:]]

    def swing_progress(self, previous_contact: int, u: float) -> float:
        return u * u if previous_contact == 0 else u  # out of the block the foot starts from rest

    def hip(self, t: float) -> Vector2:
        rise = min(1.0, max(0.0, t - self.onset) / 0.8) ** 2
        return Vector2(self._moved(t), self.ground + 290 + 100 * rise)

    def upper_body(self, t: float) -> dict[Joint, Vector2]:
        rise = min(1.0, max(0.0, t - self.onset) / 0.8) ** 2
        neck = self.hip(t) + Vector2.lerp(Vector2(220, -70), Vector2(90, 240), rise)
        wrist = Vector2.lerp(Vector2(220, self.ground + 10), neck + Vector2(30, -150), min(1.0, 4 * rise))
        result = {Joint.NECK: neck, Joint.NOSE: neck + Vector2(50, 20)}
        for side in Side:
            result |= {Joint.shoulder(side): neck, Joint.wrist(side): wrist}
        return result
