"""Pose data model: body landmarks, poses per frame and the athlete's pose sequence.

All positions are pixels of the upright image, origin bottom-left, y up (see `geometry`). Times are
presentation times in seconds of real time (slow-motion corrected).
"""

from __future__ import annotations

import bisect
import dataclasses
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from sprintsplit.core.errors import InvalidDataError
from sprintsplit.core.geometry import Rect2, Vector2
from sprintsplit.core.serialization import (
    JSONObject,
    read_bool,
    read_field,
    read_float,
    read_int,
    read_list,
    read_object,
)


class Side(StrEnum):
    """Body side."""

    LEFT = "left"
    RIGHT = "right"

    @property
    def opposite(self) -> Side:
        return Side.RIGHT if self is Side.LEFT else Side.LEFT


class Joint(StrEnum):
    """Body landmarks. The values are the names used in stored files.

    Heel and toes come from foot-capable models such as RTMPose Halpe-26 and are optional everywhere.
    `ROOT` is the centre between the hips.
    """

    NOSE = "nose"
    LEFT_EYE = "leftEye"
    RIGHT_EYE = "rightEye"
    LEFT_EAR = "leftEar"
    RIGHT_EAR = "rightEar"
    NECK = "neck"
    LEFT_SHOULDER = "leftShoulder"
    RIGHT_SHOULDER = "rightShoulder"
    LEFT_ELBOW = "leftElbow"
    RIGHT_ELBOW = "rightElbow"
    LEFT_WRIST = "leftWrist"
    RIGHT_WRIST = "rightWrist"
    ROOT = "root"
    LEFT_HIP = "leftHip"
    RIGHT_HIP = "rightHip"
    LEFT_KNEE = "leftKnee"
    RIGHT_KNEE = "rightKnee"
    LEFT_ANKLE = "leftAnkle"
    RIGHT_ANKLE = "rightAnkle"
    LEFT_HEEL = "leftHeel"
    RIGHT_HEEL = "rightHeel"
    LEFT_BIG_TOE = "leftBigToe"
    RIGHT_BIG_TOE = "rightBigToe"
    LEFT_SMALL_TOE = "leftSmallToe"
    RIGHT_SMALL_TOE = "rightSmallToe"

    @property
    def side(self) -> Side | None:
        if self.name.startswith("LEFT_"):
            return Side.LEFT
        if self.name.startswith("RIGHT_"):
            return Side.RIGHT
        return None

    @property
    def mirrored(self) -> Joint:
        """The same landmark on the other body side (itself for central joints)."""
        side = self.side
        if side is None:
            return self
        return Joint[side.opposite.name + self.name.removeprefix(side.name)]

    @staticmethod
    def shoulder(side: Side) -> Joint:
        return _sided(side, "SHOULDER")

    @staticmethod
    def elbow(side: Side) -> Joint:
        return _sided(side, "ELBOW")

    @staticmethod
    def wrist(side: Side) -> Joint:
        return _sided(side, "WRIST")

    @staticmethod
    def hip(side: Side) -> Joint:
        return _sided(side, "HIP")

    @staticmethod
    def knee(side: Side) -> Joint:
        return _sided(side, "KNEE")

    @staticmethod
    def ankle(side: Side) -> Joint:
        return _sided(side, "ANKLE")

    @staticmethod
    def heel(side: Side) -> Joint:
        return _sided(side, "HEEL")

    @staticmethod
    def big_toe(side: Side) -> Joint:
        return _sided(side, "BIG_TOE")

    @staticmethod
    def small_toe(side: Side) -> Joint:
        return _sided(side, "SMALL_TOE")

    @staticmethod
    def leg(side: Side) -> tuple[Joint, ...]:
        """Joints of one leg, proximal to distal."""
        return tuple(_sided(side, part) for part in ("HIP", "KNEE", "ANKLE", "HEEL", "BIG_TOE", "SMALL_TOE"))

    @staticmethod
    def arm(side: Side) -> tuple[Joint, ...]:
        """Joints of one arm, proximal to distal."""
        return tuple(_sided(side, part) for part in ("SHOULDER", "ELBOW", "WRIST"))


def _sided(side: Side, part: str) -> Joint:
    return Joint[f"{side.name}_{part}"]


@dataclass(frozen=True, slots=True)
class Bone:
    """A line of the stick figure."""

    start: Joint
    end: Joint
    side: Side | None
    """Side the bone belongs to; `None` for central bones (trunk, head)."""


def _skeleton_bones() -> tuple[Bone, ...]:
    bones = [
        Bone(Joint.NECK, Joint.ROOT, None),
        Bone(Joint.NECK, Joint.NOSE, None),
        Bone(Joint.LEFT_SHOULDER, Joint.RIGHT_SHOULDER, None),
        Bone(Joint.LEFT_HIP, Joint.RIGHT_HIP, None),
    ]
    for s in Side:
        bones += [
            Bone(Joint.NECK, Joint.shoulder(s), s),
            Bone(Joint.shoulder(s), Joint.elbow(s), s),
            Bone(Joint.elbow(s), Joint.wrist(s), s),
            Bone(Joint.ROOT, Joint.hip(s), s),
            Bone(Joint.hip(s), Joint.knee(s), s),
            Bone(Joint.knee(s), Joint.ankle(s), s),
            Bone(Joint.ankle(s), Joint.heel(s), s),
            Bone(Joint.ankle(s), Joint.big_toe(s), s),
            Bone(Joint.heel(s), Joint.big_toe(s), s),
            Bone(Joint.big_toe(s), Joint.small_toe(s), s),
        ]
    return tuple(bones)


SKELETON: tuple[Bone, ...] = _skeleton_bones()
"""Stick-figure topology used for rendering (overlay and video export)."""


@dataclass(frozen=True, slots=True)
class Keypoint:
    """A single detected landmark."""

    position: Vector2
    confidence: float = 1.0
    """Detector confidence in 0..1."""
    is_interpolated: bool = False
    """`True` if the point was filled in by gap interpolation instead of detected."""

    def to_dict(self) -> JSONObject:
        return {
            "position": self.position.to_dict(),
            "confidence": self.confidence,
            "isInterpolated": self.is_interpolated,
        }

    @staticmethod
    def from_dict(data: object) -> Keypoint:
        # Tens of thousands per clip: one just as it is written is taken at once, any other is checked.
        if type(data) is dict and type(position := data.get("position")) is dict:
            x, y = position.get("x"), position.get("y")
            confidence, interpolated = data.get("confidence"), data.get("isInterpolated")
            if type(x) is type(y) is type(confidence) is float and type(interpolated) is bool:
                return Keypoint(Vector2(x, y), confidence, interpolated)
        obj = read_object(data, "Keypoint")
        return Keypoint(
            Vector2.from_dict(read_field(obj, "position")),
            read_float(obj, "confidence"),
            read_bool(obj, "isInterpolated"),
        )


@dataclass(frozen=True, slots=True)
class PoseCandidate:
    """All landmarks of one person in one image (no time information).

    `joints` is stored as a read-only mapping; use `replacing` to derive a changed pose. Not hashable.
    """

    joints: Mapping[Joint, Keypoint] = field(default_factory=dict)
    _box: Rect2 | Literal[False] | None = field(default=False, init=False, repr=False, compare=False)
    """`bounding_box` once asked for (`False` before): following the athlete asks for it a hundred times."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "joints", MappingProxyType(dict(self.joints)))

    def __getitem__(self, joint: Joint) -> Keypoint | None:
        return self.joints.get(joint)

    def position(self, joint: Joint) -> Vector2 | None:
        keypoint = self.joints.get(joint)
        return keypoint.position if keypoint is not None else None

    def replacing(self, joint: Joint, keypoint: Keypoint | None) -> PoseCandidate:
        """A copy with `joint` set to `keypoint`, or removed if `keypoint` is `None`."""
        joints = dict(self.joints)
        if keypoint is None:
            joints.pop(joint, None)
        else:
            joints[joint] = keypoint
        return PoseCandidate(joints)

    @property
    def bounding_box(self) -> Rect2 | None:
        box = self._box
        if box is False:
            box = Rect2.bounding(k.position for k in self.joints.values())
            object.__setattr__(self, "_box", box)
        return box

    @property
    def mean_confidence(self) -> float:
        if not self.joints:
            return 0.0
        return sum(k.confidence for k in self.joints.values()) / len(self.joints)

    @property
    def hip_center(self) -> Vector2 | None:
        """`ROOT` if detected, otherwise the mean of both hips, otherwise the one visible hip."""
        root = self.position(Joint.ROOT)
        if root is not None:
            return root
        left, right = self.position(Joint.LEFT_HIP), self.position(Joint.RIGHT_HIP)
        if left is not None and right is not None:
            return (left + right) / 2
        return left if left is not None else right

    def foot(self, side: Side) -> Vector2 | None:
        """Where the foot is: the big toe, else the ankle."""
        toe = self.position(Joint.big_toe(side))
        return toe if toe is not None else self.position(Joint.ankle(side))

    def leg_length(self, side: Side) -> float | None:
        """Thigh plus shank."""
        hip, knee, ankle = (self.position(j) for j in (Joint.hip(side), Joint.knee(side), Joint.ankle(side)))
        if hip is None or knee is None or ankle is None:
            return None
        return hip.distance_to(knee) + knee.distance_to(ankle)

    def to_dict(self) -> JSONObject:
        return {"joints": {joint.value: k.to_dict() for joint, k in self.joints.items()}}

    @staticmethod
    def from_dict(data: object) -> PoseCandidate:
        obj = read_object(data, "PoseCandidate")
        joints: dict[Joint, Keypoint] = {}
        for name, value in read_object(read_field(obj, "joints"), "joints").items():
            try:
                joint = Joint(name)
            except ValueError:
                raise InvalidDataError(f"unknown joint {name!r}") from None
            joints[joint] = Keypoint.from_dict(value)
        return PoseCandidate(joints)


@dataclass(frozen=True, slots=True)
class PoseFrame:
    """The athlete's pose at one video frame."""

    index: int
    """Index of the source video frame."""
    time: float
    """Presentation time in seconds (real time, slow-motion corrected)."""
    pose: PoseCandidate | None
    """`None` if no pose was found for the athlete in this frame."""

    def position(self, joint: Joint) -> Vector2 | None:
        return self.pose.position(joint) if self.pose is not None else None

    def to_dict(self) -> JSONObject:
        result: JSONObject = {"index": self.index, "time": self.time}
        if self.pose is not None:  # omitted for frames without a pose
            result["pose"] = self.pose.to_dict()
        return result

    @staticmethod
    def from_dict(data: object) -> PoseFrame:
        obj = read_object(data, "PoseFrame")
        pose = obj.get("pose")
        return PoseFrame(
            read_int(obj, "index"),
            read_float(obj, "time"),
            PoseCandidate.from_dict(pose) if pose is not None else None,
        )


@dataclass(frozen=True, slots=True)
class PoseSequence:
    """The athlete's poses over the whole clip."""

    frames: tuple[PoseFrame, ...]
    """Frames ordered by time. Frames without detection are kept (`pose is None`) so that indices stay
    aligned with the video."""
    frame_rate: float
    """Nominal frame rate of the analysed footage (frames per real second)."""
    image_width: float
    """Width of the upright (orientation-corrected) image in pixels."""
    image_height: float
    """Height of the upright (orientation-corrected) image in pixels."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "frames", tuple(self.frames))

    def __len__(self) -> int:
        return len(self.frames)

    def __iter__(self) -> Iterator[PoseFrame]:
        return iter(self.frames)

    @property
    def times(self) -> NDArray[np.float64]:
        return np.array([f.time for f in self.frames], dtype=np.float64)

    def track(self, joint: Joint) -> list[Vector2 | None]:
        """Positions of one joint over all frames (`None` where missing)."""
        return [f.position(joint) for f in self.frames]

    def track_array(self, joint: Joint) -> NDArray[np.float64]:
        """Positions of one joint as an array of shape `(len(self), 2)`; NaN where missing."""
        result = np.full((len(self.frames), 2), np.nan, dtype=np.float64)
        for i, p in enumerate(self.track(joint)):
            if p is not None:
                result[i] = (p.x, p.y)
        return result

    def editable(self) -> list[dict[Joint, Keypoint] | None]:
        """The joints of each frame to change; `with_joints` makes a sequence of them again."""
        return [dict(f.pose.joints) if f.pose is not None else None for f in self.frames]

    def with_joints(self, poses: Sequence[dict[Joint, Keypoint] | None]) -> PoseSequence:
        """The same frames with these joints; without any, a frame has no pose."""
        frames = tuple(
            dataclasses.replace(f, pose=PoseCandidate(p) if p else None)
            for f, p in zip(self.frames, poses, strict=True)
        )
        return dataclasses.replace(self, frames=frames)

    def frame_index_nearest(self, time: float) -> int | None:
        """Index of the frame whose time is closest to `time`; the earlier one on a tie."""
        if not self.frames:
            return None
        times = [f.time for f in self.frames]
        i = bisect.bisect_left(times, time)
        if i == len(times):
            return i - 1
        if i > 0 and abs(times[i - 1] - time) <= abs(times[i] - time):
            return i - 1
        return i

    def to_dict(self) -> JSONObject:
        return {
            "frames": [f.to_dict() for f in self.frames],
            "frameRate": self.frame_rate,
            "imageWidth": self.image_width,
            "imageHeight": self.image_height,
        }

    @staticmethod
    def from_dict(data: object) -> PoseSequence:
        obj = read_object(data, "PoseSequence")
        return PoseSequence(
            tuple(PoseFrame.from_dict(f) for f in read_list(read_field(obj, "frames"), "frames")),
            read_float(obj, "frameRate"),
            read_float(obj, "imageWidth"),
            read_float(obj, "imageHeight"),
        )
