"""The metric engine: angles at the keyframes, durations of steps and starts and, with a calibration,
distances, as listed in `metrics.METRICS`.

Pure: the same poses, events and settings give the same values, so they can be recomputed live after a
correction. Angles are read from the frame the event points to. With a calibration that tells the camera,
everything is measured on the athlete's plane, free of perspective (`measured_view`).
"""

from __future__ import annotations

import itertools
import math
import statistics
from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

from sprintsplit.core.calibration import Calibration
from sprintsplit.core.camera import CameraSample
from sprintsplit.core.configuration import MetricSettings
from sprintsplit.core.distances import compute_distances, top_speed
from sprintsplit.core.edges import body_at_edge
from sprintsplit.core.events import Contact, EventKind, EventSet, KeyframeEvent
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.kinematics import JointAngles, RunningDirection, body_centre, segment_angle
from sprintsplit.core.metrics import METRICS, MetricValue
from sprintsplit.core.model import Joint, PoseCandidate, PoseSequence, Side
from sprintsplit.core.modes import RunMode
from sprintsplit.core.perspective import ground_points
from sprintsplit.core.placement import calibrated_view

type _Angle = Callable[[JointAngles, Side], float | None]


def _takeoff_points(pose: PoseCandidate, side: Side) -> tuple[Vector2 | None, Vector2 | None]:
    return pose.foot(side), body_centre(pose)


def _takeoff(angles: JointAngles, side: Side) -> float | None:
    """Line from the big toe (else the ankle) to the centre of mass against the ground."""
    toe, centre = _takeoff_points(angles.pose, side)
    return None if toe is None or centre is None else segment_angle(toe, centre, angles.direction)


_ANGLES: dict[str, tuple[_Angle, tuple[str, ...]]] = {
    # name in the metric id: how to measure it and the joints (without side) it depends on
    "knee": (JointAngles.knee, ("hip", "knee", "ankle")),
    "swingKnee": (lambda a, s: a.knee(s.opposite), ("hip", "knee", "ankle")),
    "hip": (JointAngles.hip, ("shoulder", "hip", "knee")),
    "ankle": (JointAngles.ankle, ("knee", "ankle", "big_toe")),
    "trunkLean": (lambda a, s: a.trunk_lean(), ("neck", "hip")),
    "shankAngle": (JointAngles.shank, ("knee", "ankle")),
    "thighAngle": (JointAngles.thigh, ("hip", "knee")),
    "thighSeparation": (lambda a, s: a.thigh_separation(), ("hip", "knee")),
    "takeoffAngle": (_takeoff, ("big_toe", "ankle", "hip")),
}


@dataclass(frozen=True, slots=True)
class AngleGeometry:
    """Where an angle is, in image pixels: between the rays from `vertex` to `first` and to `second`."""

    vertex: Vector2
    first: Vector2
    second: Vector2
    reference: bool = False
    """`True` if the ray to `first` is not a body segment but the horizontal or vertical measured against."""

    def mapped(self, to: Callable[[Vector2], Vector2 | None]) -> AngleGeometry | None:
        vertex, first, second = to(self.vertex), to(self.first), to(self.second)
        if vertex is None or first is None or second is None:
            return None
        return AngleGeometry(vertex, first, second, self.reference)


@dataclass(frozen=True, slots=True)
class MeasuredView:
    """The poses the metrics are measured on."""

    sequence: PoseSequence
    direction: RunningDirection
    metric: bool
    """Positions in metres on the athlete's plane (x along the lane, y up), else image pixels."""
    to_image: Callable[[Vector2, int], Vector2 | None]
    """Where a position shows in the picture of a frame (by its index)."""
    mirrored: bool = False
    """Whether x runs leftward in the picture."""
    to_lane: Callable[[Vector2, Side], Vector2] = lambda point, side: point
    """A point of a leg on the plane of the lane (`SideView.on_lane`)."""
    cut: frozenset[int] = frozenset()
    """Video frames in which the body is at the picture's edge (`edges.body_at_edge`)."""
    camera_distance: float | None = None
    """Metres from the camera to the athlete's plane, straight across."""
    focal: float = 1.0
    """The camera's focal length in pixels."""

    def resolution(self, settings: MetricSettings) -> tuple[float, float]:
        """For `distances.Plane`: metres per pixel on the athlete's plane, and the share by which a length may
        be off with the plane's place in the lane."""
        if self.camera_distance is None:
            return 1.0, 0.0
        return self.camera_distance / self.focal, settings.lane_position_uncertainty / self.camera_distance


def measured_view(
    sequence: PoseSequence,
    direction: RunningDirection,
    calibration: Calibration | None,
    camera: Sequence[CameraSample] = (),
    mode: RunMode | None = None,
    contacts: Sequence[Contact] = (),
) -> MeasuredView:
    """The athlete's plane if the calibration tells the camera, else the picture as it is. `camera` is the
    background's movement, to take panning out; `mode` tells how far apart the feet are, the athlete's
    ground `contacts` where in their lane they run (`placement`)."""
    cut = frozenset(
        f.index for f in sequence.frames if body_at_edge(f.pose, sequence.image_width, sequence.image_height)
    )
    view = calibrated_view(sequence, calibration, camera, mode, contacts)
    if view is None:
        return MeasuredView(sequence, direction, False, lambda point, index: point, cut=cut)
    return MeasuredView(
        view.poses,
        view.facing(direction),
        True,
        view.image_point,
        view.mirrored,
        view.on_lane,
        cut,
        abs(view.camera.position[1] - view.lane),
        view.camera.focal,
    )


def angle_geometry(
    pose: PoseCandidate, direction: RunningDirection, name: str, side: Side
) -> AngleGeometry | None:
    """The points of the angle `name` (as in the metric id), chosen like `_ANGLES` measures it."""
    angles = JointAngles(pose, direction)
    p = pose.position
    if name == "swingKnee":
        side, name = side.opposite, "knee"
    hip, knee, ankle = angles.hip_of(side), p(Joint.knee(side)), p(Joint.ankle(side))

    def make(
        vertex: Vector2 | None, first: Vector2 | None, second: Vector2 | None, reference: bool = False
    ) -> AngleGeometry | None:
        if vertex is None or first is None or second is None:
            return None
        return AngleGeometry(vertex, first, second, reference)

    def level(vertex: Vector2 | None, length_to: Vector2 | None) -> AngleGeometry | None:
        """Against the forward horizontal."""
        if vertex is None or length_to is None:
            return None
        ahead = Vector2(direction.sign * (length_to - vertex).length, 0)
        return AngleGeometry(vertex, vertex + ahead, length_to, True)

    if name == "knee":
        return make(knee, hip, ankle)
    if name == "hip":
        return make(hip, angles.shoulder_of(side), knee)
    if name == "ankle":
        return make(ankle, knee, p(Joint.big_toe(side)))
    if name == "shankAngle":
        return level(ankle, knee)
    if name == "thighAngle":
        return level(hip, knee)
    if name == "trunkLean":
        root, neck = pose.hip_center, angles.trunk_top()
        if root is None or neck is None:
            return None
        return AngleGeometry(root, root + Vector2(0, (neck - root).length), neck, True)
    if name == "thighSeparation":
        centre = pose.hip_center
        ends = [(angles.hip_of(s), p(Joint.knee(s))) for s in Side]
        if centre is None or any(a is None or b is None for a, b in ends):
            return None
        first, second = (centre + (b - a) for a, b in ends if a is not None and b is not None)
        return AngleGeometry(centre, first, second)
    if name == "takeoffAngle":
        toe, centre = _takeoff_points(pose, side)
        return level(toe, centre)
    return None


def _confidence(pose: PoseCandidate, side: Side, parts: tuple[str, ...]) -> float:
    """Mean confidence of the involved keypoints; interpolated ones count half."""
    joints = [Joint.NECK if p == "neck" else getattr(Joint, p)(side) for p in parts]
    found = [k.confidence * (0.5 if k.is_interpolated else 1.0) for j in joints if (k := pose[j]) is not None]
    return statistics.fmean(found) if found else 0.0


def _angle_values(
    sequence: PoseSequence,
    direction: RunningDirection,
    metric: str,
    side: Side,
    position: int,
    settings: MetricSettings,
) -> tuple[float, float] | None:
    """The angle at the event and its uncertainty: how much it changes within one frame either way, plus a
    share for uncertain keypoints."""
    measure, parts = _ANGLES[metric]
    rated = {"swingKnee": [side.opposite], "thighSeparation": list(Side)}.get(metric, [side])

    def at(i: int) -> float | None:
        pose = sequence.frames[i].pose
        return None if pose is None else measure(JointAngles(pose, direction), side)

    value, pose = at(position), sequence.frames[position].pose
    if value is None or pose is None:
        return None
    neighbours = [
        v for i in (position - 1, position + 1) if 0 <= i < len(sequence) and (v := at(i)) is not None
    ]
    change = max((abs(v - value) for v in neighbours), default=0.0)
    confidence = statistics.fmean(_confidence(pose, s, parts) for s in rated)
    doubt = settings.keypoint_uncertainty_degrees * (1 - confidence)
    return value, change + doubt


def _frame_interval(sequence: PoseSequence) -> float:
    times = [f.time for f in sequence.frames]
    return statistics.median(b - a for a, b in itertools.pairwise(times)) if len(times) > 1 else 0.0


def _step_of(events: EventSet, event: KeyframeEvent) -> int | None:
    """Number of the latest contact of the event's foot at or before it, counted like the time metrics. A
    touchdown or toe-off without its partner belongs to none."""
    if event.side is None:
        return None
    if event.kind in (EventKind.TOUCHDOWN, EventKind.TOE_OFF):
        return next((i for i, c in enumerate(events.contacts()) if event in (c.touchdown, c.toe_off)), None)
    numbers = [
        i
        for i, c in enumerate(events.contacts())
        if c.side is event.side and c.touchdown.time <= event.time + 1e-9
    ]
    return numbers[-1] if numbers else None


def compute_metrics(
    sequence: PoseSequence,
    direction: RunningDirection | None,
    events: EventSet,
    mode: RunMode,
    settings: MetricSettings | None = None,
    calibration: Calibration | None = None,
    body_height: float | None = None,
    camera: Sequence[CameraSample] = (),
) -> tuple[MetricValue, ...]:
    """Stage `compute_metrics`. Values that cannot be measured are left out; distances and speeds need
    `calibration`. `camera` is the background's movement."""
    if direction is None or not sequence.frames:
        return ()
    settings = settings or MetricSettings()
    view = measured_view(sequence, direction, calibration, camera, mode, events.contacts())
    seen = sequence
    sequence, direction = view.sequence, view.direction
    interval = _frame_interval(sequence)
    values = _keyframe_angles(sequence, direction, events, mode, settings, view.cut) + _durations(
        events, mode, interval
    )
    if mode is RunMode.BLOCK_START:
        values += _takeoff_changes(values, events.start_contacts())
    if calibration is not None and not calibration.fails_panning(camera):
        # On the athlete's plane the panning is out already.
        back: Callable[[Vector2, int], Vector2] = lambda point, index: point  # noqa: E731
        if not view.metric:
            back = ground_points(camera, calibration.frame_index, sequence.image_width)
        values += compute_distances(
            sequence,
            direction,
            events,
            mode,
            calibration,
            interval,
            settings,
            body_height,
            view.metric,
            view.to_lane,
            back,
            view.resolution(settings),
        )
        if mode is RunMode.TOP_SPEED:
            on_plane = view.sequence if view.metric else None
            highest = top_speed(
                seen, calibration, settings, events, camera, on_plane, view.resolution(settings)
            )
            values += [] if highest is None else [highest]
    return tuple(values)


def event_angles(
    sequence: PoseSequence,
    direction: RunningDirection,
    events: EventSet,
    event: KeyframeEvent,
    mode: RunMode,
    settings: MetricSettings | None = None,
    cut: AbstractSet[int] = frozenset(),
) -> list[MetricValue]:
    """The angles of the catalogue measured at one keyframe. In the frames of `cut` (`MeasuredView.cut`) there
    is no take-off angle: it needs the centre of mass."""
    positions = {frame.index: i for i, frame in enumerate(sequence.frames)}
    position = positions.get(event.frame_index)
    if position is None:
        return []
    step = _step_of(events, event)
    result = []
    for definition in METRICS.values():
        prefix, _, name = definition.id.rpartition(".")
        if prefix != f"{mode.value}.{event.kind.value}":
            continue
        if name == "takeoffAngle" and event.frame_index in cut:
            continue
        # Events of the whole body (set position) are measured on both legs; the trunk only once.
        sides = [event.side] if event.side else [None] if name == "trunkLean" else list(Side)
        for side in sides:
            found = _angle_values(
                sequence, direction, name, side or Side.LEFT, position, settings or MetricSettings()
            )
            if found is not None:
                result.append(MetricValue(definition.id, found[0], side, step, found[1]))
    return result


def _keyframe_angles(
    sequence: PoseSequence,
    direction: RunningDirection,
    events: EventSet,
    mode: RunMode,
    settings: MetricSettings,
    cut: AbstractSet[int],
) -> list[MetricValue]:
    return [
        v for e in events.events for v in event_angles(sequence, direction, events, e, mode, settings, cut)
    ]


def _takeoff_changes(values: list[MetricValue], contacts: int) -> list[MetricValue]:
    """How much the take-off angle rises from one push-off to the next: block, then the first `contacts`
    contacts, which follow each other without a gap."""
    block = [v for v in values if v.metric == "blockStart.frontBlockExit.takeoffAngle"]
    pushes = {v.step_index: v for v in values if v.metric == "blockStart.toeOff.takeoffAngle"}
    if block:
        pushes[-1] = block[0]
    return [
        MetricValue(
            "blockStart.step.takeoffChange",
            push.value - before.value,
            push.side,
            step,
            math.hypot(push.uncertainty, before.uncertainty),
        )
        for step, push in pushes.items()
        if step is not None and 0 <= step < contacts and (before := pushes.get(step - 1)) is not None
    ]


def _durations(events: EventSet, mode: RunMode, frame: float) -> list[MetricValue]:
    """Times between events. Each is uncertain by one frame (±8 ms at 120 fps)."""
    result: list[MetricValue] = []

    def add(name: str, value: float, uncertainty: float, side: Side | None, step: int | None) -> None:
        metric = f"{mode.value}.{name}"
        if metric in METRICS:
            result.append(MetricValue(metric, value, side, step, uncertainty))

    contacts = events.contacts()
    for i, contact in enumerate(contacts):
        add("step.contactTime", contact.duration, frame, contact.side, i)
    for first, second in events.steps():
        i = contacts.index(first)
        flight = second.touchdown.time - first.toe_off.time
        step = second.touchdown.time - first.touchdown.time
        if step <= 0:  # only possible with corrected events
            continue
        add("step.flightTime", flight, frame, first.side, i)
        add("step.stepTime", step, frame, first.side, i)
        add("step.stepFrequency", 1 / step, frame / step**2, first.side, i)
        duty = first.duration / step
        add("step.dutyFactor", duty, frame * (1 + duty) / step, first.side, i)

    return result


@dataclass(frozen=True, slots=True)
class MetricSummary:
    """One metric over all steps."""

    metric: str
    mean: float
    left: float | None
    right: float | None


def summarize(values: tuple[MetricValue, ...]) -> list[MetricSummary]:
    """Mean per metric, separately for the left and the right side, in the order of `values`."""
    grouped: dict[str, list[MetricValue]] = {}
    for value in values:
        grouped.setdefault(value.metric, []).append(value)
    result = []
    for metric, found in grouped.items():
        numbers = [v.value for v in found]
        left, right = (
            statistics.fmean(of) if (of := [v.value for v in found if v.side is side]) else None
            for side in Side
        )
        result.append(MetricSummary(metric, statistics.fmean(numbers), left, right))
    return result
