"""Distances and speeds: the metrics that need a calibration.

With a ground calibration that tells the camera, the poses are already on the athlete's plane in metres
(`compute.measured_view`) and everything is measured there. Otherwise feet on the ground are mapped to the
calibrated plane, and what lies above the ground (hips, centre of mass) is measured in the image and scaled
with the metres per pixel at the stance foot; for a plain scale both are the same.

shortcut: without a camera, zooming is only taken out where the ground was followed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from sprintsplit.core.calibration import Calibration
from sprintsplit.core.camera import CameraSample
from sprintsplit.core.configuration import MetricSettings
from sprintsplit.core.edges import touching_edge
from sprintsplit.core.events import Contact, EventKind, EventSet, measured_stride
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.kinematics import CenterOfMassModel, RunningDirection
from sprintsplit.core.metrics import METRICS, MetricValue
from sprintsplit.core.model import Joint, PoseCandidate, PoseSequence, Side
from sprintsplit.core.modes import RunMode
from sprintsplit.core.perspective import ground_points
from sprintsplit.core.placement import calibrated_view


@dataclass(frozen=True, slots=True)
class _Measured:
    value: float
    uncertainty: float


class Plane:
    """The calibration with its matrix computed once, and how uncertain a length measured with it is."""

    def __init__(
        self,
        calibration: Calibration,
        settings: MetricSettings,
        metric: bool = False,
        resolution: tuple[float, float] = (1.0, 0.0),
    ) -> None:
        """`metric`: the positions are metres on the athlete's plane already; `resolution` then holds the
        metres a pixel is there and the share by which a length may be off with the plane's place."""
        self.metric = metric
        self.world: Callable[[Vector2], Vector2] = (lambda p: p) if metric else calibration.mapper()
        self.covers: Callable[[Vector2], bool] = (lambda p: True) if metric else calibration.coverage()
        # On a plane x is the running direction; a scale only knows the line between its two points.
        self._along = metric or calibration.is_plane
        self._per_unit, place = resolution
        self._share = math.hypot(calibration.relative_uncertainty, place)
        self._pixels = math.sqrt(2) * settings.keypoint_uncertainty_pixels  # a length has two ends

    def scale(self, foot: Vector2) -> float:
        """Metres per image pixel along the ground at `foot`."""
        return self.world(foot).distance_to(self.world(foot + Vector2(1, 0)))

    def along(self, first: Vector2, second: Vector2) -> float:
        """Metres between two points on the ground in the running direction, without the sideways offset of
        the feet."""
        a, b = self.world(first), self.world(second)
        return abs(b.x - a.x) if self._along else a.distance_to(b)

    def length(self, value: float, foot: Vector2) -> _Measured:
        """A length measured in the image and scaled at `foot`."""
        return self._measured(value, self.scale(foot))

    def ground_length(self, value: float, foot: Vector2) -> _Measured:
        """A length on the ground. In a flat view a pixel up or down is much further than one sideways."""
        if not self._along:
            return self.length(value, foot)
        x = self.world(foot).x
        steps = (self.world(foot + step).x - x for step in (Vector2(1, 0), Vector2(0, 1)))
        return self._measured(value, math.hypot(*steps))

    def _measured(self, value: float, per_pixel: float) -> _Measured:
        return _Measured(value, math.hypot(value * self._share, self._pixels * per_pixel * self._per_unit))


@dataclass(frozen=True, slots=True)
class _Stance:
    """Where a foot touched down and how far the centre of mass was ahead of it."""

    foot: Vector2
    ahead: float | None
    """Image pixels in the running direction; `None` without a centre of mass."""
    per_frame: float = 0.0
    """How much that changes at most to the frame before or after."""


def _ahead(pose: PoseCandidate, foot: Vector2, direction: RunningDirection) -> float | None:
    """How far the centre of mass is ahead of `foot`."""
    # shortcut: the male model for everyone, as for the take-off angle.
    centre = CenterOfMassModel().center_of_mass(pose)
    return None if centre is None else (centre - foot).x * direction.sign


def compute_distances(
    sequence: PoseSequence,
    direction: RunningDirection,
    events: EventSet,
    mode: RunMode,
    calibration: Calibration,
    frame_interval: float,
    settings: MetricSettings,
    body_height: float | None = None,
    metric: bool = False,
    to_lane: Callable[[Vector2, Side], Vector2] = lambda point, side: point,
    to_reference: Callable[[Vector2, int], Vector2] = lambda point, index: point,
    resolution: tuple[float, float] = (1.0, 0.0),
) -> list[MetricValue]:
    """The distance metrics of the catalogue. `body_height` in metres gives the relative step length;
    `metric`: `sequence` lies on the athlete's plane in metres, and `to_lane` puts a point of a leg on the
    plane of the lane. `to_reference` puts a foot on the ground into the picture the calibration holds for,
    by the index of its frame."""
    plane = Plane(calibration, settings, metric, resolution)
    sequence = calibration.in_reach(sequence)
    poses = {f.index: f.pose for f in sequence.frames if f.pose is not None}
    result: list[MetricValue] = []

    def add(name: str, found: _Measured, side: Side | None, step: int | None) -> None:
        metric = f"{mode.value}.{name}"
        if metric in METRICS:
            result.append(MetricValue(metric, found.value, side, step, found.uncertainty))

    def stance(contact: Contact, joint: Callable[[Side], Joint]) -> _Stance | None:
        pose = poses.get(contact.touchdown.frame_index)
        if pose is None or contact.side is None:
            return None
        foot = pose.position(joint(contact.side))
        if foot is None:
            return None
        placed = to_reference(foot, contact.touchdown.frame_index)
        if not plane.covers(placed):
            return None
        ahead = _ahead(pose, foot, direction)
        beside = [
            abs(there - ahead)
            for index in (contact.touchdown.frame_index - 1, contact.touchdown.frame_index + 1)
            if ahead is not None
            and (near := poses.get(index)) is not None
            and (there := _ahead(near, foot, direction)) is not None
        ]
        return _Stance(placed, ahead, max(beside, default=0.0))

    contacts = events.contacts()
    for i, contact in enumerate(contacts):
        found = stance(contact, Joint.big_toe) or stance(contact, Joint.ankle)
        if found is not None and found.ahead is not None:
            # Negative: the foot lands behind the centre of mass (seen in the running direction).
            scale = plane.scale(found.foot)
            measured = plane.length(-found.ahead * scale, found.foot)
            # The foot may have landed a frame earlier or later, while the centre of mass moves on over it.
            doubt = math.hypot(measured.uncertainty, found.per_frame * scale)
            add("step.touchdownDistance", _Measured(measured.value, doubt), contact.side, i)
        _hip_height(plane, sequence, contact, i, add)
        _foot_speed(plane, sequence, direction, contact, i, frame_interval, add)

    for first, second in events.steps():
        i = contacts.index(first)
        duration = second.touchdown.time - first.touchdown.time
        # Both contacts with the same landmark, else the step would include the length of the foot.
        for joint in (Joint.big_toe, Joint.ankle):
            a, b = stance(first, joint), stance(second, joint)
            if a is not None and b is not None:
                break
        if a is None or b is None or duration <= 0:
            continue
        step = plane.ground_length(plane.along(a.foot, b.foot), b.foot)
        add("step.stepLength", step, first.side, i)
        ways = [("step.velocity", step)]
        if a.ahead is not None and b.ahead is not None:
            # The way of the centre of mass: the step, plus how it moved relative to the foot.
            moved = b.ahead * plane.scale(b.foot) - a.ahead * plane.scale(a.foot)
            travel = plane.ground_length(step.value + moved, b.foot)
            add("step.comTravel", travel, first.side, i)
            # The speed too: a touchdown found a frame early or late lengthens the step's time but not the
            # way between the feet (some 4 % at 120 fps), whereas the centre of mass moves on with the time.
            ways = [("step.velocity", travel), ("step.comVelocity", travel)]
        for name, way in ways:
            speed = way.value / duration
            # Each time is uncertain by one frame.
            doubt = math.hypot(way.uncertainty / duration, speed * frame_interval / duration)
            add(name, _Measured(speed, doubt), first.side, i)
        if body_height:
            relative = _Measured(step.value / body_height, step.uncertainty / body_height)
            add("step.stepLengthRelative", relative, first.side, i)

    _block_spacing(plane, events, poses, to_lane, add)
    return result


type _Add = Callable[[str, _Measured, Side | None, int | None], None]


def _hip_height(plane: Plane, sequence: PoseSequence, contact: Contact, step: int, add: _Add) -> None:
    """Hip centre above the stance foot in the middle of the contact."""
    middle = (contact.touchdown.time + contact.toe_off.time) / 2
    pose = min(sequence.frames, key=lambda f: abs(f.time - middle)).pose
    if pose is None or contact.side is None:
        return
    foot = pose.foot(contact.side)
    hip = pose.hip_center
    if foot is not None and hip is not None and plane.covers(foot):
        add("step.hipHeight", plane.length((hip - foot).y * plane.scale(foot), foot), contact.side, step)


_FOOT_WINDOW = 0.04
"""Seconds before a touchdown over which the speed of the landing foot is taken."""


def _foot_speed(
    plane: Plane,
    sequence: PoseSequence,
    direction: RunningDirection,
    contact: Contact,
    step: int,
    frame_interval: float,
    add: _Add,
) -> None:
    """How fast the landing foot moves relative to the centre of mass just before the touchdown, positive in
    the running direction: the faster it sweeps back (more negative), the less it brakes. Relative to the
    body, so a panning camera does not matter."""
    touchdown, side = contact.touchdown, contact.side
    at = next((f for f in sequence.frames if f.index == touchdown.frame_index), None)
    before = [
        f
        for f in sequence.frames
        # Before the touchdown's frame, which may lie a little before its time.
        if at is not None and touchdown.time - _FOOT_WINDOW - 1e-9 <= f.time < at.time and f.pose is not None
    ]
    if side is None or at is None or at.pose is None or not before:
        return
    start = before[0]
    assert start.pose is not None
    model = CenterOfMassModel()  # shortcut: the male model for everyone, as for the take-off angle
    centres = model.center_of_mass(start.pose), model.center_of_mass(at.pose)
    for joint in (Joint.big_toe(side), Joint.ankle(side)):
        a, b = start.pose.position(joint), at.pose.position(joint)
        if a is not None and b is not None and plane.covers(a) and plane.covers(b):
            break
    else:
        return
    if centres[0] is None or centres[1] is None:
        return
    moved = ((b - centres[1]) - (a - centres[0])).x * direction.sign * plane.scale(b)
    way = plane.length(moved, b)
    duration = at.time - start.time
    speed = way.value / duration
    # Each time is uncertain by one frame, as for the step speeds.
    doubt = math.hypot(way.uncertainty / duration, speed * frame_interval / duration)
    add("step.footSpeed", _Measured(speed, doubt), side, step)


def _block_spacing(
    plane: Plane,
    events: EventSet,
    poses: dict[int, PoseCandidate],
    to_lane: Callable[[Vector2, Side], Vector2],
    add: _Add,
) -> None:
    """Between the two feet in the set position."""
    # shortcut: the distance from the start line needs the line marked in the calibration.
    for event in events.of(EventKind.SET_POSITION)[:1]:
        pose = poses.get(event.frame_index)
        if pose is None:
            return
        for joint in (Joint.big_toe, Joint.ankle):
            left, right = (pose.position(joint(side)) for side in Side)
            if left is not None and right is not None and plane.covers(left) and plane.covers(right):
                # Both pedals sit on the one block: the same plane for both feet.
                along = plane.along(to_lane(left, Side.LEFT), to_lane(right, Side.RIGHT))
                spacing = plane.ground_length(along, left)
                add("start.blockSpacing", spacing, None, None)
                return


def center_of_mass_speeds(
    sequence: PoseSequence,
    calibration: Calibration,
    settings: MetricSettings,
    camera: Sequence[CameraSample] = (),
    mode: RunMode | None = None,
    contacts: Sequence[Contact] = (),
) -> list[float | None]:
    """The athlete's momentary speed in metres per second at every frame of `sequence`: over
    `settings.speed_window` around it, short enough to show the braking at each landing and the push after it.
    `None` where the athlete is not seen all around the frame or is off the calibrated ground. A measuring
    device's top speed is without that swing: `top_speed`.

    Followed is the point on the ground below the centre of mass (at the height of the lower foot), so that a
    ground calibration applies to it. The camera's movement `camera` is taken out (as the ground was
    followed, else the background's shift): a camera panning along with the athlete does not make them
    slower.

    With a camera behind the calibration the centre of mass is followed on the athlete's plane instead.

    Frames in which the athlete touches the picture's edge give no speed: their pose is squeezed against it
    and the centre of mass falls behind, so that a sprinter seemed to slow down running out of the picture.

    shortcut: zoom is taken out only as the ground was followed; the male centre-of-mass model for everyone,
    as for the take-off angle.
    """
    if calibration.fails_panning(camera):
        return [None] * len(sequence.frames)
    view = calibrated_view(sequence, calibration, camera, mode, contacts)
    ground, plane = _way(sequence, calibration, settings, camera, None if view is None else view.poses)
    return _speeds(sequence, ground, plane, settings)


def _way(
    sequence: PoseSequence,
    calibration: Calibration,
    settings: MetricSettings,
    camera: Sequence[CameraSample],
    on_plane: PoseSequence | None,
) -> tuple[list[Vector2 | None], Plane]:
    """Where the athlete is at every frame, as `center_of_mass_speeds` follows them, and on which plane.
    `on_plane`: `sequence` on the athlete's plane in metres, if the camera is known."""
    model = CenterOfMassModel()
    if on_plane is not None:
        centres = [
            None if f.pose is None else model.center_of_mass(f.pose)
            for f in calibration.in_reach(on_plane).frames
        ]
        clipped = touching_edge(sequence)
        along = [None if c is None or clipped[i] else Vector2(c.x, 0) for i, c in enumerate(centres)]
        return list(along), Plane(calibration, settings, metric=True)
    plane = Plane(calibration, settings)
    # The calibration holds for the picture of its frame.
    back = ground_points(camera, calibration.frame_index, sequence.image_width)
    ground: list[Vector2 | None] = []
    clipped = touching_edge(sequence)
    for frame in sequence.frames:
        pose = frame.pose
        centre = None if pose is None else model.center_of_mass(pose)
        feet = [
            p.y
            for side in Side
            for joint in (Joint.ankle(side), Joint.big_toe(side))
            if pose is not None and (p := pose.position(joint)) is not None
        ]
        point = None if centre is None or not feet else Vector2(centre.x, min(feet))
        if point is not None:
            point = back(point, frame.index)
        ground.append(
            point if point is not None and not clipped[len(ground)] and plane.covers(point) else None
        )
    return ground, plane


def top_speed(
    sequence: PoseSequence,
    calibration: Calibration,
    settings: MetricSettings,
    events: EventSet,
    camera: Sequence[CameraSample] = (),
    on_plane: PoseSequence | None = None,
    resolution: tuple[float, float] = (1.0, 0.0),
) -> MetricValue | None:
    """The athlete's highest speed at top speed without the swing of their steps: the highest mean over a
    stride, in which braking and pushing off, left and right, cancel out. `None` if they are not seen for a
    whole stride. With a panning camera it is looked for between the cones if a stride fits there: beyond them
    the athlete's place drifts, and a maximum picks that up. `on_plane`: `sequence` on the athlete's plane in
    metres, if the camera is known; `resolution`: as for `Plane`.

    This is what compares with the top speed of a 1080 Sprint, defined as "the highest peak of the smooth
    filtered speed curve", "free from line sway and step movements" (docs.1080motion.com, Calculated Values).
    The device sees the whole run, the camera some ten metres: an athlete still getting faster when leaving
    the picture has a higher top speed there.
    """
    stride = measured_stride(events)
    ground, plane = _way(sequence, calibration, settings, camera, on_plane)
    seen = [(time, point) for time, point in zip(sequence.times, ground, strict=True) if point is not None]
    if stride is None or not seen:
        return None
    times = np.array([time for time, _ in seen])
    way = np.array([plane.along(seen[0][1], point) for _, point in seen])
    starts = times[times + stride <= times[-1] + 1e-9]
    if not len(starts):
        return None
    if calibration.between is not None:
        first, last = calibration.between
        exact = [f.time for f in sequence.frames if first <= f.index <= last]
        inside = starts[(starts >= exact[0]) & (starts + stride <= exact[-1] + 1e-9)] if exact else exact
        starts = inside if len(inside) else starts
    travelled = float(np.max(np.interp(starts + stride, times, way) - np.interp(starts, times, way)))
    measured = Plane(calibration, settings, plane.metric, resolution).ground_length(travelled, seen[0][1])
    return MetricValue("topSpeed.run.topSpeed", travelled / stride, uncertainty=measured.uncertainty / stride)


_FEWEST_AROUND = 2.5
"""Frames before and after one that its speed is taken over at least, however few a second there are."""


def _speeds(
    sequence: PoseSequence, ground: list[Vector2 | None], plane: Plane, settings: MetricSettings
) -> list[float | None]:
    """The speed at each frame: the slope there of a parabola fitted to the way along the lane over the
    `settings.speed_window` seconds around it."""
    times = sequence.times
    seen = [i for i, point in enumerate(ground) if point is not None]
    if len(seen) < 3:
        return [None] * len(ground)
    seen_times = times[seen]
    first = ground[seen[0]]
    assert first is not None
    way = np.array([plane.along(first, g) for i in seen if (g := ground[i]) is not None])
    interval = float(np.median(np.diff(times)))
    half = max(settings.speed_window / 2, _FEWEST_AROUND * interval)
    speeds: list[float | None] = []
    for i, point in enumerate(ground):
        x = seen_times - times[i]
        inside = np.abs(x) <= half + 1e-9
        # At the ends of the run a one-sided window would make up speeds the athlete never had.
        beside = [np.sum(inside & (side * x > 1e-9)) for side in (-1, 1)]
        if point is None or min(beside) < 0.8 * math.floor(half / interval + 1e-6):
            speeds.append(None)
            continue
        speeds.append(float(np.polyfit(x[inside], way[inside], 2)[1]))
    return speeds
