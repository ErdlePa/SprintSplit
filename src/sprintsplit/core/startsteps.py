"""The block and the first steps of a start side by side, for the report.

A step is the flight into a ground contact and that contact: step 1 runs from the front foot leaving the block
to the toe-off of the first contact. Values that cannot be told are left out.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sprintsplit.core.calibration import Calibration
from sprintsplit.core.camera import CameraSample
from sprintsplit.core.compute import MeasuredView
from sprintsplit.core.configuration import MetricSettings
from sprintsplit.core.distances import Plane
from sprintsplit.core.events import Contact, EventKind, EventSet, KeyframeEvent
from sprintsplit.core.kinematics import CenterOfMassModel, JointAngles
from sprintsplit.core.metrics import MetricValue
from sprintsplit.core.model import Side

STEPS = 3
_EXTENSION_AFTER = 0.05
"""Seconds after a toe-off in which the knee may still reach its largest angle."""
_AT_ONCE = 0.025
"""Seconds a first contact may seem to begin before the front foot has left its block, when both happen at
about the same moment: the events are told to a frame or two."""


@dataclass(frozen=True, slots=True)
class StartColumn:
    """The block or one step."""

    values: dict[str, float]
    """Metric name without mode and keyframe, and the values only this table has; SI units and degrees."""
    touchdown: KeyframeEvent | None = None
    """Of the block: the set position."""
    push_off: KeyframeEvent | None = None
    """The toe-off; of the block: the front block exit."""
    side: Side | None = None


_PAN = 0.01
"""Share of the picture's width the background may shift before the camera counts as moving."""


@dataclass(frozen=True, slots=True)
class StartSteps:
    block: StartColumn
    steps: tuple[StartColumn, ...]
    """Always `STEPS` long; a step that was not found has no values."""
    exit_after_contact: bool = False
    """The front block exit lies after a ground contact: the keyframes of the start do not fit together, so
    neither steps nor values at the exit are given."""


def start_steps(
    view: MeasuredView,
    events: EventSet,
    values: Sequence[MetricValue],
    calibration: Calibration | None,
    settings: MetricSettings | None = None,
    camera: Sequence[CameraSample] = (),
) -> StartSteps | None:
    """`view` and `values` as `compute` gives them. `None` without the front block exit.

    Without a metric view, a moving `camera` leaves out the ways between frames."""
    exits = events.of(EventKind.FRONT_BLOCK_EXIT)
    if not exits:
        return None
    front = exits[0]
    moved = _PAN * view.sequence.image_width
    panned = not view.metric and any(abs(c.x - camera[0].x) > moved for c in camera)
    plane = (
        None
        if calibration is None or panned or calibration.fails_panning(camera)
        else Plane(calibration, settings or MetricSettings(), view.metric)
    )
    near = view.sequence if calibration is None else calibration.in_reach(view.sequence)
    poses = {f.index: f.pose for f in near.frames if f.pose is not None}
    model = CenterOfMassModel()

    def measured(metric: str, step: int | None = None) -> float | None:
        for v in values:
            if v.metric == metric and (step is None or v.step_index == step):
                return v.value
        return None

    def knee(side: Side | None, start: float, end: float) -> float | None:
        """The furthest the leg is stretched while it pushes."""
        if side is None:
            return None
        angles = [
            angle
            for f in view.sequence.frames
            if f.pose is not None and start - 1e-9 <= f.time <= end + _EXTENSION_AFTER
            if (angle := JointAngles(f.pose, view.direction).knee(side)) is not None
        ]
        return max(angles, default=None)

    def way(first: int, last: int, foot_side: Side | None) -> float | None:
        """Metres the centre of mass moves forward between two frames, scaled at a foot of the latter."""
        a, b = poses.get(first), poses.get(last)
        if plane is None or a is None or b is None or foot_side is None:
            return None
        start, end = model.center_of_mass(a), model.center_of_mass(b)
        foot = b.foot(foot_side)
        if start is None or end is None or foot is None or not plane.covers(foot):
            return None
        return (end - start).x * view.direction.sign * plane.scale(foot)

    def known(**found: float | None) -> dict[str, float]:
        return {name: value for name, value in found.items() if value is not None}

    onset = next(iter(events.of(EventKind.MOVEMENT_ONSET)), None)
    rest = next(iter(events.of(EventKind.SET_POSITION)), None)
    contacts = events.contacts()
    wrong = any(c.touchdown.time < front.time - _AT_ONCE for c in contacts)
    block = StartColumn(
        {}
        if wrong
        else known(
            takeoffAngle=measured("blockStart.frontBlockExit.takeoffAngle"),
            maxKnee=None if onset is None else knee(front.side, onset.time, front.time),
        ),
        rest,
        front,
        front.side,
    )

    numbered = [] if wrong else contacts[: min(STEPS, events.start_contacts())]

    def first_length(contact: Contact) -> float | None:
        """From the front foot in the block to the first touchdown."""
        a, b = None if rest is None else poses.get(rest.frame_index), poses.get(contact.touchdown.frame_index)
        if plane is None or a is None or b is None or front.side is None or contact.side is None:
            return None
        start, end = a.foot(front.side), b.foot(contact.side)
        if start is None or end is None or not plane.covers(start) or not plane.covers(end):
            return None
        return plane.along(start, end)

    steps = []
    left = front  # the take-off before the contact
    for i, contact in enumerate(numbered):
        touchdown, toe_off, side = contact.touchdown, contact.toe_off, contact.side
        flight = max(0.0, touchdown.time - left.time)
        ground = contact.duration
        duration = flight + ground  # 0 with corrected events on one frame
        # Without a flight (the foot lands as the other leaves) there is no way through the air either.
        flown = way(left.frame_index, touchdown.frame_index, side) if flight > 0 else 0.0
        stood = way(touchdown.frame_index, toe_off.frame_index, side)
        whole = None if flown is None or stood is None else flown + stood
        found = known(
            flightTime=flight,
            contactTime=ground,
            stepLength=first_length(contact) if i == 0 else measured("blockStart.step.stepLength", i - 1),
            comFlight=flown,
            comContact=stood,
            stepFrequency=1 / duration if duration > 0 else None,
            velocity=whole / duration if whole is not None and duration > 0 else None,
            touchdownDistance=measured("blockStart.step.touchdownDistance", i),
            footSpeed=measured("blockStart.step.footSpeed", i),
            shankAngle=measured("blockStart.touchdown.shankAngle", i),
            trunkLean=measured("blockStart.touchdown.trunkLean", i),
            maxKnee=knee(side, touchdown.time, toe_off.time),
            takeoffAngle=measured("blockStart.toeOff.takeoffAngle", i),
            takeoffChange=measured("blockStart.step.takeoffChange", i),
        )
        steps.append(StartColumn(found, touchdown, toe_off, side))
        left = toe_off
    steps += [StartColumn({})] * (STEPS - len(steps))
    return StartSteps(block, tuple(steps), wrong)
