"""The kinogram of a run at top speed: five pictures per step, after ALTIS, for two steps in a row."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from enum import StrEnum

from sprintsplit.core.events import Contact, EventKind, EventSet
from sprintsplit.core.kinematics import CenterOfMassModel, JointAngles, RunningDirection
from sprintsplit.core.language import Text
from sprintsplit.core.metrics import MetricValue
from sprintsplit.core.model import Joint, PoseSequence, Side


class Phase(StrEnum):
    """In the order of ALTIS, which is the order in time from one push-off to the next support."""

    TOE_OFF = "toeOff"
    MAX_VERTICAL = "maxVertical"
    """MVP: the highest point of the flight."""
    STRIKE = "strike"
    """The rear thigh passes the vertical before the landing."""
    TOUCHDOWN = "touchdown"
    FULL_SUPPORT = "fullSupport"
    """The foot under the pelvis."""


@dataclass(frozen=True, slots=True)
class KinogramStep:
    """From the toe-off of contact `step` to the support on the next one."""

    step: int
    """Index of the first contact, as `MetricValue.step_index` of the step's values."""
    landing: int
    """Index of the contact landed on, as the step index of its contact time and touchdown distance."""
    frames: dict[Phase, int]
    """Video frame index of each phase."""


def kinogram_steps(
    events: EventSet, sequence: PoseSequence, values: Sequence[MetricValue], count: int = 2
) -> list[KinogramStep]:
    """`count` steps in a row, the fastest such (by `values` of the step velocity, else the step frequency);
    fewer if the run has fewer. `sequence` holds the athlete's poses of every frame."""
    contacts = events.contacts()
    steps = [(contacts.index(first), contacts.index(second)) for first, second in events.steps()]
    runs = [
        steps[k : k + count]
        for k in range(len(steps))
        if all(a[1] == b[0] for a, b in zip(steps[k : k + count], steps[k + 1 : k + count], strict=False))
    ]
    if not runs:
        return []
    speed = _speeds(values)
    best = max(
        runs,
        key=lambda run: (len(run), statistics.fmean(speed.get(first, 0.0) for first, _ in run)),
    )
    return [
        KinogramStep(first, second, _phases(contacts[first], contacts[second], events, sequence))
        for first, second in best
    ]


def _speeds(values: Sequence[MetricValue]) -> dict[int, float]:
    found: dict[int, float] = {}
    for metric in ("step.stepFrequency", "step.velocity"):  # the velocity wins where it was measured
        for value in values:
            if value.metric.endswith(metric) and value.step_index is not None:
                found[value.step_index] = value.value
    return found


def _phases(
    before: Contact,
    after: Contact,
    events: EventSet,
    sequence: PoseSequence,
) -> dict[Phase, int]:
    take_off, landing = before.toe_off.frame_index, after.touchdown.frame_index
    flight = [f for f in sequence.frames if take_off < f.index < landing]
    heights = [
        (hip.y, f.index) for f in flight if f.pose is not None and (hip := f.pose.hip_center) is not None
    ]
    top = max(heights)[1] if heights else (take_off + landing) // 2
    strike = _strike(sequence, before.side, top, landing)
    support = next(
        (
            e.frame_index
            for e in events.of(EventKind.MID_STANCE, side=after.side)
            if after.touchdown.time <= e.time <= after.toe_off.time
        ),
        (landing + after.toe_off.frame_index) // 2,
    )
    return {
        Phase.TOE_OFF: take_off,
        Phase.MAX_VERTICAL: top,
        Phase.STRIKE: strike,
        Phase.TOUCHDOWN: landing,
        Phase.FULL_SUPPORT: support,
    }


def _strike(sequence: PoseSequence, rear: Side | None, start: int, landing: int) -> int:
    """The frame between the top and the landing in which the thigh of the leg that pushed off last is
    closest to the vertical; the frame before the landing if that cannot be told."""
    best: tuple[float, int] | None = None
    for frame in sequence.frames:
        if not start <= frame.index < landing or rear is None:
            continue
        hip, knee = frame.position(Joint.hip(rear)), frame.position(Joint.knee(rear))
        if hip is None or knee is None or hip.y <= knee.y:
            continue
        off = abs(math.atan2(knee.x - hip.x, hip.y - knee.y))
        if best is None or off < best[0]:
            best = (off, frame.index)
    return best[1] if best is not None else max(start, landing - 1)


def time_in_front(
    sequence: PoseSequence, direction: RunningDirection, contact: Contact, cut: AbstractSet[int] = frozenset()
) -> float | None:
    """Seconds of a ground contact until the centre of mass is above the foot (its big toe, as for the
    touchdown distance): 0 if it is so from the start, the whole contact if it never gets there. `None` if the
    poses do not show it at the touchdown, or a frame is in `cut` (`MeasuredView.cut`): there the centre of
    mass is a guess."""
    on_ground = range(contact.touchdown.frame_index, contact.toe_off.frame_index + 1)
    if contact.side is None or not cut.isdisjoint(on_ground):
        return None
    model = CenterOfMassModel()
    before: tuple[float, float] | None = None
    for frame in sequence.frames[on_ground.start : on_ground.stop]:
        foot = None if frame.pose is None else frame.pose.foot(contact.side)
        centre = None if frame.pose is None else model.center_of_mass(frame.pose)
        if foot is None or centre is None:
            if before is None:
                return None
            continue
        ahead = (foot - centre).x * direction.sign
        time = frame.time - contact.touchdown.time
        if ahead <= 0:
            if before is None:
                return 0.0
            crossed = before[0] + (time - before[0]) * before[1] / (before[1] - ahead)
            return min(max(crossed, 0.0), contact.duration)
        before = time, ahead
    return None if before is None else contact.duration


_ANGLES: dict[Phase, tuple[tuple[Text, str, bool], ...]] = {
    # label, angle of `JointAngles`, measured on the landing leg (else the leg that pushed off)
    Phase.TOE_OFF: (
        (Text("Knie Druckbein", "Knee of push-off leg"), "knee", False),
        (Text("OS-Abstand", "Thigh gap"), "thigh_separation", False),
    ),
    Phase.MAX_VERTICAL: (
        (Text("OS-Abstand", "Thigh gap"), "thigh_separation", True),
        (Text("Knie vorn", "Front knee"), "knee", True),
    ),
    Phase.STRIKE: (
        (Text("OS-Abstand", "Thigh gap"), "thigh_separation", True),
        (Text("Knie vorn", "Front knee"), "knee", True),
    ),
    Phase.TOUCHDOWN: ((Text("Unterschenkel", "Shin"), "shank", True), (Text("Knie", "Knee"), "knee", True)),
    Phase.FULL_SUPPORT: (
        (Text("Knie Standbein", "Knee of stance leg"), "knee", True),
        (Text("Knie Schwungbein", "Knee of swing leg"), "knee", False),
    ),
}


def phase_angles(
    sequence: PoseSequence, direction: RunningDirection, phase: Phase, frame: int, landing: Side | None
) -> list[tuple[str, float | None]]:
    """The angles (degrees) that tell a phase, measured on the pose of `frame` in `sequence` (as the metrics
    measure them); `landing` is the foot that lands in this step."""
    pose = next((f.pose for f in sequence.frames if f.index == frame), None)
    angles = None if pose is None else JointAngles(pose, direction)
    result: list[tuple[str, float | None]] = []
    for label, name, on_landing in _ANGLES[phase]:
        value = None
        if angles is not None:
            measure = getattr(angles, name)
            if name == "thigh_separation":
                value = measure()
            elif landing is not None:
                value = measure(landing if on_landing else landing.opposite)
        result.append((str(label), value))
    return result
