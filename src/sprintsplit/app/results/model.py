"""What the results show, without widgets: the key figures of a run as a compact table, more of them on
request, and the angles over time. Only numbers: no ratings, no target ranges."""

from __future__ import annotations

import logging
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime

from sprintsplit.app.support.formatting import UNIT_FORMATS, MeasurementFormatting
from sprintsplit.core.calibration import Calibration, CalibrationSource
from sprintsplit.core.events import EventKind, EventSet
from sprintsplit.core.kinematics import JointAngles, RunningDirection
from sprintsplit.core.language import Text, tr
from sprintsplit.core.metrics import EVENT_NAMES, METRICS, SIDE_NAMES, MetricDefinition, MetricValue, Unit
from sprintsplit.core.model import PoseSequence, Side
from sprintsplit.core.modes import RunMode
from sprintsplit.core.quality import RecordingQuality

logger = logging.getLogger("sprintsplit.ui")

_SYMBOLS = {
    Unit.DEGREES: "°",
    Unit.SECONDS: "s",
    Unit.STEPS_PER_SECOND: "Hz",
    Unit.RATIO: "%",
    Unit.METERS: "m",
    Unit.METERS_PER_SECOND: "m/s",
}
CHARTS: tuple[tuple[Text, Callable[[JointAngles, Side], float | None]], ...] = (
    (Text("Kniewinkel", "Knee angle"), JointAngles.knee),
    (Text("Hüftwinkel", "Hip angle"), JointAngles.hip),
    (Text("Unterschenkelwinkel", "Shin angle"), JointAngles.shank),
)
BLOCK_STEPS = 5
"""Steps of a start shown one by one."""


def metric_label(definition: MetricDefinition) -> str:
    """The name, with the keyframe it is measured at."""
    event = definition.event
    return str(definition.name) if event is None else f"{definition.name} ({EVENT_NAMES[event]})"


def plain(unit: Unit, value: float) -> str:
    """The value without its unit, which the row names."""
    return UNIT_FORMATS[unit](value).split("\N{NARROW NO-BREAK SPACE}")[0].removesuffix("°")


@dataclass(frozen=True)
class _Line:
    label: Text
    step: str | None
    """Metric without the mode, measured per step (or averaged over the run)."""
    block: str | None = None
    """Metric without the mode in the block column of a start."""
    leg: str | None = None
    """"front" or "rear": only the block value of that leg."""
    highest: str | None = None
    """Metric without the mode that is the largest value, if not that of the single steps."""


_MAIN = {
    RunMode.TOP_SPEED: (
        # A single step's speed would be another, higher maximum than the top speed.
        _Line(Text("Geschwindigkeit", "Speed"), "step.velocity", highest="run.topSpeed"),
        _Line(Text("Schrittlänge", "Step length"), "step.stepLength"),
        _Line(Text("Schrittfrequenz", "Step frequency"), "step.stepFrequency"),
        _Line(Text("Aufsetzen vor dem KSP", "Touchdown distance"), "step.touchdownDistance"),
        _Line(Text("Kontaktzeit", "Contact time"), "step.contactTime"),
    ),
    RunMode.BLOCK_START: (
        _Line(Text("Geschwindigkeit", "Speed"), "step.velocity"),
        _Line(Text("Schrittlänge", "Step length"), "step.stepLength"),
        _Line(Text("Schrittfrequenz", "Step frequency"), "step.stepFrequency"),
        _Line(Text("Aufsetzen vor dem KSP", "Touchdown distance"), "step.touchdownDistance"),
        _Line(Text("Kontaktzeit", "Contact time"), "step.contactTime"),
        _Line(Text("Abdruckwinkel", "Push-off angle"), "toeOff.takeoffAngle", "frontBlockExit.takeoffAngle"),
        _Line(Text("Fußgeschw. beim Aufsetzen", "Foot speed (TD)"), "step.footSpeed"),
    ),
}
_DETAILS = {
    RunMode.TOP_SPEED: (
        _Line(Text("Flugzeit", "Flight time"), "step.flightTime"),
        _Line(Text("Duty Factor", "Duty factor"), "step.dutyFactor"),
        _Line(Text("Fußgeschw. beim Aufsetzen", "Foot speed (TD)"), "step.footSpeed"),
        _Line(Text("KSP-Geschwindigkeit", "CoM speed"), "step.comVelocity"),
        _Line(Text("Schrittlänge / Körpergröße", "Step length / body height"), "step.stepLengthRelative"),
        _Line(Text("Hüfthöhe", "Hip height"), "step.hipHeight"),
        _Line(Text("Unterschenkel beim Aufsetzen", "Shin at touchdown"), "touchdown.shankAngle"),
        _Line(Text("Rumpfneigung beim Aufsetzen", "Trunk lean at touchdown"), "touchdown.trunkLean"),
        _Line(Text("Oberschenkel-Separation (TD)", "Thigh separation (TD)"), "touchdown.thighSeparation"),
        _Line(Text("Abdruckwinkel", "Push-off angle"), "toeOff.takeoffAngle"),
        _Line(Text("Kniewinkel beim Abdruck", "Knee angle at push-off"), "toeOff.knee"),
        _Line(Text("Oberschenkel max. Kniehub", "Thigh at max. knee lift"), "maxKneeLift.thighAngle"),
    ),
    RunMode.BLOCK_START: (
        _Line(Text("Blockabstand", "Block spacing"), None, "start.blockSpacing"),
        _Line(Text("Kniewinkel Set vorn", "Front knee angle, set"), None, "setPosition.knee", "front"),
        _Line(Text("Kniewinkel Set hinten", "Rear knee angle, set"), None, "setPosition.knee", "rear"),
        _Line(Text("Hüftwinkel Set vorn", "Front hip angle, set"), None, "setPosition.hip", "front"),
        _Line(Text("Flugzeit", "Flight time"), "step.flightTime"),
        _Line(Text("Abdruckwinkel-Zunahme", "Push-off angle increase"), "step.takeoffChange"),
        _Line(Text("KSP-Geschwindigkeit", "CoM speed"), "step.comVelocity"),
        _Line(Text("Unterschenkel beim Aufsetzen", "Shin at touchdown"), "touchdown.shankAngle"),
        _Line(Text("Rumpfneigung", "Trunk lean"), "touchdown.trunkLean", "frontBlockExit.trunkLean"),
        _Line(Text("Kniewinkel Blockaustritt", "Knee angle at block exit"), None, "frontBlockExit.knee"),
    ),
}


@dataclass
class FigureTable:
    header: list[str]
    rows: list[list[str]] = field(default_factory=list)
    """The name with its unit, then the values."""
    frames: list[list[int | None]] = field(default_factory=list)
    """Per cell: the video frame its value was measured at."""
    tips: list[str] = field(default_factory=list)
    """Per row: what the value means."""


_START_KEYFRAMES = {
    "blockStart.start.blockSpacing": EventKind.SET_POSITION,
}


def keyframe(value: MetricValue, events: EventSet) -> int | None:
    """The frame the value was measured at."""
    definition = METRICS[value.metric]
    kind = definition.event or _START_KEYFRAMES.get(definition.id)
    contacts, step = events.contacts(), value.step_index
    # Values number the contacts as they are now; the events keep the numbers of the detection.
    contact = contacts[step] if step is not None and step < len(contacts) else None
    if kind is None:
        if contact is None:
            return None
        pushed = definition.id == "blockStart.step.takeoffChange"
        return (contact.toe_off if pushed else contact.touchdown).frame_index
    found = events.of(kind)
    same = [e for e in found if e.side is value.side]
    if contact is not None:
        same = [e for e in same if e.time >= contact.touchdown.time] or same
    return next((e.frame_index for e in same or found), None)


def block_side(events: EventSet, leg: str) -> Side | None:
    """The body side of the front or rear leg in the blocks, as seen when it left them."""
    kind = EventKind.FRONT_BLOCK_EXIT if leg == "front" else EventKind.REAR_BLOCK_EXIT
    for event in events.of(kind):
        return event.side
    other = EventKind.REAR_BLOCK_EXIT if leg == "front" else EventKind.FRONT_BLOCK_EXIT
    return next((e.side.opposite for e in events.of(other) if e.side is not None), None)


def figure_table(
    values: Sequence[MetricValue], events: EventSet, mode: RunMode, details: bool = False
) -> FigureTable:
    """The main figures of the run, or with `details` the further ones. A start: the block and its first
    steps one by one; top speed: the mean over the steps with the largest value, or left and right."""
    start = mode is RunMode.BLOCK_START
    # Only steps that surely follow on from the blocks, one after the other.
    steps = min(BLOCK_STEPS, events.start_contacts())
    columns: list[str]
    if start:
        columns = ["Block", *(tr(f"Schritt {n + 1}", f"Step {n + 1}") for n in range(steps))]
    else:
        columns = ["⌀", tr("Links", "Left"), tr("Rechts", "Right")] if details else ["⌀", "Max"]
    table = FigureTable([tr("Kennzahl", "Metric"), *columns])

    def of(metric: str | None) -> list[MetricValue]:
        return [] if metric is None else [v for v in values if v.metric == f"{mode.value}.{metric}"]

    for line in (_DETAILS if details else _MAIN)[mode]:
        per_step, in_block = of(line.step), of(line.block)
        if line.leg is not None:
            side = block_side(events, line.leg)
            in_block = [v for v in in_block if v.side is side]
        groups: list[list[MetricValue]]
        if start:
            groups = [in_block, *([v for v in per_step if v.step_index == n] for n in range(steps))]
        elif details:
            groups = [per_step, *([v for v in per_step if v.side is side] for side in Side)]
        else:
            highest = per_step if line.highest is None else of(line.highest)
            groups = [per_step, [max(highest, key=lambda v: v.value)] if highest else []]
        if not any(groups):
            continue
        measured = {v.metric: METRICS[v.metric] for g in groups for v in g}
        unit = next(iter(measured.values())).unit
        table.rows.append(
            [
                f"{line.label} ({_SYMBOLS[unit]})",
                *("" if not g else plain(unit, statistics.fmean(v.value for v in g)) for g in groups),
            ]
        )
        table.frames.append([None, *(keyframe(g[0], events) if g else None for g in groups)])
        meanings = [str(d.description) for d in measured.values()]
        if len(meanings) > 1:
            meanings = [f"{metric_label(d)}: {d.description}" for d in measured.values()]
        table.tips.append("\n".join(meanings))
    return table


_STEP_COLUMNS = (
    ("step.velocity", Text("Tempo", "Speed")),
    ("step.stepLength", Text("Länge", "Length")),
    ("step.stepFrequency", Text("Frequenz", "Frequency")),
    ("step.contactTime", Text("Kontakt", "Contact")),
    ("step.flightTime", Text("Flug", "Flight")),
    ("step.touchdownDistance", Text("Vor KSP", "Ahead of CoM")),
)


def step_table(values: Sequence[MetricValue], events: EventSet, mode: RunMode) -> FigureTable:
    """One row per step with its side and the main values."""
    columns = [(f"{mode.value}.{m}", name) for m, name in _STEP_COLUMNS]
    columns = [(m, name) for m, name in columns if any(v.metric == m for v in values)]
    metrics = [m for m, _ in columns]
    header = [
        tr("Nr.", "No."),
        tr("Seite", "Side"),
        *(f"{name} ({_SYMBOLS[METRICS[m].unit]})" for m, name in columns),
    ]
    table = FigureTable(header)
    for step, contact in enumerate(events.contacts()):
        side = "–" if contact.side is None else str(SIDE_NAMES[contact.side])
        row = [str(step + 1), side]
        for metric in metrics:
            value = next((v.value for v in values if v.metric == metric and v.step_index == step), None)
            row.append("–" if value is None else plain(METRICS[metric].unit, value))
        table.rows.append(row)
        table.frames.append([contact.touchdown.frame_index] * len(row))
    return table


def current_step(values: Sequence[MetricValue], events: EventSet, frame: int) -> str:
    """Length and frequency of the step under way at video frame `frame` (from its touchdown to the next),
    at its toe-off also the contact time."""
    started = [i for i, c in enumerate(events.contacts()) if c.touchdown.frame_index <= frame]
    if not started:
        return ""
    begun = events.contacts()[started[-1]].touchdown
    landed = [e for e in events.of(EventKind.TOUCHDOWN) if begun.frame_index < e.frame_index <= frame]
    if landed:
        return ""  # a later touchdown without toe-off ended the step
    found = {v.metric.rpartition(".")[2]: v.value for v in values if v.step_index == started[-1]}
    parts = []
    if (length := found.get("stepLength")) is not None:
        parts.append(MeasurementFormatting.distance(length))
    if (frequency := found.get("stepFrequency")) is not None:
        parts.append(UNIT_FORMATS[Unit.STEPS_PER_SECOND](frequency))
    contact = events.contacts()[started[-1]]
    if contact.toe_off.frame_index == frame and (time := found.get("contactTime")) is not None:
        parts.append(
            tr(f"Kontakt {MeasurementFormatting.time(time)}", f"Contact {MeasurementFormatting.time(time)}")
        )
    return " · ".join(parts)


def length_doubt(quality: RecordingQuality, calibration: Calibration | None) -> str:
    """Why lengths and speeds cannot be trusted, empty if they can."""
    if quality.camera_lost(calibration):
        return tr("unzuverlässig, die Kamera bewegt sich", "unreliable, the camera moves")
    if calibration is not None and calibration.source is CalibrationSource.BODY_HEIGHT:
        return tr("aus der Körpergröße geschätzt", "estimated from the body height")
    return ""


def length_note(quality: RecordingQuality, calibration: Calibration | None) -> str:
    """One line above the figures if lengths and speeds are missing or doubtful, else empty."""
    if calibration is None:
        return tr(
            "Längen und Geschwindigkeiten erst nach der Kalibrierung.",
            "Lengths and speeds only after calibration.",
        )
    doubt = length_doubt(quality, calibration)
    return tr(f"Längen und Geschwindigkeiten: {doubt}.", f"Lengths and speeds: {doubt}.") if doubt else ""


def angle_series(
    sequence: PoseSequence, direction: RunningDirection, first: int, end: int
) -> list[dict[Side, list[float | None]]]:
    """Per chart of `CHARTS`, per side, one value per frame from `first` to `end`."""
    angles = [None if f.pose is None else JointAngles(f.pose, direction) for f in sequence.frames[first:end]]
    return [
        {side: [None if a is None else measure(a, side) for a in angles] for side in Side}
        for _, measure in CHARTS
    ]


def recording_day(recorded: str | None) -> date | None:
    """In local time: files of one session may state theirs with different offsets."""
    if recorded is None:
        return None
    try:
        return datetime.fromisoformat(recorded).astimezone().date()
    except ValueError:
        logger.warning("Unreadable recording date %r", recorded)
        return None
