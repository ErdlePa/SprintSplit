"""The catalogue of measured values (docs/ANALYSIS.md, stage 6) and one measured value.

Distances and speeds are only measured with a calibration (`distances`). Names and descriptions
are shown and exported in the current language.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from sprintsplit.core.events import EventKind
from sprintsplit.core.language import Text
from sprintsplit.core.model import Side
from sprintsplit.core.serialization import JSONObject


class Unit(StrEnum):
    DEGREES = "degrees"
    SECONDS = "seconds"
    STEPS_PER_SECOND = "stepsPerSecond"
    RATIO = "ratio"
    """Share 0..1."""
    METERS = "meters"
    METERS_PER_SECOND = "metersPerSecond"


EVENT_NAMES = {
    EventKind.SET_POSITION: Text("Set-Position", "Set position"),
    EventKind.MOVEMENT_ONSET: Text("Bewegungsbeginn", "Movement onset"),
    EventKind.REAR_BLOCK_EXIT: Text("Blockaustritt hinten", "Rear block exit"),
    EventKind.FRONT_BLOCK_EXIT: Text(
        "Blockaustritt vorn (Triple-Extension)", "Front block exit (triple extension)"
    ),
    EventKind.TOUCHDOWN: Text("Touchdown", "Touchdown"),
    EventKind.TOE_OFF: Text("Toe-off", "Toe-off"),
    EventKind.MID_STANCE: Text("Mid-Stance", "Mid-stance"),
    EventKind.MAX_KNEE_LIFT: Text("Max. Kniehub", "Max. knee lift"),
    EventKind.MAX_HIP_EXTENSION: Text("Max. Hüftstreckung", "Max. hip extension"),
}


SIDE_NAMES = {Side.LEFT: Text("links", "left"), Side.RIGHT: Text("rechts", "right")}


@dataclass(frozen=True, slots=True)
class MetricDefinition:
    id: str
    """Stable name used in files and exports: `<mode>.<keyframe or "step">.<value>`."""
    name: Text
    unit: Unit
    description: Text
    event: EventKind | None
    """Keyframe the value is measured at; `None` for values of a step or the whole start."""

    @property
    def needs_calibration(self) -> bool:
        return self.unit in (Unit.METERS, Unit.METERS_PER_SECOND) or self.id.endswith("stepLengthRelative")


@dataclass(frozen=True, slots=True)
class MetricValue:
    metric: str
    """`MetricDefinition.id`."""
    value: float
    side: Side | None = None
    step_index: int | None = None
    uncertainty: float = 0.0
    """Plus/minus, in the unit of the metric."""

    def to_dict(self) -> JSONObject:
        result: JSONObject = {"metric": self.metric, "value": self.value, "uncertainty": self.uncertainty}
        if self.side is not None:
            result["side"] = self.side.value
        if self.step_index is not None:
            result["stepIndex"] = self.step_index
        return result


_ANGLES = {
    "knee": (
        Text("Kniewinkel", "Knee angle"),
        Text(
            "Innenwinkel Hüfte–Knie–Knöchel; 180° ist gestreckt.",
            "Inner angle hip–knee–ankle; 180° is straight.",
        ),
    ),
    "swingKnee": (
        Text("Kniewinkel Schwungbein", "Knee angle of swing leg"),
        Text(
            "Innenwinkel Hüfte–Knie–Knöchel des anderen Beins.",
            "Inner angle hip–knee–ankle of the other leg.",
        ),
    ),
    "hip": (
        Text("Hüftwinkel", "Hip angle"),
        Text(
            "Innenwinkel Schulter–Hüfte–Knie; 180° ist gestreckt.",
            "Inner angle shoulder–hip–knee; 180° is straight.",
        ),
    ),
    "ankle": (
        Text("Sprunggelenkwinkel", "Ankle angle"),
        Text("Innenwinkel Knie–Knöchel–Großzeh.", "Inner angle knee–ankle–big toe."),
    ),
    "trunkLean": (
        Text("Rumpfneigung", "Trunk lean"),
        Text(
            "Linie Hüfte–Nacken gegen die Senkrechte, nach vorn positiv.",
            "Line hip–neck against the vertical, positive forwards.",
        ),
    ),
    "shankAngle": (
        Text("Unterschenkelwinkel", "Shin angle"),
        Text(
            "Linie Knöchel–Knie gegen die Waagerechte in Laufrichtung.",
            "Line ankle–knee against the horizontal in running direction.",
        ),
    ),
    "thighAngle": (
        Text("Oberschenkelwinkel", "Thigh angle"),
        Text(
            "Linie Hüfte–Knie gegen die Waagerechte in Laufrichtung.",
            "Line hip–knee against the horizontal in running direction.",
        ),
    ),
    "thighSeparation": (
        Text("Oberschenkel-Separation", "Thigh separation"),
        Text("Winkel zwischen beiden Oberschenkeln.", "Angle between the two thighs."),
    ),
    "takeoffAngle": (
        Text("Abdruckwinkel", "Push-off angle"),
        Text(
            "Linie Großzeh–Körperschwerpunkt gegen den Boden.",
            "Line big toe–centre of mass against the ground.",
        ),
    ),
}

_AT_KEYFRAMES: dict[tuple[str, EventKind], tuple[str, ...]] = {
    ("topSpeed", EventKind.TOUCHDOWN): ("shankAngle", "knee", "ankle", "thighSeparation", "trunkLean"),
    ("topSpeed", EventKind.MID_STANCE): ("knee", "swingKnee"),
    ("topSpeed", EventKind.TOE_OFF): ("knee", "hip", "ankle", "thighSeparation", "takeoffAngle"),
    ("topSpeed", EventKind.MAX_KNEE_LIFT): ("thighAngle", "knee"),
    ("topSpeed", EventKind.MAX_HIP_EXTENSION): ("hip", "thighAngle"),
    # Front/rear leg and block legs are told apart by the value's side.
    ("blockStart", EventKind.SET_POSITION): ("knee", "hip", "trunkLean"),
    ("blockStart", EventKind.FRONT_BLOCK_EXIT): (
        "takeoffAngle",
        "knee",
        "hip",
        "ankle",
        "trunkLean",
        "swingKnee",
    ),
    ("blockStart", EventKind.TOUCHDOWN): ("shankAngle", "trunkLean"),
    ("blockStart", EventKind.TOE_OFF): ("takeoffAngle",),
}

_TIMES: tuple[tuple[str, Text, Unit, Text], ...] = (
    (
        "topSpeed.step.contactTime",
        Text("Kontaktzeit", "Contact time"),
        Unit.SECONDS,
        Text("Touchdown bis Toe-off desselben Fußes.", "Touchdown to toe-off of the same foot."),
    ),
    (
        "topSpeed.step.flightTime",
        Text("Flugzeit", "Flight time"),
        Unit.SECONDS,
        Text("Toe-off bis zum nächsten Touchdown.", "Toe-off to the next touchdown."),
    ),
    (
        "topSpeed.step.stepTime",
        Text("Schrittzeit", "Step time"),
        Unit.SECONDS,
        Text("Touchdown bis zum nächsten Touchdown.", "Touchdown to the next touchdown."),
    ),
    (
        "topSpeed.step.stepFrequency",
        Text("Schrittfrequenz", "Step frequency"),
        Unit.STEPS_PER_SECOND,
        Text("Kehrwert der Schrittzeit.", "One divided by the step time."),
    ),
    (
        "topSpeed.step.dutyFactor",
        Text("Duty Factor", "Duty factor"),
        Unit.RATIO,
        Text("Anteil der Kontaktzeit an der Schrittzeit.", "Share of the contact time in the step time."),
    ),
    (
        "blockStart.step.stepFrequency",
        Text("Schrittfrequenz", "Step frequency"),
        Unit.STEPS_PER_SECOND,
        Text("Kehrwert der Schrittzeit.", "One divided by the step time."),
    ),
    (
        "blockStart.step.contactTime",
        Text("Kontaktzeit", "Contact time"),
        Unit.SECONDS,
        Text("Touchdown bis Toe-off desselben Fußes.", "Touchdown to toe-off of the same foot."),
    ),
    (
        "blockStart.step.flightTime",
        Text("Flugzeit", "Flight time"),
        Unit.SECONDS,
        Text("Toe-off bis zum nächsten Touchdown.", "Toe-off to the next touchdown."),
    ),
    (
        "blockStart.step.takeoffChange",
        Text("Abdruckwinkel-Zunahme", "Push-off angle increase"),
        Unit.DEGREES,
        Text(
            "Änderung des Abdruckwinkels zum vorigen Schritt, beim ersten zum Block.",
            "Change of the push-off angle from the previous step, for the first one from the block.",
        ),
    ),
)


_STEP_DISTANCES: tuple[tuple[str, Text, Unit, Text], ...] = (
    (
        "stepLength",
        Text("Schrittlänge", "Step length"),
        Unit.METERS,
        Text("Fußspitze beim Touchdown bis zur nächsten.", "Tip of the foot at touchdown to the next one."),
    ),
    (
        "velocity",
        Text("Geschwindigkeit", "Speed"),
        Unit.METERS_PER_SECOND,
        Text(
            "Weg des Körperschwerpunkts je Schrittzeit.",
            "Distance the centre of mass covers per step time.",
        ),
    ),
    (
        "comTravel",
        Text("KSP-Weg", "CoM distance"),
        Unit.METERS,
        Text(
            "Weg des Körperschwerpunkts von Touchdown zu Touchdown.",
            "Distance of the centre of mass from touchdown to touchdown.",
        ),
    ),
    (
        "comVelocity",
        Text("KSP-Geschwindigkeit", "CoM speed"),
        Unit.METERS_PER_SECOND,
        Text("KSP-Weg je Schrittzeit.", "CoM distance per step time."),
    ),
    (
        "touchdownDistance",
        Text("Aufsetzdistanz", "Touchdown distance"),
        Unit.METERS,
        Text(
            "Fuß beim Touchdown vor (positiv) oder hinter dem Körperschwerpunkt.",
            "Foot at touchdown ahead of (positive) or behind the centre of mass.",
        ),
    ),
    (
        "footSpeed",
        Text("Fußgeschwindigkeit beim Touchdown", "Foot speed at touchdown"),
        Unit.METERS_PER_SECOND,
        Text(
            "Tempo des Fußes gegenüber dem Körperschwerpunkt vor dem Aufsetzen; negativ: er zieht nach "
            "hinten.",
            "Speed of the foot relative to the centre of mass before touchdown; negative: it pulls "
            "backwards.",
        ),
    ),
    (
        "hipHeight",
        Text("Hüfthöhe", "Hip height"),
        Unit.METERS,
        Text(
            "Hüftmitte über dem Standfuß in der Mitte des Bodenkontakts.",
            "Middle of the hips above the stance foot halfway through the ground contact.",
        ),
    ),
    (
        "stepLengthRelative",
        Text("Schrittlänge zur Körpergröße", "Step length to body height"),
        Unit.RATIO,
        Text("Schrittlänge je Körpergröße.", "Step length per body height."),
    ),
)
_DISTANCES: tuple[tuple[str, Text, Unit, Text], ...] = (
    *(
        (f"{mode}.step.{value}", name, unit, text)
        for mode in ("topSpeed", "blockStart")
        for value, name, unit, text in _STEP_DISTANCES
    ),
    (
        "topSpeed.run.topSpeed",
        Text("Top Speed", "Top speed"),
        Unit.METERS_PER_SECOND,
        Text(
            "Höchstes Tempo über zwei Schritte, vergleichbar mit dem 1080 Sprint.",
            "Highest speed over two steps, comparable with the 1080 Sprint.",
        ),
    ),
    (
        "blockStart.start.blockSpacing",
        Text("Blockabstand", "Block spacing"),
        Unit.METERS,
        Text("Fuß zu Fuß in der Set-Position.", "Foot to foot in the set position."),
    ),
)


def _catalogue() -> dict[str, MetricDefinition]:
    definitions = [
        MetricDefinition(f"{mode}.{event.value}.{angle}", name, Unit.DEGREES, description, event)
        for (mode, event), angles in _AT_KEYFRAMES.items()
        for angle in angles
        for name, description in (_ANGLES[angle],)
    ]
    definitions += [
        MetricDefinition(i, name, unit, text, None) for i, name, unit, text in (*_TIMES, *_DISTANCES)
    ]
    return {d.id: d for d in definitions}


METRICS: dict[str, MetricDefinition] = _catalogue()
"""All metrics by id."""
