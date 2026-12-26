"""What a clip shows: block start or flying run, and the event detection that fits."""

from __future__ import annotations

import dataclasses
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from sprintsplit.core.blockstart import block_start_events, find_set_position, movement_onset
from sprintsplit.core.camera import CameraSample
from sprintsplit.core.configuration import AnalysisConfiguration
from sprintsplit.core.contacts import detect_contacts
from sprintsplit.core.events import EventKind, EventSet
from sprintsplit.core.kinematics import JointAngles, RunningDirection
from sprintsplit.core.language import Text
from sprintsplit.core.model import PoseSequence
from sprintsplit.core.topspeed import top_speed_keyframes


class RunMode(StrEnum):
    """The values are the names used in stored files and metric ids."""

    BLOCK_START = "blockStart"
    TOP_SPEED = "topSpeed"


RUN_NAMES = {RunMode.BLOCK_START: Text("Blockstart", "Block start"), RunMode.TOP_SPEED: Text("VMax", "VMax")}

_OTHER_MODE_ONLY = {
    RunMode.BLOCK_START: {EventKind.MID_STANCE, EventKind.MAX_KNEE_LIFT, EventKind.MAX_HIP_EXTENSION},
    RunMode.TOP_SPEED: {
        EventKind.SET_POSITION,
        EventKind.MOVEMENT_ONSET,
        EventKind.REAR_BLOCK_EXIT,
        EventKind.FRONT_BLOCK_EXIT,
    },
}


def event_kinds(mode: RunMode) -> list[EventKind]:
    """The kinds of events that exist in a mode."""
    return [kind for kind in EventKind if kind not in _OTHER_MODE_ONLY[mode]]


@dataclass(frozen=True, slots=True)
class ModeEstimate:
    mode: RunMode
    confidence: float


def classify(
    sequence: PoseSequence,
    direction: RunningDirection | None,
    configuration: AnalysisConfiguration | None = None,
) -> ModeEstimate:
    """Rule based: a set position followed by movement is a block start. Without one, a deep forward lean at
    the start of the clip hints at a start that was cut off; otherwise an athlete crossing the image is a
    flying run."""
    c = configuration or AnalysisConfiguration()
    rest = find_set_position(sequence, c.block_start)
    if rest is not None:
        started = movement_onset(sequence, rest, c.block_start) is not None
        return ModeEstimate(RunMode.BLOCK_START, 0.9 if started else 0.5)
    # From the athlete's first appearance: a trimmed analysis has empty frames before it.
    first = next((f.time for f in sequence.frames if f.pose is not None), 0.0)
    leans = [
        lean
        for f in sequence.frames
        if f.pose is not None
        and f.time <= first + c.modes.starting_window
        and (lean := JointAngles(f.pose, direction or RunningDirection.RIGHTWARD).trunk_lean()) is not None
    ]
    if leans and statistics.median(leans) >= c.modes.minimum_starting_trunk_lean:
        return ModeEstimate(RunMode.BLOCK_START, 0.4)
    return ModeEstimate(RunMode.TOP_SPEED, 0.9 if direction is not None else 0.3)


def detect_events(
    sequence: PoseSequence,
    direction: RunningDirection | None,
    mode: RunMode,
    configuration: AnalysisConfiguration | None = None,
    camera: Sequence[CameraSample] = (),
) -> EventSet:
    """Stage `detect_events`: the events of the given mode from the processed poses. `camera` is the
    background's movement. Empty without a running direction."""
    c = configuration or AnalysisConfiguration()
    if direction is None:
        return EventSet()
    if mode is RunMode.BLOCK_START:
        return block_start_events(sequence, direction, c.block_start, c.contacts, camera)
    at_speed = dataclasses.replace(
        c.contacts, touchdown_tolerance_share=c.keyframes.touchdown_tolerance_share
    )
    contacts = detect_contacts(sequence, direction, at_speed, camera)
    return top_speed_keyframes(sequence, direction, contacts, c.keyframes)
