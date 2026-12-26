"""Block start: set position, movement onset (t = 0 of the start), the feet leaving the blocks and the first
ground contacts."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from sprintsplit.core.camera import CameraSample
from sprintsplit.core.configuration import BlockStartSettings, ContactSettings
from sprintsplit.core.contacts import detect_contacts, event_at, leg_length, support_foot_x
from sprintsplit.core.events import EventKind, EventSet, KeyframeEvent
from sprintsplit.core.kinematics import JointAngles, RunningDirection
from sprintsplit.core.model import Joint, PoseCandidate, PoseSequence, Side
from sprintsplit.core.signals import FloatArray, Signal, onset, rolling_std


@dataclass(frozen=True, slots=True)
class SetPosition:
    """The still phase in the blocks."""

    start: float
    end: float
    confidence: float
    """Mean confidence of the keypoints in it."""


def _hips(sequence: PoseSequence) -> tuple[FloatArray, FloatArray]:
    centres = [None if f.pose is None else f.pose.hip_center for f in sequence.frames]
    return (
        np.array([np.nan if c is None else c.x for c in centres]),
        np.array([np.nan if c is None else c.y for c in centres]),
    )


def _set_posture(pose: PoseCandidate, ground: float, leg: float, s: BlockStartSettings) -> bool:
    """Hips about as high as the shoulders or higher and the hands on the ground; a part that is not seen
    does not speak against it."""
    hips = pose.hip_center
    shoulders = [p.y for p in (pose.position(Joint.NECK), *map(pose.position, _SHOULDERS)) if p is not None]
    if hips is None or not shoulders:
        return False
    if hips.y < max(shoulders) - s.maximum_hip_below_shoulders * leg:
        return False
    hands = [p.y for p in map(pose.position, (Joint.LEFT_WRIST, Joint.RIGHT_WRIST)) if p is not None]
    return not hands or min(hands) - ground <= s.maximum_hand_height * leg


_SHOULDERS = (Joint.LEFT_SHOULDER, Joint.RIGHT_SHOULDER)


def find_set_position(
    sequence: PoseSequence, settings: BlockStartSettings | None = None
) -> SetPosition | None:
    """The last phase of at least `minimum_set_duration` in which the athlete is still in the set posture."""
    s = settings or BlockStartSettings()
    leg = leg_length(sequence) if len(sequence) else float("nan")
    if not leg > 0:
        return None
    feet = np.concatenate(
        [sequence.track_array(j)[:, 1] for side in Side for j in (Joint.ankle(side), Joint.big_toe(side))]
    )
    if not np.isfinite(feet).any():
        return None
    ground = float(np.nanpercentile(feet, 5))
    x, y = _hips(sequence)
    limit = s.maximum_still_deviation * leg
    still = (rolling_std(Signal(sequence.times, x), s.stillness_window).values < limit) & (
        rolling_std(Signal(sequence.times, y), s.stillness_window).values < limit
    )
    in_set = [
        bool(still[i]) and f.pose is not None and _set_posture(f.pose, ground, leg, s)
        for i, f in enumerate(sequence.frames)
    ]
    runs = Signal(sequence.times, np.where(in_set, 1.0, np.nan)).runs()
    long = [r for r in runs if sequence.times[r.stop - 1] - sequence.times[r.start] >= s.minimum_set_duration]
    if not long:
        return None
    last = long[-1]
    poses = [f.pose for f in sequence.frames[last] if f.pose is not None]
    return SetPosition(
        float(sequence.times[last.start]),
        float(sequence.times[last.stop - 1]),
        float(np.mean([p.mean_confidence for p in poses])),
    )


def _departure(signal: Signal, rest: tuple[float, float], factor: float, distance: float) -> float | None:
    """When something at rest starts to move, extrapolated back from where it is `d` and `4 d` away: exact for
    a start with constant acceleration, which a threshold alone would see late. `d` is taken on the last way
    to `4 d`, so that a twitch or a slow settling long before does not count as the start."""
    finite = np.isfinite(signal.values)
    times, values = signal.times[finite], signal.values[finite]
    quiet = values[(times >= rest[0]) & (times <= rest[1])]
    if len(quiet) < 2:
        return None
    d = max(factor * float(np.std(quiet)), distance)
    far = onset(signal, rest, factor=0, minimum_deviation=4 * d)
    if far is None:
        return None
    deviation = np.abs(values - float(np.mean(quiet)))
    before = np.flatnonzero((times < far) & (deviation <= d))
    if len(before) == 0:
        return None
    i = int(before[-1])  # the value after it is farther than `d`, as `far` comes later
    share = (d - deviation[i]) / (deviation[i + 1] - deviation[i])
    near = times[i] + share * (times[i + 1] - times[i])
    return max(rest[0], float(2 * near - far))


def _place(sequence: PoseSequence, joint: Joint | None) -> tuple[FloatArray, FloatArray]:
    """Where `joint` is in each frame, NaN where not seen; the hip centre for `None`."""
    points = [
        None if f.pose is None else (f.pose.hip_center if joint is None else f.pose.position(joint))
        for f in sequence.frames
    ]
    return (
        np.array([np.nan if p is None else p.x for p in points]),
        np.array([np.nan if p is None else p.y for p in points]),
    )


def movement_onset(
    sequence: PoseSequence, rest: SetPosition, settings: BlockStartSettings | None = None
) -> float | None:
    """When the athlete leaves the set position: the upper body starts first (the neck), the hips follow a few
    frames later; where the neck is not seen, the hips tell."""
    s = settings or BlockStartSettings()
    resting = (sequence.times >= rest.start) & (sequence.times <= rest.end)
    # The stillness window looks ahead, so its last part may already move.
    quiet = (rest.start, rest.end - s.stillness_window / 2)
    for joint in (Joint.NECK, None):
        x, y = _place(sequence, joint)
        if not np.isfinite(x[resting]).any():
            continue
        distance = np.hypot(x - np.nanmedian(x[resting]), y - np.nanmedian(y[resting]))
        found = _departure(
            Signal(sequence.times, distance), quiet, s.onset_factor, s.onset_distance * leg_length(sequence)
        )
        if found is not None:
            return found
    return None


def _push_off(
    sequence: PoseSequence, direction: RunningDirection, side: Side, first: float, last: float
) -> float | None:
    """When the leg of `side` is extended most (knee plus hip angle) between `first` and `last`: the triple
    extension at the end of the push. `None` without the angles there."""
    best, when = -1.0, None
    for f in sequence.frames:
        if f.pose is None or not first <= f.time <= last:
            continue
        angles = JointAngles(f.pose, direction)
        knee, hip = angles.knee(side), angles.hip(side)
        if knee is not None and hip is not None and knee + hip > best:
            best, when = knee + hip, f.time
    return when


def block_start_events(
    sequence: PoseSequence,
    direction: RunningDirection | None,
    settings: BlockStartSettings | None = None,
    contacts: ContactSettings | None = None,
    camera: Sequence[CameraSample] = (),
) -> EventSet:
    """Set position (shortly before the movement onset), movement onset, both feet leaving the blocks and
    the contacts after that.
    The side of a block exit is the leg: the one further ahead in the set position is the front one. The front
    foot leaves at the push-off, when the leg is extended most; the heel rising in the block before moves the
    foot a little already. Empty without a set position."""
    s = settings or BlockStartSettings()
    rest = find_set_position(sequence, s)
    if rest is None or direction is None:
        return EventSet()
    start = movement_onset(sequence, rest, s)
    # The set position is held for long: where in it the keyframe lies matters little.
    marked = max(rest.start, (rest.end if start is None else start) - s.set_before_onset)
    events = [event_at(sequence, EventKind.SET_POSITION, None, marked, rest.confidence)]
    if start is None:
        return EventSet(tuple(events))
    events.append(event_at(sequence, EventKind.MOVEMENT_ONSET, None, start, rest.confidence))

    resting = (sequence.times >= rest.start) & (sequence.times <= rest.end)
    feet = {side: support_foot_x(sequence, side) * direction.sign for side in Side}
    places = {
        side: float(np.nanmedian(x[resting])) for side, x in feet.items() if np.isfinite(x[resting]).any()
    }
    if len(places) < 2:
        return EventSet(tuple(events))
    front = max(places, key=lambda side: places[side])
    quiet = (rest.start, rest.end - s.stillness_window / 2)
    exits = {}
    for side, kind in ((front.opposite, EventKind.REAR_BLOCK_EXIT), (front, EventKind.FRONT_BLOCK_EXIT)):
        way = Signal(sequence.times, feet[side] - places[side])
        left = _departure(way, quiet, s.onset_factor, s.exit_distance * leg_length(sequence))
        if left is not None and kind is EventKind.FRONT_BLOCK_EXIT:
            gone = onset(
                way, quiet, factor=0, minimum_deviation=s.block_clear_distance * leg_length(sequence)
            )
            pushed = None if gone is None else _push_off(sequence, direction, side, left, gone)
            left = pushed if pushed is not None else left
        if left is not None and left >= start - s.stillness_window / 2:
            exits[kind] = left
            events.append(event_at(sequence, kind, side, left, rest.confidence))

    if (first := min(exits.values(), default=None)) is not None:  # a foot may be hidden
        after = dataclasses.replace(sequence, frames=tuple(f for f in sequence.frames if f.time >= first))
        running = dataclasses.replace(
            contacts or ContactSettings(), maximum_duration=s.maximum_contact_duration
        )
        found = detect_contacts(after, direction, running, camera)
        events += _off_the_blocks(found, front, exits.get(EventKind.FRONT_BLOCK_EXIT))
    return EventSet(tuple(events))


def _off_the_blocks(found: EventSet, front: Side, left: float | None) -> list[KeyframeEvent]:
    """The contacts of `found`, numbered anew, without those of the front foot before it `left` the block:
    pushing against the block it rests like a foot on the ground. A last touchdown without a toe-off (the
    data ends there) stays."""
    steps = sorted({e.step_index for e in found.events if e.step_index is not None})
    kept = []
    for step in steps:
        events = [e for e in found.events if e.step_index == step]
        down = next(e for e in events if e.kind is EventKind.TOUCHDOWN)
        if left is None or down.side is not front or down.time >= left:
            kept.append(events)
    return [dataclasses.replace(e, step_index=n) for n, events in enumerate(kept) for e in events]
