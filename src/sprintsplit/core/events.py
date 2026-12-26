"""Keyframe events and the user's corrections to them.

The automatic result and the corrections are kept and stored apart: a new automatic analysis replaces the
former only, and `EventOverrides.apply` merges both into the events that count.
"""

from __future__ import annotations

import dataclasses
import itertools
import statistics
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from sprintsplit.core.configuration import EventSettings
from sprintsplit.core.errors import InvalidDataError
from sprintsplit.core.model import Side
from sprintsplit.core.serialization import (
    JSONObject,
    read_field,
    read_float,
    read_int,
    read_list,
    read_object,
    read_str,
    to_enum,
)


class EventKind(StrEnum):
    """What happens at a keyframe. The values are the names used in stored files."""

    SET_POSITION = "setPosition"
    MOVEMENT_ONSET = "movementOnset"
    REAR_BLOCK_EXIT = "rearBlockExit"
    FRONT_BLOCK_EXIT = "frontBlockExit"
    TOUCHDOWN = "touchdown"
    TOE_OFF = "toeOff"
    MID_STANCE = "midStance"
    MAX_KNEE_LIFT = "maxKneeLift"
    MAX_HIP_EXTENSION = "maxHipExtension"


class EventSource(StrEnum):
    AUTOMATIC = "automatic"
    MANUAL = "manual"


@dataclass(frozen=True, slots=True)
class KeyframeEvent:
    kind: EventKind
    side: Side | None
    """Foot or leg concerned; `None` for events of the whole body."""
    time: float
    """Real time in seconds; may lie between two frames."""
    frame_index: int
    """Video frame that shows the event."""
    confidence: float = 1.0
    source: EventSource = EventSource.AUTOMATIC
    step_index: int | None = None
    """Number of the step (ground contact) the event belongs to, from 0."""

    def to_dict(self) -> JSONObject:
        result: JSONObject = {
            "kind": self.kind.value,
            "time": self.time,
            "frameIndex": self.frame_index,
            "confidence": self.confidence,
            "source": self.source.value,
        }
        if self.side is not None:
            result["side"] = self.side.value
        if self.step_index is not None:
            result["stepIndex"] = self.step_index
        return result

    @staticmethod
    def from_dict(data: object) -> KeyframeEvent:
        obj = read_object(data, "KeyframeEvent")
        side = obj.get("side")
        return KeyframeEvent(
            to_enum(read_field(obj, "kind"), EventKind, "event kind"),
            None if side is None else to_enum(side, Side, "side"),
            read_float(obj, "time"),
            read_int(obj, "frameIndex"),
            read_float(obj, "confidence"),
            to_enum(read_field(obj, "source"), EventSource, "event source"),
            read_int(obj, "stepIndex") if "stepIndex" in obj else None,
        )


# Seconds from a push-off to the next touchdown in a start. Flights there last about 0.05 to 0.1 s; with a
# missed contact the gap holds two of them and that contact.
_MAXIMUM_START_FLIGHT = 0.18


@dataclass(frozen=True, slots=True)
class Contact:
    """One ground contact of one foot."""

    touchdown: KeyframeEvent
    toe_off: KeyframeEvent

    @property
    def side(self) -> Side | None:
        return self.touchdown.side

    @property
    def duration(self) -> float:
        return self.toe_off.time - self.touchdown.time


@dataclass(frozen=True, slots=True)
class EventSet:
    """The events of one analysis, ordered by time."""

    events: tuple[KeyframeEvent, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "events", tuple(sorted(self.events, key=lambda e: e.time)))

    def of(self, kind: EventKind | None = None, side: Side | None = None) -> list[KeyframeEvent]:
        """Events of a kind and/or side; `None` does not filter."""
        return [
            e for e in self.events if (kind is None or e.kind is kind) and (side is None or e.side is side)
        ]

    def contacts(self, side: Side | None = None) -> list[Contact]:
        """Touchdowns paired with the next toe-off of the same foot. A touchdown without one (e.g. at the end
        of the clip) is left out."""
        open_contacts: dict[Side | None, KeyframeEvent] = {}
        result = []
        for event in self.of(side=side):
            if event.kind is EventKind.TOUCHDOWN:
                open_contacts[event.side] = event
            elif event.kind is EventKind.TOE_OFF and (start := open_contacts.pop(event.side, None)):
                result.append(Contact(start, event))
        return sorted(result, key=lambda c: c.touchdown.time)

    def start_contacts(self) -> int:
        """How many contacts can be numbered from the blocks: up to the first one that may not be the next, as
        an event without its partner or too long a time lies before it. 0 without the front block exit."""
        exits = self.of(EventKind.FRONT_BLOCK_EXIT)
        if not exits:
            return 0
        previous, count = exits[0].time, 0
        ground = [e for e in self.events if e.kind in (EventKind.TOUCHDOWN, EventKind.TOE_OFF)]
        for contact in self.contacts():
            start = contact.touchdown.time
            if start - previous > _MAXIMUM_START_FLIGHT or any(previous < e.time < start for e in ground):
                break
            previous, count = contact.toe_off.time, count + 1
        return count

    def steps(self) -> list[tuple[Contact, Contact]]:
        """Consecutive contacts of alternating feet: each step runs from one touchdown to the next. No step
        spans a contact that is incomplete (e.g. its toe-off is missing)."""
        touchdowns = [e.time for e in self.of(EventKind.TOUCHDOWN)]
        return [
            (first, second)
            for first, second in itertools.pairwise(self.contacts())
            if first.side is not second.side
            and not any(first.touchdown.time < t < second.touchdown.time for t in touchdowns)
        ]

    def sped_up(self, factor: float) -> EventSet:
        """The same in a video found to run `factor` times slower than its times said."""
        return EventSet(tuple(_sped_up(e, factor) for e in self.events))

    def to_dict(self) -> JSONObject:
        return {"events": [e.to_dict() for e in self.events]}

    @staticmethod
    def from_dict(data: object) -> EventSet:
        obj = read_object(data, "EventSet")
        events = read_list(read_field(obj, "events"), "events")
        return EventSet(tuple(KeyframeEvent.from_dict(e) for e in events))


def _sped_up(event: KeyframeEvent, factor: float) -> KeyframeEvent:
    return dataclasses.replace(event, time=event.time / factor)


@dataclass(frozen=True, slots=True)
class EventCorrection:
    """One change by the user: moved (`anchor` and `event`), added (`event` only) or deleted (`anchor`
    only). `anchor` is the automatic event as it was when it was corrected."""

    anchor: KeyframeEvent | None
    event: KeyframeEvent | None

    def __post_init__(self) -> None:
        if self.anchor is None and self.event is None:
            raise InvalidDataError("a correction needs an automatic event, a manual one or both")

    def to_dict(self) -> JSONObject:
        result: JSONObject = {}
        if self.anchor is not None:
            result["anchor"] = self.anchor.to_dict()
        if self.event is not None:
            result["event"] = self.event.to_dict()
        return result

    @staticmethod
    def from_dict(data: object) -> EventCorrection:
        obj = read_object(data, "EventCorrection")
        anchor, event = obj.get("anchor"), obj.get("event")
        return EventCorrection(
            None if anchor is None else KeyframeEvent.from_dict(anchor),
            None if event is None else KeyframeEvent.from_dict(event),
        )


@dataclass(frozen=True, slots=True)
class Annotation:
    """The keyframes of a clip the user has checked completely, as they were then: ground truth for the
    accuracy report, whatever later versions detect."""

    events: EventSet
    day: date

    def sped_up(self, factor: float) -> Annotation:
        """See `EventSet.sped_up`."""
        return Annotation(self.events.sped_up(factor), self.day)

    def to_dict(self) -> JSONObject:
        return {**self.events.to_dict(), "day": self.day.isoformat()}

    @staticmethod
    def from_dict(data: object) -> Annotation:
        obj = read_object(data, "Annotation")
        try:
            day = date.fromisoformat(read_str(obj, "day"))
        except ValueError as e:
            raise InvalidDataError(f"invalid day: {e}") from e
        return Annotation(EventSet.from_dict(obj), day)


def _match(
    wanted: list[tuple[int, KeyframeEvent, float]], automatic: EventSet, taken: set[int]
) -> tuple[set[int], set[int]]:
    """Pairs each `(id, event, tolerance)` with at most one automatic event of its kind and side, closest
    pairs first. Returns the matched ids and the indices of the matched automatic events."""
    pairs = sorted(
        (abs(candidate.time - event.time), i, j)
        for i, event, tolerance in wanted
        for j, candidate in enumerate(automatic.events)
        if j not in taken
        and (candidate.kind, candidate.side) == (event.kind, event.side)
        and abs(candidate.time - event.time) <= tolerance
    )
    ids: set[int] = set()
    indices: set[int] = set()
    for _, i, j in pairs:
        if i not in ids and j not in indices:
            ids.add(i)
            indices.add(j)
    return ids, indices


@dataclass(frozen=True, slots=True)
class EventOverrides:
    """All corrections of one analysis."""

    corrections: tuple[EventCorrection, ...] = ()

    def correcting(self, old: KeyframeEvent | None, new: KeyframeEvent | None) -> EventOverrides:
        """Adds one change to an event of the merged set: move (`old`, `new`), add (`None`, `new`) or delete
        (`old`, `None`). `new` must be marked as manual. Correcting a corrected event again keeps its link to
        the automatic one."""
        if new is not None and new.source is not EventSource.MANUAL:
            raise InvalidDataError("a corrected event must be marked as manual")
        corrections = list(self.corrections)
        earlier = next((c for c in corrections if old is not None and c.event == old), None)
        if earlier is not None:
            corrections.remove(earlier)
            anchor = earlier.anchor
        else:
            anchor = old
        if anchor is not None or new is not None:
            corrections.append(EventCorrection(anchor, new))
        return EventOverrides(tuple(corrections))

    def without(self, event: KeyframeEvent) -> EventOverrides:
        """Drops the correction that produced `event`: the automatic event returns (none for an added one)."""
        return EventOverrides(tuple(c for c in self.corrections if c.event != event))

    def apply(self, automatic: EventSet, settings: EventSettings) -> EventSet:
        """The events that count: `automatic` with the corrections.

        A correction belongs to the automatic event of the same kind and side nearest to its anchor, so it
        survives a recomputation that shifts the events a little. Deletions use a tighter tolerance, so they
        do not remove a different event nearby. A manual event without such a match (added, or its automatic
        one is gone) replaces an automatic event found near its own time, so nothing appears twice.
        """
        tolerance = settings.override_match_tolerance
        anchored = [
            (i, c.anchor, settings.deletion_match_tolerance if c.event is None else tolerance)
            for i, c in enumerate(self.corrections)
            if c.anchor is not None
        ]
        matched, replaced = _match(anchored, automatic, set())
        unmatched = [
            (i, c.event, tolerance)
            for i, c in enumerate(self.corrections)
            if c.event is not None and i not in matched
        ]
        replaced |= _match(unmatched, automatic, replaced)[1]
        kept = (e for j, e in enumerate(automatic.events) if j not in replaced)
        manual = (c.event for c in self.corrections if c.event is not None)
        return EventSet((*kept, *manual))

    def sped_up(self, factor: float) -> EventOverrides:
        """See `EventSet.sped_up`."""
        return EventOverrides(
            tuple(
                EventCorrection(*(None if e is None else _sped_up(e, factor) for e in (c.anchor, c.event)))
                for c in self.corrections
            )
        )

    def to_dict(self) -> JSONObject:
        return {"corrections": [c.to_dict() for c in self.corrections]}

    @staticmethod
    def from_dict(data: object) -> EventOverrides:
        obj = read_object(data, "EventOverrides")
        corrections = read_list(read_field(obj, "corrections"), "corrections")
        return EventOverrides(tuple(EventCorrection.from_dict(c) for c in corrections))


STRIDE_SPREAD = 0.25
"""How much shorter or longer than the contacts tell a stride may be."""


def stride_time(events: EventSet) -> float | None:
    """Seconds of a stride (two steps) as the contacts' touchdowns tell, whichever foot's they are (left and
    right may still be exchanged); `None` with fewer than two."""
    step = _usual(b.touchdown.time - a.touchdown.time for a, b in itertools.pairwise(events.contacts()))
    return None if step is None else 2 * step


def measured_stride(events: EventSet) -> float | None:
    """Seconds of a stride by the feet's turns: twice the usual step from one foot to the other, without such
    a step the time between two touchdowns of the same foot. A contact missing in between does not lengthen
    it. `None` without either."""
    step = _usual(b.touchdown.time - a.touchdown.time for a, b in events.steps())
    if step is not None:
        return 2 * step
    return _usual(
        b.touchdown.time - a.touchdown.time
        for a, b in itertools.pairwise(events.contacts())
        if a.side is not None and a.side is b.side
    )


def _usual(times: Iterable[float]) -> float | None:
    """The median of `times` without those over a contact not found; two events the user put on one frame
    tell no time."""
    known = [time for time in times if time > 0]
    if not known:
        return None
    middle = statistics.median(known)
    return statistics.median(time for time in known if time < 1.5 * middle)
