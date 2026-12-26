"""Two analyses side by side, without widgets: which frames belong together and how the figures differ."""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from sprintsplit.app.results.model import block_side, metric_label
from sprintsplit.app.review.playback import PlaybackClock
from sprintsplit.app.support.formatting import UNIT_FORMATS
from sprintsplit.core.events import EventKind, EventSet
from sprintsplit.core.language import Text, tr
from sprintsplit.core.metrics import EVENT_NAMES, METRICS, SIDE_NAMES, MetricValue, Unit
from sprintsplit.core.model import Side

_LEGS = (("front", Text("vorderes Bein", "front leg")), ("rear", Text("hinteres Bein", "rear leg")))


@dataclass(frozen=True)
class Keyframe:
    """The `number`-th event of one kind (and side, if told apart), counted from 0."""

    kind: EventKind
    side: Side | None
    number: int

    @property
    def label(self) -> str:
        again = tr(f" ({self.number + 1}.)", f" (no. {self.number + 1})") if self.number else ""
        side = "" if self.side is None else f" {SIDE_NAMES[self.side]}"
        return str(EVENT_NAMES[self.kind]) + side + again


def keyframes(events: EventSet, by_side: bool) -> dict[Keyframe, int]:
    """Every event of the analysis and its frame, in the order of time.

    `by_side` tells left from right, for runs at top speed; starts are matched by their order alone, since
    two athletes need not have the same foot in the front block."""
    found: dict[Keyframe, int] = {}
    count: dict[tuple[EventKind, Side | None], int] = {}
    for event in sorted(events.of(), key=lambda e: e.time):
        key = event.kind, event.side if by_side else None
        found[Keyframe(*key, count.get(key, 0))] = event.frame_index
        count[key] = count.get(key, 0) + 1
    return found


def matching_frame(
    clock: PlaybackClock, anchor: int, index: int, other: PlaybackClock, other_anchor: int
) -> int:
    """The frame of the other video as long after its anchor, in real time, as `index` is after `anchor`:
    the nearest one, since the two may have different frame rates."""
    since = clock.real_time(clock.frame_times[index] - clock.frame_times[anchor])
    time = other.frame_times[other_anchor] + since * other.slow_motion_factor
    before = other.index_at(time)
    after = min(before + 1, len(other.frame_times) - 1)
    return min((before, after), key=lambda i: abs(other.frame_times[i] - time))


def _parts(values: Sequence[MetricValue], events: EventSet) -> dict[tuple[str, int, str], float]:
    """Mean per metric, with an order number and name for parts of it: angles in the blocks per leg, since
    the mean of both legs is an angle neither had, and the steps of a start one by one, as far as they can be
    numbered, since a mean over them depends on how many the clip holds."""
    grouped: dict[tuple[str, int, str], list[float]] = {}
    numbered = events.start_contacts()
    for value in values:
        order, part = 0, ""
        if METRICS[value.metric].event is EventKind.SET_POSITION and value.side is not None:
            found = [
                (i, str(name)) for i, (leg, name) in enumerate(_LEGS) if value.side is block_side(events, leg)
            ]
            if not found:
                continue
            order, part = found[0]
        elif value.metric.startswith("blockStart.") and value.step_index is not None:
            if value.step_index >= numbered:
                continue
            order, part = (
                value.step_index,
                tr(f"Schritt {value.step_index + 1}", f"Step {value.step_index + 1}"),
            )
        grouped.setdefault((value.metric, order, part), []).append(value.value)
    return {key: statistics.fmean(found) for key, found in grouped.items()}


def differences(
    first: Sequence[MetricValue],
    first_events: EventSet,
    second: Sequence[MetricValue],
    second_events: EventSet,
    doubt: bool,
) -> list[tuple[str, str, str, str]]:
    """Name, value of each and second minus first, for what both measured, in the order of the catalogue.
    With `doubt` lengths and speeds are left out."""
    a, b = _parts(first, first_events), _parts(second, second_events)
    rows = []
    order = list(METRICS)
    for key in sorted(a.keys() & b.keys(), key=lambda k: (order.index(k[0]), k[1])):
        metric, _, part = key
        if doubt and METRICS[metric].needs_calibration:
            continue
        definition = METRICS[metric]
        text = UNIT_FORMATS[definition.unit]
        change = b[key] - a[key]
        shown = text(change)
        if change > 0 and shown != text(0.0):
            shown = f"+{shown}"
        if definition.unit is Unit.RATIO:
            shown = shown.replace("%", tr("Prozentpunkte", "percentage points"))
        name = metric_label(definition) + (f" – {part}" if part else "")
        rows.append((name, text(a[key]), text(b[key]), shown))
    return rows
