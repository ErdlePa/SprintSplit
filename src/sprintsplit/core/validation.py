"""How far the automatic keyframes are from the ones the user set by hand.

In a clip the user marked as completely checked, every keyframe is ground truth. Otherwise only those the
user moved or added are: one that was left alone may never have been looked at, and one that was deleted may
have been right (e.g. deleted because an angle measured there was not).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from sprintsplit.core.events import Annotation, EventKind, EventOverrides, EventSet, KeyframeEvent
from sprintsplit.core.serialization import JSONObject

SCORED = (EventKind.MOVEMENT_ONSET, EventKind.FRONT_BLOCK_EXIT, EventKind.TOUCHDOWN, EventKind.TOE_OFF)
"""The set position is marked by convention and the rear block exit is not annotated."""

_WINDOW = 0.15
"""Seconds within which an automatic event counts as the annotated one; well below a step."""


@dataclass(frozen=True, slots=True)
class Comparison:
    matched: tuple[tuple[KeyframeEvent, KeyframeEvent], ...]
    """(manual, automatic) of the same kind and side."""
    missed: tuple[KeyframeEvent, ...]
    wrong_side: tuple[KeyframeEvent, ...]
    """Manual events that were only found for the other foot."""
    deleted: int
    """Events the user deleted. Not judged."""
    extra: int
    """Automatic events without a counterpart. Only meaningful against a completely checked clip."""


def compare(automatic: EventSet, truth: EventOverrides | Annotation) -> Comparison:
    if isinstance(truth, Annotation):
        given, deleted = list(truth.events.events), 0
    else:
        given = [c.event for c in truth.corrections if c.event is not None]
        deleted = sum(
            c.event is None and c.anchor is not None and c.anchor.kind in SCORED for c in truth.corrections
        )
    manual = [e for e in given if e.kind in SCORED]
    free = [e for e in automatic.events if e.kind in SCORED]
    matched: dict[int, KeyframeEvent] = {}
    pairs = sorted(
        (abs(a.time - m.time), i, j)
        for i, m in enumerate(manual)
        for j, a in enumerate(free)
        if (a.kind, a.side) == (m.kind, m.side) and abs(a.time - m.time) <= _WINDOW
    )
    used: set[int] = set()
    for _, i, j in pairs:
        if i not in matched and j not in used:
            matched[i] = free[j]
            used.add(j)
    missed, wrong_side = [], []
    for i, m in enumerate(manual):
        if i in matched:
            continue
        other = next(
            (
                j
                for j, a in enumerate(free)
                if j not in used
                and a.kind is m.kind
                and a.side is not m.side
                and abs(a.time - m.time) <= _WINDOW
            ),
            None,
        )
        if other is None:
            missed.append(m)
        else:
            used.add(other)
            wrong_side.append(m)
    return Comparison(
        tuple((manual[i], a) for i, a in sorted(matched.items())),
        tuple(missed),
        tuple(wrong_side),
        deleted,
        len(free) - len(used),
    )


def contact_time_errors(comparison: Comparison) -> list[float]:
    """Automatic minus manual contact time in seconds, for contacts annotated at both ends."""
    automatic = dict(comparison.matched)
    return [
        automatic[c.toe_off].time - automatic[c.touchdown].time - c.duration
        for c in EventSet(tuple(automatic)).contacts()
    ]


def statistics(errors: Sequence[float]) -> JSONObject:
    """Median and 90th percentile of the absolute errors, and the median with sign (bias)."""
    if not errors:
        return {"n": 0}
    absolute = np.abs(errors)
    return {
        "n": len(errors),
        "median": float(np.median(absolute)),
        "p90": float(np.percentile(absolute, 90)),
        "bias": float(np.median(errors)),
    }
