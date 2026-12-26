"""Top-speed keyframes derived from the ground contacts: mid stance, maximum knee lift and maximum hip
extension.

`step_index` of every event is that of a ground contact: mid stance belongs to the contact it lies in, the
two swing events to the contact of the same foot whose toe-off starts the swing.
"""

from __future__ import annotations

from operator import methodcaller

import numpy as np

from sprintsplit.core.configuration import KeyframeSettings
from sprintsplit.core.contacts import event_at, support_foot_x
from sprintsplit.core.events import Contact, EventKind, EventSet, KeyframeEvent
from sprintsplit.core.kinematics import RunningDirection, body_centre
from sprintsplit.core.model import PoseSequence, Side
from sprintsplit.core.signals import Signal, angle_signal, crossings, extrema


def top_speed_keyframes(
    sequence: PoseSequence,
    direction: RunningDirection,
    contacts: EventSet,
    settings: KeyframeSettings | None = None,
) -> EventSet:
    """`contacts` (from `detect_contacts`) plus the keyframes between and within them."""
    s = settings or KeyframeSettings()
    centres = []
    for frame in sequence.frames:
        centre = None if frame.pose is None else body_centre(frame.pose)
        centres.append(np.nan if centre is None else centre.x)

    events = list(contacts.events)
    for side in Side:
        ahead = Signal(sequence.times, (support_foot_x(sequence, side) - np.array(centres)) * direction.sign)
        thigh = angle_signal(sequence, direction, methodcaller("thigh", side))
        own = contacts.contacts(side)
        for i, contact in enumerate(own):
            mid = _mid_stance(sequence, ahead, contact, s)
            # Capped, so a missed contact does not let the window reach into the next swing.
            end = contact.toe_off.time + s.maximum_swing_duration
            if i + 1 < len(own):
                end = min(end, own[i + 1].touchdown.time)
            events += [mid, *_swing_events(sequence, thigh, contact, mid.time, end, s)]
    return EventSet(tuple(events))


def _mid_stance(
    sequence: PoseSequence, ahead: Signal, contact: Contact, s: KeyframeSettings
) -> KeyframeEvent:
    """When the foot passes under the centre of mass, else the middle of the contact."""
    start, end = contact.touchdown.time, contact.toe_off.time
    passing = next((t for t in crossings(ahead, 0.0, rising=False) if start <= t <= end), None)
    confidence = min(contact.touchdown.confidence, contact.toe_off.confidence)
    if passing is None:
        passing, confidence = (start + end) / 2, confidence * s.fallback_confidence_factor
    assert contact.side is not None
    return event_at(
        sequence, EventKind.MID_STANCE, contact.side, passing, confidence, contact.touchdown.step_index
    )


def _swing_events(
    sequence: PoseSequence,
    thigh: Signal,
    contact: Contact,
    start: float,
    end: float,
    s: KeyframeSettings,
) -> list[KeyframeEvent]:
    """Thigh most forward-up (knee lift) and most rearward (hip extension) between `start` and `end`.

    `start` is the mid stance rather than the toe-off: the thigh may reverse right at the toe-off."""
    result = []
    for kind, minima in ((EventKind.MAX_KNEE_LIFT, False), (EventKind.MAX_HIP_EXTENSION, True)):
        found = [
            e
            for e in extrema(
                thigh, minimum_distance=0.0, minimum_prominence=s.minimum_thigh_prominence, minima=minima
            )
            if start < e.time < end
        ]
        if found:
            best = min(found, key=lambda e: e.value if minima else -e.value)
            assert contact.side is not None
            result.append(
                event_at(
                    sequence,
                    kind,
                    contact.side,
                    best.time,
                    contact.toe_off.confidence,
                    contact.touchdown.step_index,
                )
            )
    return result
