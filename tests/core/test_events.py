import dataclasses

import pytest

from sprintsplit.core.configuration import EventSettings
from sprintsplit.core.errors import InvalidDataError
from sprintsplit.core.events import EventKind, EventOverrides, EventSet, EventSource, KeyframeEvent
from sprintsplit.core.metrics import METRICS, MetricValue
from sprintsplit.core.model import Side


def event(kind: EventKind, side: Side, time: float) -> KeyframeEvent:
    return KeyframeEvent(kind, side, time, round(time * 100))


def manual(base: KeyframeEvent, time: float) -> KeyframeEvent:
    return dataclasses.replace(base, time=time, source=EventSource.MANUAL)


def test_corrections_survive_a_new_automatic_result() -> None:
    down_l = event(EventKind.TOUCHDOWN, Side.LEFT, 0.10)
    off_l = event(EventKind.TOE_OFF, Side.LEFT, 0.22)
    down_r = event(EventKind.TOUCHDOWN, Side.RIGHT, 0.32)
    off_r = event(EventKind.TOE_OFF, Side.RIGHT, 0.43)
    automatic = EventSet((off_r, down_r, off_l, down_l))
    assert [c.side for c in automatic.contacts()] == [Side.LEFT, Side.RIGHT]
    assert len(automatic.steps()) == 1
    assert automatic.of(side=Side.RIGHT) == [down_r, off_r]

    settings, tight = EventSettings(), EventSettings(0.001, 0.001)
    # No step across a contact without toe-off.
    gap = EventSet((down_l, off_l, down_r, event(EventKind.TOUCHDOWN, Side.LEFT, 0.54),
                    event(EventKind.TOE_OFF, Side.LEFT, 0.66)))  # fmt: skip
    assert len(gap.contacts()) == 2
    assert gap.steps() == []

    added = manual(event(EventKind.TOUCHDOWN, Side.LEFT, 0.54), 0.54)
    overrides = (
        EventOverrides()
        .correcting(off_l, manual(off_l, 0.21))
        .correcting(down_r, None)
        .correcting(None, added)
    )
    merged = overrides.apply(automatic, settings)
    assert merged.events == (down_l, manual(off_l, 0.21), off_r, added)
    assert merged.contacts(Side.LEFT)[0].duration == pytest.approx(0.11)

    # Recomputed events moved a little: the corrections follow them by kind, side and nearest time.
    shifted = EventSet(tuple(dataclasses.replace(e, time=e.time + 0.03) for e in automatic.events))
    assert [e.time for e in overrides.apply(shifted, settings).events] == pytest.approx(
        [0.13, 0.21, 0.46, 0.54]
    )
    # Without a matching automatic event the moved one stays and the deletion does nothing.
    assert overrides.apply(EventSet((down_r,)), tight).events == (manual(off_l, 0.21), added)
    assert overrides.apply(EventSet((dataclasses.replace(down_r, time=5),)), settings).events[-1].time == 5

    # A later detector finds what the user added or moved far: no duplicates. A deletion spares a neighbour.
    found = EventSet((dataclasses.replace(added, time=0.55, source=EventSource.AUTOMATIC),))
    assert overrides.apply(found, settings).of(EventKind.TOUCHDOWN) == [added]
    neighbour = EventSet((dataclasses.replace(down_r, time=0.40),))
    assert overrides.apply(neighbour, settings).of(side=Side.RIGHT) == [*neighbour.events]

    # Correcting again keeps the link to the automatic event; deleting an added event forgets it.
    again = overrides.correcting(manual(off_l, 0.21), manual(off_l, 0.20)).correcting(added, None)
    assert again.apply(automatic, settings).events == (down_l, manual(off_l, 0.20), off_r)
    assert len(again.corrections) == 2
    with pytest.raises(InvalidDataError):
        overrides.correcting(down_l, down_l)

    # Reverting one event brings the automatic one back.
    reverted = overrides.without(manual(off_l, 0.21)).apply(automatic, settings)
    assert reverted.of(EventKind.TOE_OFF, Side.LEFT) == [off_l]
    assert EventOverrides.from_dict(overrides.to_dict()) == overrides
    assert EventSet.from_dict(merged.to_dict()) == merged
    value = MetricValue("topSpeed.step.contactTime", 0.11, Side.LEFT, 0, 0.008)
    assert str(METRICS[value.metric].name) == "Kontaktzeit"
    assert "topSpeed.touchdown.shankAngle" in METRICS
