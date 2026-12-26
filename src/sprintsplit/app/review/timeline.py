"""Which part of the clip the timeline shows and where a time lies in it (no widgets).

The axis is real time, like the events; frames are addressed by their position in the pose sequence.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence

from sprintsplit.core.events import EventSet, KeyframeEvent

MINIMUM_FRAMES_SHOWN = 10


class TimelineModel:
    def __init__(self, times: Sequence[float], bounds: tuple[int, int] | None = None) -> None:
        """`bounds`: first frame position and end (exclusive) of the part shown; positions stay those of
        `times`."""
        self.times = list(times) or [0.0]
        first, end = bounds or (0, len(self.times))
        self._low = min(first, len(self.times) - 1)
        self._high = min(max(end - 1, self._low), len(self.times) - 1)
        interval = (self.times[-1] - self.times[0]) / max(1, len(self.times) - 1)
        self._minimum_span = max(MINIMUM_FRAMES_SHOWN * interval, 1e-3)
        self.start, self.end = 0.0, 1.0
        self.reset()

    @property
    def first(self) -> float:
        return self.times[self._low]

    @property
    def last(self) -> float:
        return max(self.times[self._high], self.first + self._minimum_span)

    def reset(self) -> None:
        """Shows the whole clip."""
        self.start, self.end = self.first, self.last

    def x_of(self, time: float, width: float) -> float:
        return (time - self.start) / (self.end - self.start) * width

    def time_at(self, x: float, width: float) -> float:
        return self.start + x / max(width, 1) * (self.end - self.start)

    def position_at(self, x: float, width: float) -> int:
        """The frame nearest to the horizontal position `x`."""
        time = self.time_at(x, width)
        i = bisect.bisect_left(self.times, time)
        if i >= len(self.times):
            i = len(self.times) - 1
        elif i > 0 and time - self.times[i - 1] <= self.times[i] - time:
            i -= 1
        return min(max(i, self._low), self._high)

    def _window(self, start: float, span: float) -> None:
        span = min(max(span, self._minimum_span), self.last - self.first)
        self.start = min(max(start, self.first), self.last - span)
        self.end = self.start + span

    def zoom(self, factor: float, anchor: float) -> None:
        """Magnifies by `factor`, keeping the time `anchor` where it is."""
        span = (self.end - self.start) / factor
        share = (anchor - self.start) / (self.end - self.start)
        self._window(anchor - share * min(max(span, self._minimum_span), self.last - self.first), span)

    def pan(self, seconds: float) -> None:
        self._window(self.start + seconds, self.end - self.start)

    def show(self, start: float, end: float) -> None:
        """Zooms to a phase, with some room around it."""
        margin = 0.25 * (end - start)
        self._window(start - margin, end - start + 2 * margin)

    def follow(self, time: float) -> None:
        """Shifts the window so that `time` is visible."""
        if not self.start <= time <= self.end:
            self._window(time - (self.end - self.start) / 2, self.end - self.start)


def neighbouring_event(
    events: EventSet, time: float, direction: int, current: KeyframeEvent | None = None
) -> KeyframeEvent | None:
    """The next (`direction` 1) or previous (-1) event after `current`, else seen from `time`. Stepping from
    an event goes by its place in the list, so events of the same instant are all reached."""
    if current in events.events:
        i = events.events.index(current) + direction
        return events.events[i] if 0 <= i < len(events.events) else None
    slack = 1e-6
    if direction > 0:
        return next((e for e in events.events if e.time > time + slack), None)
    return next((e for e in reversed(events.events) if e.time < time - slack), None)
