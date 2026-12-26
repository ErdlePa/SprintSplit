"""Which frame is shown when: the only place that converts between file time and real time."""

import bisect
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class PlaybackClock:
    """Slow-motion videos play `slow_motion_factor` times slower than reality; the analysis works in real
    time, the video in file time."""

    frame_times: Sequence[float]
    """Presentation time of every frame in file seconds, ascending."""
    slow_motion_factor: float = 1.0

    def real_time(self, file_time: float) -> float:
        return file_time / self.slow_motion_factor

    def file_seconds(self, elapsed: float, speed: float) -> float:
        """File seconds to advance after `elapsed` wall seconds at `speed` (1 = as fast as in reality)."""
        return elapsed * speed * self.slow_motion_factor

    def index_at(self, file_time: float) -> int:
        """The frame on screen at `file_time`: the last one that has started."""
        # Half a microsecond of slack, so that adding up intervals still reaches the frame.
        return max(0, bisect.bisect_right(self.frame_times, file_time + 5e-7) - 1)
