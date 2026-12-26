"""Time series for event detection: derivatives, extrema, threshold crossings and movement onsets.

Times are presentation times in seconds and may be spaced unevenly; gaps are NaN values. All thresholds are
arguments: the detectors pass them from `AnalysisConfiguration`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sprintsplit.core.errors import InvalidDataError
from sprintsplit.core.kinematics import JointAngles, RunningDirection
from sprintsplit.core.model import PoseSequence

type FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class Signal:
    """Values over strictly increasing times; NaN where there is no value. The arrays are read-only copies."""

    times: FloatArray
    values: FloatArray

    def __post_init__(self) -> None:
        for name in ("times", "values"):
            array = np.array(getattr(self, name), dtype=np.float64)
            array.flags.writeable = False
            object.__setattr__(self, name, array)
        if self.times.ndim != 1 or self.times.shape != self.values.shape:
            raise InvalidDataError("a signal needs one value per time")
        if not np.all(np.diff(self.times) > 0):
            raise InvalidDataError("signal times must increase strictly")

    def __len__(self) -> int:
        return len(self.times)

    def runs(self) -> Iterator[slice]:
        """The stretches without gaps."""
        finite = np.concatenate(([False], np.isfinite(self.values), [False]))
        edges = np.flatnonzero(finite[1:] != finite[:-1])
        for start, stop in zip(edges[::2], edges[1::2], strict=True):
            yield slice(int(start), int(stop))

    def derivative(self) -> Signal:
        """Rate of change per second (central differences for uneven spacing, one-sided at the ends of a
        run); NaN in gaps and for isolated samples. Apply twice for the acceleration."""
        result = np.full(len(self), np.nan)
        for run in self.runs():
            if run.stop - run.start > 1:
                result[run] = np.gradient(self.values[run], self.times[run])
        return Signal(self.times, result)


@dataclass(frozen=True, slots=True)
class Extremum:
    """A local maximum or minimum, refined between the samples."""

    index: int
    """Sample next to the extremum."""
    time: float
    value: float


def extrema(
    signal: Signal, *, minimum_distance: float, minimum_prominence: float, minima: bool = False
) -> list[Extremum]:
    """Local maxima (or minima) at least `minimum_distance` seconds apart, the more prominent one winning.

    The prominence is measured across gaps; samples next to a gap or at the ends of the signal are never
    extrema. Time and value come from the parabola through the peak sample and its neighbours.
    """
    from scipy.signal import find_peaks  # here: slow to load, see `app.main`

    sign = -1.0 if minima else 1.0
    finite = np.flatnonzero(np.isfinite(signal.values))
    peaks, found = find_peaks(sign * signal.values[finite], prominence=minimum_prominence, plateau_size=1)
    candidates: list[tuple[float, Extremum]] = []
    for i, prominence, left, right in zip(
        peaks, found["prominences"], found["left_edges"], found["right_edges"], strict=True
    ):
        index, first, last = int(finite[i]), int(finite[left]), int(finite[right])
        if finite[right + 1] - finite[left - 1] != right - left + 2:  # touches a gap
            continue
        if first == last:
            around = slice(index - 1, index + 2)
            time, value = _vertex(signal.times[around], sign * signal.values[around])
        else:  # a flat top: its middle
            time = float(signal.times[first] + signal.times[last]) / 2
            value = sign * float(signal.values[index])
        candidates.append((float(prominence), Extremum(index, time, sign * value)))
    kept: list[Extremum] = []
    for _, candidate in sorted(candidates, key=lambda c: -c[0]):
        if all(abs(candidate.time - other.time) >= minimum_distance for other in kept):
            kept.append(candidate)
    return sorted(kept, key=lambda e: e.time)


def _vertex(times: FloatArray, values: FloatArray) -> tuple[float, float]:
    """Vertex of the parabola through a peak sample (the middle one) and its lower neighbours."""
    t0, t1, t2 = (float(t - times[1]) for t in times)
    v0, v1, v2 = (float(v) for v in values)
    rise, fall = (v1 - v0) / (t1 - t0), (v2 - v1) / (t2 - t1)
    a = (fall - rise) / (t2 - t0)
    b = rise - a * (t0 + t1)
    x = -b / (2 * a)
    return float(times[1]) + x, v1 + (a * x + b) * x


def crossings(signal: Signal, level: float, *, rising: bool) -> list[float]:
    """Times at which the signal crosses `level` upwards (or downwards), interpolated linearly."""
    values = signal.values - level if rising else level - signal.values
    before, after = values[:-1], values[1:]
    result = []
    for i in np.flatnonzero((before < 0) & (after >= 0)):  # comparisons with NaN are false
        share = before[i] / (before[i] - after[i])
        result.append(float(signal.times[i] + share * (signal.times[i + 1] - signal.times[i])))
    return result


def rolling_std(signal: Signal, window: float) -> Signal:
    """Standard deviation in a window of `window` seconds around each sample, ignoring gaps; NaN with fewer
    than two values."""
    result = np.full(len(signal), np.nan)
    starts = np.searchsorted(signal.times, signal.times - window / 2, side="left")
    stops = np.searchsorted(signal.times, signal.times + window / 2, side="right")
    for i, (start, stop) in enumerate(zip(starts, stops, strict=True)):
        finite = signal.values[start:stop][np.isfinite(signal.values[start:stop])]
        if len(finite) > 1:
            result[i] = float(np.std(finite))
    return Signal(signal.times, result)


def onset(
    signal: Signal, rest: tuple[float, float], *, factor: float, minimum_deviation: float = 0.0
) -> float | None:
    """When the signal first leaves the rest phase `rest` (start and end time) for good measure.

    The threshold is `factor` standard deviations of the rest phase from its mean, at least
    `minimum_deviation`. Returns the time of the first value after the rest phase beyond it, interpolated
    from the value before (gaps are skipped), or `None`.
    """
    finite = np.isfinite(signal.values)
    times, values = signal.times[finite], signal.values[finite]
    quiet = values[(times >= rest[0]) & (times <= rest[1])]
    if len(quiet) < 2:
        return None
    threshold = max(factor * float(np.std(quiet)), minimum_deviation)
    deviation = np.abs(values - float(np.mean(quiet)))
    beyond = np.flatnonzero((times > rest[1]) & (deviation > threshold))
    if len(beyond) == 0:
        return None
    i = int(beyond[0])  # at least two quiet values lie before it
    if deviation[i - 1] > threshold:
        return float(times[i])
    share = (threshold - deviation[i - 1]) / (deviation[i] - deviation[i - 1])
    return float(times[i - 1] + share * (times[i] - times[i - 1]))


def angle_signal(
    sequence: PoseSequence, direction: RunningDirection, angle: Callable[[JointAngles], float | None]
) -> Signal:
    """One angle per frame, e.g. `angle_signal(sequence, direction, lambda a: a.knee(Side.LEFT))`."""
    values = [None if f.pose is None else angle(JointAngles(f.pose, direction)) for f in sequence.frames]
    return Signal(sequence.times, np.array([np.nan if v is None else v for v in values]))
