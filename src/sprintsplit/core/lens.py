"""How a phone's lens bends the picture, and taking it out again.

Video of a phone is not quite what a pinhole camera sees: the picture grows towards its sides, then shrinks
again. A sprinter seemed 3 % faster halfway to the picture's edges than in its middle.

Measured, not fitted to athletes: evenly spaced windows, and the same floor lines seen at two tilts of the
camera (their own bends drop out) gave the same two numbers independently.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sprintsplit.core.geometry import Vector2
from sprintsplit.core.serialization import JSONObject, read_float, read_object

_CORNER = 1.15
"""Farthest from the middle a point of a 16:9 picture lies, in halves of its longer side: beyond, where only
drawn lines go, the picture is taken to grow no further."""
_ROUNDS = 12
"""Repetitions until a point is straightened to far below a pixel."""


@dataclass(frozen=True, slots=True)
class Lens:
    """A point that a pinhole camera would show `r` (halves of the picture's longer side) from the middle
    shows at `r (1 + first r² + second r⁴)`."""

    first: float
    second: float
    width: float
    """Of the upright picture, pixels."""
    height: float

    def _scaled(self, point: Vector2, inverse: bool) -> Vector2:
        half = max(self.width, self.height) / 2
        dx, dy = point.x - self.width / 2, point.y - self.height / 2
        shown = math.hypot(dx, dy) / half
        factor = self._growth(shown)
        if inverse:
            first, second = self.first, self.second
            for _ in range(_ROUNDS):  # `_growth` written out: every joint of a clip comes through here
                r = shown / factor
                square = (r if r < _CORNER else _CORNER) ** 2
                factor = 1 + first * square + second * square * square
            factor = 1 / factor
        return Vector2(self.width / 2 + dx * factor, self.height / 2 + dy * factor)

    def _growth(self, r: float) -> float:
        square = min(r, _CORNER) ** 2
        return 1 + self.first * square + self.second * square * square

    def bent(self, point: Vector2) -> Vector2:
        """Where the lens shows the point a pinhole camera shows at `point`."""
        return self._scaled(point, inverse=False)

    def straight(self, point: Vector2) -> Vector2:
        """Where a pinhole camera would show what the picture shows at `point`."""
        return self._scaled(point, inverse=True)

    def straight_line(self, start: Vector2, end: Vector2) -> tuple[Vector2, Vector2]:
        """The ends of the straight line that shows bent around the one from `start` to `end` fitted to it."""
        way = end - start
        points = [self.straight(start + way * float(t)) for t in np.linspace(0, 1, 41)]
        at: NDArray[np.float64] = np.array([[p.x, p.y] for p in points])
        centre = at.mean(axis=0)
        direction = np.linalg.svd(at - centre)[2][0]
        ends = [centre + direction * float((at[i] - centre) @ direction) for i in (0, -1)]
        return Vector2(float(ends[0][0]), float(ends[0][1])), Vector2(float(ends[1][0]), float(ends[1][1]))

    def bow(self, y: float) -> float:
        """How far a level line at the height `y` of the picture rises from its middle to its left and right
        edges, pixels (as `linetrace.TrackLines.bow`)."""
        u = np.linspace(-1, 1, 81)
        shown = [self.bent(Vector2(self.width / 2 * (1 + float(v)), y)).y for v in u]
        return float(np.polyfit(u, shown, 2)[0])

    def to_dict(self) -> JSONObject:
        return {"first": self.first, "second": self.second, "width": self.width, "height": self.height}

    @staticmethod
    def from_dict(data: object) -> Lens:
        obj = read_object(data, "Lens")
        return Lens(*(read_float(obj, key) for key in ("first", "second", "width", "height")))
