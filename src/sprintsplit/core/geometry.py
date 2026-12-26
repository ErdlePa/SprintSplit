"""2D geometry in image pixel space.

Convention used throughout `core`: pixels of the upright image, origin bottom-left, **y pointing up**.
Pixels, not normalized coordinates, are used for every angle computation; otherwise non-square aspect ratios
distort the angles. Single points use `Vector2`; time series use NumPy arrays of shape `(n, 2)`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from sprintsplit.core.serialization import JSONObject, read_float, read_object


@dataclass(frozen=True, slots=True)
class Vector2:
    """2D vector or point in pixels (y up)."""

    x: float
    y: float

    @property
    def length(self) -> float:
        return math.hypot(self.x, self.y)

    @property
    def length_squared(self) -> float:
        return self.x * self.x + self.y * self.y

    def dot(self, other: Vector2) -> float:
        return self.x * other.x + self.y * other.y

    def cross(self, other: Vector2) -> float:
        """z-component of the 3D cross product."""
        return self.x * other.y - self.y * other.x

    def distance_to(self, other: Vector2) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def __add__(self, other: Vector2) -> Vector2:
        return Vector2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: Vector2) -> Vector2:
        return Vector2(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> Vector2:
        return Vector2(self.x * scalar, self.y * scalar)

    def __truediv__(self, scalar: float) -> Vector2:
        return Vector2(self.x / scalar, self.y / scalar)

    def __neg__(self) -> Vector2:
        return Vector2(-self.x, -self.y)

    @staticmethod
    def lerp(a: Vector2, b: Vector2, t: float) -> Vector2:
        """Linear interpolation; `t = 0` gives `a`, `t = 1` gives `b`."""
        return a + (b - a) * t

    def to_dict(self) -> JSONObject:
        return {"x": self.x, "y": self.y}

    @staticmethod
    def from_dict(data: object) -> Vector2:
        obj = read_object(data, "Vector2")
        return Vector2(read_float(obj, "x"), read_float(obj, "y"))


ZERO = Vector2(0.0, 0.0)


@dataclass(frozen=True, slots=True)
class Rect2:
    """Axis-aligned rectangle in pixels (y up)."""

    min_x: float
    min_y: float
    max_x: float
    max_y: float

    @staticmethod
    def bounding(points: Iterable[Vector2]) -> Rect2 | None:
        """Bounding box of the points, or `None` if there are none."""
        pts = list(points)
        if not pts:
            return None
        xs = [p.x for p in pts]
        ys = [p.y for p in pts]
        return Rect2(min(xs), min(ys), max(xs), max(ys))

    @property
    def width(self) -> float:
        return self.max_x - self.min_x

    @property
    def height(self) -> float:
        return self.max_y - self.min_y

    @property
    def center(self) -> Vector2:
        return Vector2((self.min_x + self.max_x) / 2, (self.min_y + self.max_y) / 2)

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    def contains(self, p: Vector2) -> bool:
        return self.min_x <= p.x <= self.max_x and self.min_y <= p.y <= self.max_y

    def inset_by(self, d: float) -> Rect2:
        return Rect2(self.min_x + d, self.min_y + d, self.max_x - d, self.max_y - d)

    def intersection_over_union(self, other: Rect2) -> float:
        ix = max(0.0, min(self.max_x, other.max_x) - max(self.min_x, other.min_x))
        iy = max(0.0, min(self.max_y, other.max_y) - max(self.min_y, other.min_y))
        intersection = ix * iy
        union = self.area + other.area - intersection
        return intersection / union if union > 0 else 0.0

    def to_dict(self) -> JSONObject:
        return {"minX": self.min_x, "minY": self.min_y, "maxX": self.max_x, "maxY": self.max_y}

    @staticmethod
    def from_dict(data: object) -> Rect2:
        obj = read_object(data, "Rect2")
        return Rect2(
            read_float(obj, "minX"), read_float(obj, "minY"), read_float(obj, "maxX"), read_float(obj, "maxY")
        )
