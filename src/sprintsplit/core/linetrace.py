"""Following the track's white lines through the picture, from a rough idea of where each runs.

A camera fitted roughly (to the cones and the lines found beside them) tells about where the lane lines
show. Each is looked for there as a narrow bright ridge and followed both ways as far as it can be seen, past
people and cones standing on it. Lines across the lanes are followed the same way, from a piece found.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from sprintsplit.core.geometry import Rect2, Vector2
from sprintsplit.core.lines import ImageLine

type Matrix = NDArray[np.float64]

_STEP = 4.0
"""Pixels between the places a line is looked for along it."""
_RIDGE = 18.0
"""How much brighter (of 255, in the darkest channel) a line is at least than the ground beside it."""
_FAINT_RIDGE = 9.0
"""The same for a lane line, whose place is known from the cones: far off, in poor light, it is faint."""
_WIDEST = 7
"""Pixels from a line's middle to the ground beside it."""
_ON = 2.0
"""Pixels a ridge may lie off the line followed."""
_GAP = 260.0
"""Pixels a line is followed on without seeing it (someone stands on it) before it has ended."""
_SHORTEST = 0.05
"""Share of the picture's longer side a line has to be seen along."""


@dataclass(frozen=True, slots=True)
class Ridges:
    """Where `image` (upright RGB, first row at the top) is brighter than its surroundings."""

    white: NDArray[np.float32]
    height: int
    width: int
    least: float = _RIDGE
    """How much brighter a ridge is at least."""

    @staticmethod
    def of(image: NDArray[np.uint8]) -> Ridges:
        white = ndimage.gaussian_filter(image.min(axis=2).astype(np.float32), 0.8)
        return Ridges(white, image.shape[0], image.shape[1])

    def across(self, points: Matrix, normal: Matrix, reach: int) -> tuple[Matrix, Matrix]:
        """For each of `points` (n, 2; y up) the offset along `normal` (one for all, or (n, 1, 2)) of the
        strongest ridge within `reach` pixels, and its strength (0 where there is none or outside the
        picture)."""
        offsets = np.arange(-reach - _WIDEST, reach + _WIDEST + 1, dtype=np.float64)
        at = points[:, None, :] + offsets[None, :, None] * normal
        values = ndimage.map_coordinates(
            self.white, [self.height - 1 - at[..., 1], at[..., 0]], order=1, mode="nearest"
        )
        inner = values[:, _WIDEST:-_WIDEST]
        # A line has darker ground on at least one side (the other may be the infield) and is no edge.
        before, after = values[:, : -2 * _WIDEST], values[:, 2 * _WIDEST :]
        strength = np.minimum(inner - np.minimum(before, after), 2 * (inner - np.maximum(before, after)) + 30)
        inside = (
            (points[:, 0] >= 0)
            & (points[:, 0] < self.width)
            & (points[:, 1] >= 0)
            & (points[:, 1] < self.height)
        )
        best = strength.argmax(axis=1)
        rows = np.arange(len(points))
        found = strength[rows, best]
        offset = best.astype(np.float64) - reach
        inward = (best > 0) & (best < strength.shape[1] - 1)
        left = strength[rows, np.maximum(best - 1, 0)]
        right = strength[rows, np.minimum(best + 1, strength.shape[1] - 1)]
        curve = left - 2 * found + right
        refine = inward & (curve < 0)
        offset[refine] += 0.5 * (left - right)[refine] / curve[refine]
        return offset, np.where(inside & inward & (found >= self.least), found, 0.0)


def _fitted(points: Matrix) -> tuple[Matrix, Matrix]:
    centre = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centre)
    return centre, vt[0]


def _seed(ridges: Ridges, start: Matrix, end: Matrix, reach: int) -> Matrix | None:
    """The ridge points of the straight line best supported within `reach` pixels of the one from `start` to
    `end`, turned a little or not."""
    direction = (end - start) / np.linalg.norm(end - start)
    normal = np.array([-direction[1], direction[0]])
    count = int(np.linalg.norm(end - start) / _STEP) + 1
    along = np.linspace(0.0, 1.0, count)
    base = start + along[:, None] * (end - start)
    length = float(np.linalg.norm(end - start))
    turns = [
        (first, last)
        for first in range(-reach, reach + 1, 2)
        for last in range(-reach, reach + 1, 2)
        if abs(first - last) <= max(8, 0.06 * length)
    ]
    if not turns:
        return None
    # All lines tried at once: one look into the picture instead of one per line.
    shifts = np.array([first + along * (last - first) for first, last in turns])
    points = base[None] + shifts[..., None] * normal
    offsets, strengths = ridges.across(points.reshape(-1, 2), normal, 3)
    best: tuple[float, Matrix] | None = None
    for (first, last), tried, offset, strength in zip(
        turns, points, offsets.reshape(len(turns), -1), strengths.reshape(len(turns), -1), strict=True
    ):
        seen = strength > 0
        score = float(seen.sum()) - 0.03 * (abs(first) + abs(last))
        if seen.sum() >= 8 and (best is None or score > best[0]):
            best = (score, (tried + offset[:, None] * normal)[seen])
    return None if best is None else best[1]


def follow(
    ridges: Ridges,
    start: Vector2,
    end: Vector2,
    reach: int,
    keep: Callable[[Vector2], bool] = lambda point: True,
) -> ImageLine | None:
    """The line seen about from `start` to `end` (within `reach` pixels), followed both ways as far as it
    shows and `keep` holds; `None` if there is none."""
    points = _seed(ridges, np.array([start.x, start.y]), np.array([end.x, end.y]), reach)
    if points is None:
        return None
    for _ in range(2):
        centre, direction = _fitted(points)
        normal = np.array([-direction[1], direction[0]])
        points = points[np.abs((points - centre) @ normal) < _ON]
        if len(points) < 8:
            return None
    for sign in (1.0, -1.0):
        centre, direction = _fitted(points)
        direction = direction * sign
        normal = np.array([-direction[1], direction[0]])
        t = float(((points - centre) @ direction).max())
        unseen = 0.0
        while unseen < _GAP:
            t += _STEP
            # Predicted from the stretch seen last: a lens bends long lines a little.
            recent = points[((points - centre) @ direction) > t - unseen - 500]
            local, way = _fitted(recent) if len(recent) >= 8 else (centre, direction)
            way = way if way @ direction > 0 else -way
            side = np.array([-way[1], way[0]])
            guess = local + way * float((centre + t * direction - local) @ way)
            if not (-50 <= guess[0] <= ridges.width + 50 and -50 <= guess[1] <= ridges.height + 50):
                break
            if not keep(Vector2(float(guess[0]), float(guess[1]))):
                break
            offset, strength = ridges.across(guess[None], side, 3)
            if strength[0] > 0 and abs(offset[0]) <= _ON + 0.01 * unseen:
                points = np.vstack([points, guess + offset[0] * side])
                unseen = 0.0
            else:
                unseen += _STEP
    centre, direction = _fitted(points)
    if direction[0] < 0:
        direction = -direction
    along = np.asarray((points - centre) @ direction)
    first, last = centre + along.min() * direction, centre + along.max() * direction
    if float(np.ptp(along)) < _SHORTEST * max(ridges.width, ridges.height):
        return None
    if len(points) < 0.35 * np.ptp(along) / _STEP:  # too much of it unseen
        return None
    return ImageLine(Vector2(float(first[0]), float(first[1])), Vector2(float(last[0]), float(last[1])))


def apart(line: ImageLine, other: ImageLine) -> float:
    """Pixels between the two lines at the middle of `line`."""
    h = other.homogeneous()
    return abs(float(h @ [line.middle.x, line.middle.y, 1.0])) / max(math.hypot(h[0], h[1]), 1e-12)


@dataclass(frozen=True, slots=True)
class TrackLines:
    lanes: tuple[ImageLine, ...]
    bow: float | None = None
    """How far the lens bends the lane lines: pixels their course rises from the picture's middle to its left
    and right edges against a straight line; `None` if it cannot be told."""


_BOW_REACH = 0.003
"""Share of the picture's width a lane line is looked for beside the straight one fitted to it."""
_BOW_SEEN = 0.5
"""Share of the places along a lane line at which it has to show to tell its bow."""
_LARGEST_BOW = 0.005
"""Share of the picture's width; phones' video showed 0.001-0.003."""


def _bow(ridges: Ridges, lines: list[ImageLine]) -> float | None:
    """`TrackLines.bow`, the middle one of the `lines` that show nearly from edge to edge."""
    half, bows = ridges.width / 2, []
    for line in lines:
        start, end = (np.array([p.x, p.y]) for p in (line.start, line.end))
        if end[0] - start[0] < 0.8 * ridges.width:
            continue
        points = np.linspace(start, end, int((end[0] - start[0]) / _STEP))
        normal = np.array([start[1] - end[1], end[0] - start[0]]) / np.linalg.norm(end - start)
        offset, strength = ridges.across(points, normal, max(4, round(_BOW_REACH * ridges.width)))
        seen = strength > 0
        u = points[:, 0] / half - 1
        for _ in range(5):  # without the places where someone's shoes or a cone were taken for the line
            if seen.sum() < _BOW_SEEN * len(points):
                break
            curve = np.polyfit(u[seen], offset[seen], 2)
            off = np.abs(offset - np.polyval(curve, u))
            seen &= off <= max(0.5, 4 * float(np.median(off[seen])))
        else:
            bows.append(float(curve[0]))
    if len(bows) < 2 or abs(np.median(bows)) > _LARGEST_BOW * ridges.width:
        return None
    return float(np.median(bows))


_BEYOND = 1
"""Lanes followed on either side of the athlete's. Farther ones are left out."""
_ALONG = 25.0
"""Metres along the track either way of the cones that are looked at."""
_SLANT = math.radians(15)
"""How far off a right angle a line across may seem to the rough camera."""
_SPACING = 0.03
"""Metres along the track between the places lines across are looked for at."""
_SUPPORT = 0.6
"""Share of the places along a line across at which it has to show."""
_SHOWS = 0.45
"""The same for the line followed, straight and beside the people (measured: start lines with hands and cones
on them 0.5-0.7, others 0.8-1.0; rows of slots in starting blocks 0.3-0.35)."""
_FROM_LANES = 4.0
"""Pixels within which a ridge belongs to a lane line followed already."""


type Project = Callable[[float, float], Vector2 | None]
"""Where a rough camera shows a point of the ground: x along and y across the lanes from the cones' line,
metres; `None` behind it."""


def track_lines(
    ridges: Ridges,
    project: Project,
    lane_width: float,
    lanes: tuple[int, int],
    known: tuple[float, float] = (-_ALONG, _ALONG),
) -> TrackLines:
    """The lane lines around the `lanes` (first and last, counted from the cones' line). Each is first looked
    for over the metres along the track `known` well (between the cones), then followed: a lens bends long
    lines."""
    faint = dataclasses.replace(ridges, least=_FAINT_RIDGE)
    first, last = lanes
    lane_lines: list[ImageLine] = []
    for k in range(first - _BEYOND, last + _BEYOND + 2):
        seen = [
            p
            for x in np.arange(*known, 0.25)
            if (p := project(float(x), k * lane_width)) is not None
            and 0 <= p.x < ridges.width
            and 0 <= p.y < ridges.height
        ]
        if len(seen) < 2:
            continue
        # Not as far as the next lane line, straight across the line in the picture: seen from afar and low,
        # the lines lie a few pixels apart.
        beside = [p for side in (-0.5, 0.5) if (p := project(0.0, (k + side) * lane_width)) is not None]
        shown = ImageLine(seen[0], seen[-1])
        half = min((apart(ImageLine(p, p + shown.end - shown.start), shown) for p in beside), default=8.0)
        reach = int(min(20, max(4, 0.7 * half)))
        line = follow(faint, seen[0], seen[-1], reach)
        if line is not None and all(apart(line, other) > _FROM_LANES for other in lane_lines):
            lane_lines.append(line)
    return TrackLines(tuple(lane_lines), _bow(faint, lane_lines))


def _run(seen: NDArray[np.bool_]) -> tuple[int, int, float]:
    """The longest stretch of places along a line that is seen at nearly all of them (first, end, and how
    much of it)."""
    weight = np.where(seen, 1.0, -(1 / (1 - _SUPPORT) - 1))
    total = np.concatenate([[0.0], np.cumsum(weight)])
    lowest = np.minimum.accumulate(total)
    end = int(np.argmax(total - lowest))
    first = int(np.argmin(total[: end + 1]))
    return first, end, float(seen[first:end].mean()) if end > first else 0.0


def lines_across(
    ridges: Ridges,
    project: Project,
    lane_width: float,
    lanes: tuple[int, int],
    lane_lines: Sequence[ImageLine],
    people: Sequence[Rect2] = (),
) -> tuple[ImageLine, ...]:
    """The lines across the `lanes` (as for `track_lines`), about at a right angle to the `lane_lines`. What
    shows in the boxes of `people` (y up) tells nothing: legs are long and straight too."""
    low, high = lanes[0] - 1, lanes[1] + 2
    per_lane = 24
    ys = np.linspace(low * lane_width, high * lane_width, per_lane * (high - low))
    taken = [line.homogeneous() / np.linalg.norm(line.homogeneous()[:2]) for line in lane_lines]

    def open_ground(at: Matrix) -> NDArray[np.bool_]:
        """Which of the places lie in the picture, off the lane lines and beside the people."""
        x, y = at[..., 0], at[..., 1]
        free = (x >= 0) & (x < ridges.width) & (y >= 0) & (y < ridges.height)
        for h in taken:
            free &= np.abs(at @ h[:2] + h[2]) > _FROM_LANES
        for box in people:
            free &= (x < box.min_x) | (x > box.max_x) | (y < box.min_y) | (y > box.max_y)
        return np.asarray(free)

    candidates: list[tuple[int, float, ImageLine]] = []
    slants = np.linspace(-_SLANT, _SLANT, 13)
    centre = ys.mean()
    u = np.linspace(0.0, 1.0, len(ys))
    for x in np.arange(-_ALONG, _ALONG, _SPACING):
        middle, following = (project(float(place), float(centre)) for place in (x, x + _SPACING))
        if middle is None or following is None or not (-0.3 * ridges.width <= middle.x < 1.3 * ridges.width):
            continue
        m = np.array([middle.x, middle.y])
        pieces: list[tuple[Matrix, Matrix, float]] = []
        for slant in slants:
            ends = [project(float(x + (y - centre) * math.tan(slant)), float(y)) for y in (ys[0], ys[-1])]
            if ends[0] is None or ends[1] is None:
                continue
            # The places evenly in the world show unevenly in the picture: as far along as their depth says.
            a, b = (np.array([p.x, p.y]) for p in (ends[0], ends[1]))
            half = float(np.linalg.norm(m - a) / max(np.linalg.norm(b - a), 1e-9))
            pieces.append((a, b, (1 - half) / max(half, 1e-9)))
        if not pieces:
            continue
        # All slants at once: one at a time, the many people of a start take most of the calibration's time.
        starts, stops = (np.array([piece[k] for piece in pieces]) for k in (0, 1))
        share = u / (u + (1 - u) * np.array([bend for _, _, bend in pieces])[:, None])
        places = starts[:, None] + share[..., None] * (stops - starts)[:, None]
        tried: list[tuple[Matrix, NDArray[np.bool_], Matrix]] = []
        for (a, b, _), at, free in zip(pieces, places, open_ground(places), strict=True):
            if free.sum() < per_lane:
                continue
            direction = (b - a) / np.linalg.norm(b - a)
            tried.append((at, free, np.array([-direction[1], direction[0]])))
        if not tried:
            continue
        # Wide enough that no line falls between two places, which near the camera show pixels apart.
        gap = max(abs(float(normal @ (following.x - m[0], following.y - m[1]))) for _, _, normal in tried)
        # One look into the picture for all of them instead of one each.
        counts = [int(free.sum()) for _, free, _ in tried]
        _, strengths = ridges.across(
            np.concatenate([at[free] for at, free, _ in tried]),
            np.repeat(np.array([normal for _, _, normal in tried]), counts, axis=0)[:, None],
            2 + math.ceil(gap / 2),
        )
        for (at, free, _), strength in zip(tried, np.split(strengths, np.cumsum(counts)[:-1]), strict=True):
            first, end, support = _run(strength > 0)
            where = np.flatnonzero(free)[first:end]
            if support < _SUPPORT or len(where) < 1.2 * per_lane or where[-1] - where[0] < 1.5 * per_lane:
                continue
            one, two = at[where[0]], at[where[-1]]
            if np.linalg.norm(two - one) < 40:
                continue
            piece = ImageLine(Vector2(float(one[0]), float(one[1])), Vector2(float(two[0]), float(two[1])))
            candidates.append((len(where), float(x), piece))
    found: list[tuple[float, ImageLine]] = []
    for _, x, piece in sorted(candidates, key=lambda c: -c[0]):
        if any(abs(x - other) < 0.6 for other, _ in found) or len(found) >= 4:
            continue
        line = follow(ridges, piece.start, piece.end, 4, _within(piece, 0.15 * piece.length))
        if line is None:
            continue
        # Looked for that widely, a few bright spots pass for a line: it has to show where it lies.
        one, two = (np.array([p.x, p.y]) for p in (line.start, line.end))
        places = np.linspace(one, two, int(line.length / _STEP) + 1)
        places = places[open_ground(places)]
        normal = np.array([one[1] - two[1], two[0] - one[0]]) / line.length
        if len(places) and (ridges.across(places, normal, 2)[1] > 0).mean() >= _SHOWS:
            found.append((x, line))
    return tuple(line for _, line in found)


def _within(line: ImageLine, margin: float) -> Callable[[Vector2], bool]:
    """Not farther than `margin` pixels beyond the ends of `line`: a line across ends with the track."""
    direction = line.end - line.start
    length = line.length

    def keep(point: Vector2) -> bool:
        offset = point - line.start
        t = (offset.x * direction.x + offset.y * direction.y) / length
        return -margin <= t <= length + margin

    return keep
