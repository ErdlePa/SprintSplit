"""Finding the rows of marker cones on the track: cones a known distance apart (1 m) give the scale.

Cones are small blobs of any colour but the track's and the lines' white, also mixed within a row. They stand
on a lane line, so their bases lie on one straight line on the ground; neighbours are one spacing apart, or
two where a cone is hidden (by the athlete, say). Whatever stands in between is left out. The rows are looked
for well away from people, whose clothes are coloured too; cones close beside somebody are then added where
the row goes on (somebody standing by the camera takes up much of the picture). A second row, the
same spacing apart, each cone opposite one of the first, may stand on the lane's other line, nearer or
farther: between the rows lies the athlete's lane, which tells the perspective across the lanes.

A cone is told from the track by how far its colour lies off the ground's around it, not counting what is
only whiter: a lane line, blurred or not, is the track's colour mixed with white. Measured on an indoor
recording, yellow and blue cones lie 65–80 (of 255) off, green, orange and pink ones 30–47, the track 12.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from sprintsplit.core.geometry import Rect2, Vector2

CONE_SPACING = 1.0
"""Metres between neighbouring cones of a row."""

_COLOURED = 18.0
"""How far (of 255) a cone's colour lies at least off the ground's and what is whiter than it."""
_WHITE = (240.0, 235.0, 230.0)
"""The colour of the lane lines."""
_SAME_GROUND = 15.0
"""How far (as `_COLOURED`) the ground a cone of a row stands on may lie off that of the others (measured: up
to 8; lamps and windows behind the track 21 and more)."""
_GROUND_WINDOW = 0.085
"""Share of the picture's width along a row of pixels over which the usual colour is the ground's: a
track seen low and from afar is a few pixels high, so the rows above and below may be infield."""
_GROUND_WIDTH = 480
"""Pixels of the picture's width at which the ground's colour is looked at."""
_BAND = 16
"""Rows of the picture whose usual colour is looked for at a time."""
_LINE_WIDTH = 0.005
"""Share of the picture's width a lane line and its blur are high at most."""
_LINE_BRIGHTER = 10.0
"""How much brighter (of 255, in the darkest channel) a lane line is at least than the ground beside it."""
_AROUND = 0.01
"""Share of the picture's longer side of ground looked at around the strip the cones stand in."""
_SMALLEST = 6
"""Pixels of a cone at the least."""
_LARGEST = 0.002
"""Share of the picture a cone covers at most."""
_OFF_LINE = 0.5
"""How far a base may lie off the row, in cone heights."""
_STEP_TOLERANCE = 0.12
"""How much a gap may differ from a whole number of spacings. The perspective changes the spacing by a few
per cent from cone to cone; one further off (a cone of another row, a bottle) is none of the row, and
taken for one it bends the calibration."""
_CONE_SPACINGS = (2.0, 30.0)
"""Cone heights between neighbours: cones are 5-40 cm tall, and a row looks shorter seen along the track."""
_METRE = (0.42, 2.5)
"""How long a spacing shows, in heights of the athlete running beside it: 0.55-0.65 from the side, up to 1.5
for a lane near a low camera and a crouching start. It tells a metre from half a metre (more cones in between)
and from the slots of a starting block, 0.3 and less; the athlete's true height takes no part."""
_FEWEST = 3
_HIDDEN = (0.25, 0.75)
"""Shares of its height a cone shows whose foot is hidden (behind the white of a lane line)."""
_PERSON_PADDING = 0.1
"""Share of a person's longer side around their box where a spot may be their hand or shoe."""
_FEWEST_TO_CONTINUE = 4
"""Cones that tell how a row goes on: its spacing and how the perspective changes it, and one to spare."""
_PARALLEL = 0.15
"""How much (radians) the second row may turn against the first in the picture."""
_BESIDE = 5.0
"""Spacings a cone of the second row may show off the first at most: a lane width across looks narrower than a
metre along it from the side, wider seen along the track; but not that much wider."""
_TALLER = 1.7
"""How much taller than the first row's a cone of the second may look."""
_SPACINGS = (0.5, 2.0)
"""How much narrower and wider than the first the second row's spacing may show: a lane nearer or farther
makes it a quarter or so, small specks in the background many times narrower."""


@dataclass(frozen=True, slots=True)
class ConeRow:
    """Cone bases (pixels, y up) along the row, and where along it each stands, in spacings from the first."""

    bases: tuple[Vector2, ...]
    steps: tuple[int, ...]

    @property
    def top(self) -> float:
        """The highest base."""
        return max(b.y for b in self.bases)


@dataclass(frozen=True, slots=True)
class Strip:
    """The part of the picture the rows stand in: around the line the athlete's feet come down on."""

    level: float
    """Height (pixels, y up) of the line at the picture's left edge."""
    slope: float
    reach: float
    """Pixels above and below the line."""

    def holds(self, point: Vector2) -> bool:
        return abs(point.y - self.level - self.slope * point.x) <= self.reach

    def rows(self, height: int, width: int) -> slice:
        """The rows of a picture (first at the top) it lies in, with some ground around it."""
        ends = (self.level, self.level + self.slope * width)
        around = self.reach + _AROUND * max(height, width)
        first, last = height - max(ends) - around, height - min(ends) + around
        return slice(min(max(0, int(first)), height - 1), max(1, min(height, int(last) + 1)))


@dataclass(frozen=True, slots=True)
class _Blob:
    base: Vector2
    height: float
    ground: tuple[NDArray[np.float32], NDArray[np.float32]]
    """The colour of the ground behind it and before it: on the line at the track's edge, one is infield."""


def _off(colour: NDArray[np.float32], ground: NDArray[np.float32]) -> NDArray[np.float32]:
    """How far `colour` lies off the `ground`'s, not counting what is only whiter."""
    white = np.array(_WHITE, dtype=np.float32) - ground
    white /= np.maximum(np.linalg.norm(white, axis=-1, keepdims=True), 1e-6)
    apart = colour - ground
    apart = apart - (apart * white).sum(axis=-1, keepdims=True) * white
    return np.asarray(np.linalg.norm(apart, axis=-1), dtype=np.float32)


def _median(picture: NDArray[np.float32], size: tuple[int, int]) -> NDArray[np.float32]:
    """As `ndimage.median_filter`, but faster: NumPy finds the middle of many at once."""
    before = [n // 2 for n in size]
    padded = np.pad(picture, [(b, n - 1 - b) for b, n in zip(before, size, strict=True)], mode="symmetric")
    windows = np.lib.stride_tricks.sliding_window_view(padded, size)
    result = np.empty_like(picture)
    middle = size[0] * size[1] // 2
    for first in range(0, len(picture), _BAND):  # not all windows in memory at once
        band = windows[first : first + _BAND].reshape(-1, picture.shape[1], size[0] * size[1])
        result[first : first + _BAND] = np.partition(band, middle, axis=-1)[..., middle]
    return result


def _colour(image: NDArray[np.uint8]) -> NDArray[np.float32]:
    """How far each pixel's colour lies off the ground's around it, whiter or not."""
    width = image.shape[1]
    step = max(1, round(width / _GROUND_WIDTH))
    small = image[:, ::step].astype(np.float32)
    size = (3, max(3, round(_GROUND_WINDOW * small.shape[1])))
    usual = np.stack([_median(small[..., c], size) for c in range(3)], axis=-1)
    # Along a lane line the usual colour is the line's own: the ground's is the one beside it.
    beside = max(2, round(_LINE_WIDTH * width))
    rows = np.arange(len(usual))
    above, below = usual[np.maximum(rows - beside, 0)], usual[np.minimum(rows + beside, len(usual) - 1)]
    on_line = usual.min(axis=-1) - np.maximum(above.min(axis=-1), below.min(axis=-1)) > _LINE_BRIGHTER
    ground = np.where(on_line[..., None], above, usual)
    # Smoothed against the grain of the picture.
    seen = np.stack(
        [ndimage.gaussian_filter(image[..., c].astype(np.float32), 0.8) for c in range(3)], axis=-1
    )

    # A line is not quite the ground mixed with white: what looks like the line itself is no cone either.
    wide = (np.repeat(colour, step, axis=1)[:, :width] for colour in (ground, usual))
    return np.minimum(*(_off(seen, colour) for colour in wide))


def _ground(
    image: NDArray[np.uint8], base: Vector2, height: float
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """`_Blob.ground`: the usual colour along the picture half a cone above and below its base."""
    reach = _GROUND_WINDOW * image.shape[1] / 2
    columns = slice(max(0, int(base.x - reach)), int(base.x + reach) + 1)
    behind, before = (
        np.median(image[min(max(0, row), len(image) - 1), columns], axis=0).astype(np.float32)
        for row in (int(len(image) - base.y - height / 2 - 1), int(len(image) - base.y + height / 2 + 1))
    )
    return behind, before


def _same_ground(blob: _Blob, others: Sequence[_Blob]) -> bool:
    usual = [np.median([other.ground[side] for other in others], axis=0) for side in (0, 1)]
    return min(float(_off(own, other)) for own in blob.ground for other in usual) < _SAME_GROUND


def _blobs(
    image: NDArray[np.uint8], colour: NDArray[np.float32], people: Sequence[Rect2], padding: float
) -> list[_Blob]:
    """The spots of a cone's size and shape in `image`, whose `colour` is `_colour`'s; none in a person's
    box and `padding` (share of its longer side) around it."""
    mask = colour > _COLOURED
    height, width = mask.shape
    for box in people:  # shirts and shoes are coloured too
        pad = padding * max(box.width, box.height)
        above, below = max(0, int(height - box.max_y - pad)), max(0, int(height - box.min_y + pad) + 1)
        mask[above:below, max(0, int(box.min_x - pad)) : max(0, int(box.max_x + pad) + 1)] = False
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    result = []
    for index, found in enumerate(ndimage.find_objects(labels)):
        if found is None:
            continue
        # A bright cone's blur reaches farther than a pale one's: both end at half their strength.
        own = np.where(labels[found] == index + 1, colour[found], 0.0)
        # Several, where what is left of the line they stand on joins them.
        parts, _ = ndimage.label(own > max(_COLOURED, own.max() / 2), structure=np.ones((3, 3)))
        for number, inside in enumerate(ndimage.find_objects(parts)):
            rows, columns = (
                slice(whole.start + part.start, whole.start + part.stop)
                for whole, part in zip(found, inside, strict=True)
            )
            h, w = rows.stop - rows.start, columns.stop - columns.start
            area = int((parts[inside] == number + 1).sum())
            if _SMALLEST <= area <= _LARGEST * height * width and 0.5 <= h / w <= 3:
                base = Vector2((columns.start + columns.stop) / 2, height - rows.stop)
                result.append(_Blob(base, h, _ground(image, base, h)))
    return result


def _distance(blob: _Blob, a: Vector2, b: Vector2) -> float:
    dx, dy = b.x - a.x, b.y - a.y
    return abs(dx * (blob.base.y - a.y) - dy * (blob.base.x - a.x)) / max(math.hypot(dx, dy), 1e-9)


def _chain(row: list[_Blob], metre: tuple[float, float]) -> tuple[list[_Blob], list[int]]:
    """The cones along `row` (sorted) that stand one or two spacings from the one before, what is in between
    left out: the most, one hidden counted against them. A spacing lies within `metre` (pixels).

    Each gap is judged against the one before it, and against that one grown as it did: the perspective makes
    a row seen along the track wider from cone to cone.
    """
    along = [row[0].base.distance_to(b.base) for b in row]
    best: tuple[list[int], list[int]] = ([], [])
    for i, j in itertools.combinations(range(len(row)), 2):
        unit = along[j] - along[i]
        low, high = _CONE_SPACINGS
        if not low * row[i].height <= unit <= high * row[i].height or not metre[0] <= unit <= metre[1]:
            continue
        chain, steps, grown = [i, j], [0, 1], unit
        while True:
            # Of two alike the shorter one: a single cone beyond a gap is as likely something else.
            if _score(steps)[0] > _score(best[1])[0]:
                best = (chain[:], steps[:])
            following = [
                (n, off, k)
                for n in (1, 2)
                for k in range(chain[-1] + 1, len(row))
                if (off := min(abs((along[k] - along[chain[-1]]) / (n * u) - 1) for u in (unit, grown)))
                < _STEP_TOLERANCE
            ]
            if not following:
                break
            n, _, k = min(following)
            last, unit = unit, (along[k] - along[chain[-1]]) / n
            grown = unit * unit / last
            chain.append(k)
            steps.append(steps[-1] + n)
    return [row[k] for k in best[0]], best[1]


def _score(steps: Sequence[int]) -> tuple[int, int]:
    """The cones of a row less the hidden ones; of two alike, the longer row counts."""
    return (2 * len(steps) - 1 - (steps[-1] - steps[0]), len(steps)) if steps else (0, 0)


def cone_row(bases: Sequence[Vector2]) -> ConeRow:
    """Cones set by hand: ordered along the row from one end, each gap one spacing or a whole multiple of
    the narrowest gap beside it (a cone left out)."""
    if len(bases) < 2:
        return ConeRow(tuple(bases), tuple(range(len(bases))))
    one, two = max(itertools.combinations(bases, 2), key=lambda pair: pair[0].distance_to(pair[1]))
    dx, dy = two.x - one.x, two.y - one.y
    ordered = sorted(bases, key=lambda b: (b.x - one.x) * dx + (b.y - one.y) * dy)
    gaps = [max(a.distance_to(b), 1e-9) for a, b in itertools.pairwise(ordered)]
    steps = [0]
    for i, gap in enumerate(gaps):
        unit = min(gaps[max(0, i - 1) : i + 2])
        steps.append(steps[-1] + max(1, round(gap / unit)))
    return ConeRow(tuple(ordered), tuple(steps))


def find_cones(
    image: NDArray[np.uint8],
    people: Sequence[Rect2] = (),
    strip: Strip | None = None,
    athlete_height: float = 0.0,
    feet: Sequence[Rect2] = (),
) -> tuple[ConeRow | None, ConeRow | None]:
    """The longest row of cones in `image` (upright RGB, first row at the top) and the longest one beside it,
    on the other line of a lane; `None` without at least three in a row. `people` (boxes, y up) and all
    outside `strip` are left out. `athlete_height`: how tall the athlete mostly shows, pixels; 0 if not known.
    `feet`: where people's shoes may stick out of their boxes; no cone is looked for close beside them.
    """
    height, width = image.shape[:2]
    rows = slice(0, height) if strip is None else strip.rows(height, width)
    below = height - rows.stop  # what is cut off at the bottom
    colour = _colour(image[rows])

    def spots(boxes: Sequence[Rect2], padding: float = 0.0) -> list[_Blob]:
        cut = [dataclasses.replace(b, min_y=b.min_y - below, max_y=b.max_y - below) for b in boxes]
        found = [
            dataclasses.replace(b, base=Vector2(b.base.x, b.base.y + below))
            for b in _blobs(image[rows], colour, cut, padding)
        ]
        return found if strip is None else [b for b in found if strip.holds(b.base)]

    blobs = spots(people, _PERSON_PADDING)
    metre = (_METRE[0] * athlete_height, _METRE[1] * athlete_height) if athlete_height else (0.0, math.inf)
    first = _row(blobs, metre)
    if first is None:
        return None, None
    second = _beside(blobs, first, metre)
    if not people:
        return first, second
    # What a box cuts through shows its base in the wrong place: only what is the same without the boxes.
    whole = {blob.base for blob in spots(())}
    closer = [blob for blob in spots([*people, *feet]) if blob.base in whole]
    if second is None:
        return _continued(first, closer), None
    while True:
        longer = (
            _continued(first, [blob for blob in closer if blob.base not in second.bases]),
            _continued(second, [blob for blob in closer if blob.base not in first.bases]),
        )
        # One that fits both rows, seen almost at their height, may be of either.
        both = set(longer[0].bases) & set(longer[1].bases) - {*first.bases, *second.bases}
        if not both:
            return longer
        closer = [blob for blob in closer if blob.base not in both]


def cone_spots(
    image: NDArray[np.uint8], people: Sequence[Rect2], strip: Strip, athlete_height: float
) -> tuple[tuple[Vector2, ...], int]:
    """The bases (pixels, y up) of everything like a cone within `strip` of `image`, as `find_cones` looks for
    them away from `people`, and how many of them stand in the two longest rows. 0 without both."""
    height, width = image.shape[:2]
    rows = strip.rows(height, width)
    below, part = height - rows.stop, image[rows]
    boxes = [dataclasses.replace(b, min_y=b.min_y - below, max_y=b.max_y - below) for b in people]
    blobs = [
        dataclasses.replace(b, base=Vector2(b.base.x, b.base.y + below))
        for b in _blobs(part, _colour(part), boxes, _PERSON_PADDING)
    ]
    metre = (_METRE[0] * athlete_height, _METRE[1] * athlete_height)
    first = _row(blobs, metre)
    second = None if first is None else _beside(blobs, first, metre)
    count = 0 if first is None or second is None else len(first.bases) + len(second.bases)
    return tuple(b.base for b in blobs), count


def _continued(row: ConeRow, blobs: Sequence[_Blob]) -> ConeRow:
    """`row` with those of `blobs` that stand just where its next cone or one missing in between has to:
    close beside a person only their place, size and ground tell them from a shoe."""
    cones = [blob for blob in blobs if blob.base in row.bases]
    if len(row.bases) < _FEWEST_TO_CONTINUE or len(cones) < _FEWEST:
        return row
    size = float(np.median([blob.height for blob in cones]))
    like = [
        blob
        for blob in blobs
        if _HIDDEN[1] < blob.height / size < 1 / _HIDDEN[1] and _same_ground(blob, cones)
    ]
    standing = dict(zip(row.steps, row.bases, strict=True))
    while True:
        a, b = standing[min(standing)], standing[max(standing)]
        length = a.distance_to(b)
        steps = np.array(sorted(standing), dtype=float)
        along = np.array(
            [
                ((p.x - a.x) * (b.x - a.x) + (p.y - a.y) * (b.y - a.y)) / length
                for p in (standing[int(step)] for step in steps)
            ]
        )
        # Even steps on the ground show at (p + q * step) / (1 + r * step).
        p, q, r = np.linalg.lstsq(
            np.column_stack([np.ones_like(steps), steps, -along * steps]), along, rcond=None
        )[0]
        free = {step + n for step in standing for n in (-1, 1)} - set(standing)
        fitting = []
        for step in free:
            share = float((p + q * step) / (1 + r * step) / length)
            place = Vector2(a.x + share * (b.x - a.x), a.y + share * (b.y - a.y))
            fitting += [
                (off, step, c.base) for c in like if (off := place.distance_to(c.base)) < _OFF_LINE * size
            ]
        if not fitting:
            break
        _, step, base = min(fitting, key=lambda fit: fit[0])
        standing[step] = base
    start = min(standing)
    return ConeRow(
        tuple(standing[step] for step in sorted(standing)), tuple(step - start for step in sorted(standing))
    )


def _beside(blobs: list[_Blob], first: ConeRow, metre: tuple[float, float]) -> ConeRow | None:
    """The row of cones about along the `first` and off it, nearer than `_BESIDE` spacings. The longest such
    row, of two as long the one nearer the first."""
    a, b = first.bases[0], first.bases[-1]
    along = math.atan2(b.y - a.y, b.x - a.x)
    spacing = a.distance_to(b) / max(first.steps[-1] - first.steps[0], 1)

    def beside(one: Vector2, two: Vector2) -> bool:
        turn = (math.atan2(two.y - one.y, two.x - one.x) - along + math.pi / 2) % math.pi - math.pi / 2
        return abs(turn) < _PARALLEL

    cones = [blob for blob in blobs if blob.base in first.bases]
    size = float(np.median([blob.height for blob in cones]))
    near = [
        blob
        for blob in blobs
        if 3 < _distance(blob, a, b) < _BESIDE * spacing  # not its own line
        and _HIDDEN[0] < blob.height / size < _TALLER
        and _same_ground(blob, cones)
    ]
    low, high = _SPACINGS
    return _row(
        near, metre, beside, lambda blob: _distance(blob, a, b), True, (low * spacing, high * spacing)
    )


def _top(blob: _Blob) -> _Blob:
    return dataclasses.replace(blob, base=Vector2(blob.base.x, blob.base.y + blob.height))


def _in_row(blob: _Blob, one: _Blob, two: _Blob, hidden_feet: bool) -> bool:
    size = (one.height + two.height) / 2
    share = blob.height / size
    if _distance(blob, one.base, two.base) < _OFF_LINE * size and 0.5 < share < 2:
        return True
    low, high = _HIDDEN
    return (
        hidden_feet
        and low < share < high
        and _distance(_top(blob), _top(one).base, _top(two).base) < _OFF_LINE * size
    )


def _row(
    blobs: list[_Blob],
    metre: tuple[float, float],
    accept: Callable[[Vector2, Vector2], bool] = lambda one, two: True,
    away: Callable[[_Blob], float] = lambda blob: 0.0,
    hidden_feet: bool = False,
    spacing: tuple[float, float] = (0.0, math.inf),
) -> ConeRow | None:
    """The longest row of `blobs` on the same ground through two that `accept`, with a spacing (pixels) within
    `metre` from cone to cone and within `spacing` over all; of two as long, the one less far `away`. With
    `hidden_feet`, a cone much shorter than the others belongs to it by its top and gets its base from
    them."""
    if len(blobs) < _FEWEST:
        return None
    best: tuple[list[_Blob], list[int]] = ([], [])
    tried: set[frozenset[int]] = set()
    heights = np.array([b.height for b in blobs])
    places = np.array([[b.base.x, b.base.y] for b in blobs])
    for one, two in itertools.combinations(blobs, 2):
        if not accept(one.base, two.base):
            continue
        # Most lines hold too few: looked at all at once, by their bases or tops.
        dx, dy = two.base.x - one.base.x, two.base.y - one.base.y
        size, length = (one.height + two.height) / 2, max(math.hypot(dx, dy), 1e-9)
        off = (dx * (places[:, 1] - one.base.y) - dy * (places[:, 0] - one.base.x)) / length
        near = np.abs(off) < _OFF_LINE * size
        if hidden_feet:
            near |= np.abs(off + heights - size) < 2 * _OFF_LINE * size
        if near.sum() < _FEWEST:
            continue
        on = [blobs[k] for k in np.flatnonzero(near) if _in_row(blobs[k], one, two, hidden_feet)]
        if len(on) < max(_FEWEST, _score(best[1])[0]) or (key := frozenset(map(id, on))) in tried:
            continue
        tried.add(key)
        on.sort(key=lambda b: b.base.x * dx + b.base.y * dy)
        chain = _chain(on, metre)
        while stray := {id(blob) for blob in chain[0] if not _same_ground(blob, chain[0])}:
            on = [blob for blob in on if id(blob) not in stray]
            chain = _chain(on, metre) if on else ([], [])
        if len(chain[0]) > 1:
            ends, count = (chain[0][0].base, chain[0][-1].base), chain[1][-1] - chain[1][0]
            if not spacing[0] <= ends[0].distance_to(ends[1]) / count <= spacing[1]:
                continue
        if _score(chain[1]) > _score(best[1]) or (
            _score(chain[1]) == _score(best[1]) and sum(map(away, chain[0])) < sum(map(away, best[0]))
        ):
            best = chain
    cones, steps = best
    if len(cones) < _FEWEST:
        return None
    whole = float(np.median([c.height for c in cones]))
    return ConeRow(
        tuple(
            Vector2(c.base.x, c.base.y + c.height - whole)
            if hidden_feet and c.height < _HIDDEN[1] * whole
            else c.base
            for c in cones
        ),
        tuple(steps),
    )
