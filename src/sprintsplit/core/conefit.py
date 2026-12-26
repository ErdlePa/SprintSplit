"""The camera from a row of cones on a lane line and the lane lines beside it.

The cones stand on a lane line, `CONE_SPACING` apart: they tell where that line is and the scale along it.
The other lane lines lie whole lane widths from it; how far apart they look tells the camera's height and
tilt. A second row on the next lane line tells that as well, without lines: between the rows lies
one lane, the athlete's, and each cone stands opposite one of the other row, so each pair is a line at a
right angle to the lanes. The athlete's height takes no part: a camera fitted to it could not be checked
against it.

World coordinates: x along the row from the first cone, y across it (away from the camera), z up; metres.

shortcut: a curved lane is not modelled; the cones are taken from one frame (the calibration's).
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import optimize

from sprintsplit.core.calibration import Calibration, CalibrationSource
from sprintsplit.core.cones import CONE_SPACING, ConeRow
from sprintsplit.core.errors import UNSOLVABLE, InvalidDataError
from sprintsplit.core.focal import FOCAL_SPREAD, focal_guess
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.lanes import LINE_PIXELS
from sprintsplit.core.lines import ImageLine
from sprintsplit.core.model import PoseSequence
from sprintsplit.core.perspective import GROUND_SHARE, turns
from sprintsplit.core.posecues import lowest_foot

logger = logging.getLogger(__name__)

type Matrix = NDArray[np.float64]

_CONE_PIXELS = 2.0
"""How far off its true place a cone's base may be found, in pixels."""
_MATCH_PIXELS = 12.0
"""How far a line found may lie off a lane line and still count as it."""
_LANES = 6
"""Lane lines looked for on either side of the row."""
_PARALLEL = math.radians(25)
"""How much a lane line may turn against the row in the picture."""
_SCREENING = 1e-3
"""Tolerance of the rough fits that choose the starts fitted exactly."""
_FINALISTS = 3
"""Starts fitted exactly: the best of the rough fits."""
_WIDER = 2.2
"""A gap this much wider than the one before it may span more than one lane."""
_CHOICES = 9
"""Ways of counting the lines tried at most."""
_SAME_LINE = 4.0
"""Pixels apart across the row within which lines found are pieces of one."""
_STRIP = 8
"""Pixels of green in a row that part two tracks."""
_BESIDE = 6.0
"""Pixels beside a line at which the track is looked for."""
_GREEN_SHARE, _BLUE_SHARE = 0.72, 0.65
"""The track's green and blue as shares of its red at most (measured about 0.63 and 0.5; the wood of a
bench is about 0.8)."""
_OPPOSITE = 0.2
"""Metres the second row's cones may seem off the first's along the lane, to the camera fitted without knowing
better, and still be taken to stand opposite them."""
_MISSING = 4 * (math.sqrt(1 + (_MATCH_PIXELS / LINE_PIXELS) ** 2) - 1)
"""What a line that fits no lane line costs: as much as one at the limit."""


@dataclass(frozen=True, slots=True)
class ConeFit:
    calibration: Calibration | None
    lines: tuple[tuple[ImageLine, int], ...] = ()
    """The lane lines used and how many lanes from the row each lies."""


@dataclass(frozen=True, slots=True)
class _Lens:
    focal: float
    centre: Vector2
    rotation: Matrix
    """Rows: the camera's right, up and ahead in world coordinates."""
    position: Matrix

    def project(self, point: Matrix) -> Matrix:
        local = self.rotation @ (point - self.position)
        return np.array(
            [
                self.focal * local[0] + self.centre.x * local[2],
                self.focal * local[1] + self.centre.y * local[2],
                local[2],
            ]
        )

    def line(self, y: float) -> Matrix:
        """The picture of the ground line across `y`, along x, normalised to give pixels."""
        x = float(self.position[0])
        line = np.cross(self.project(np.array([x, y, 0.0])), self.project(np.array([x + 10.0, y, 0.0])))
        return np.asarray(line / max(float(np.linalg.norm(line[:2])), 1e-12))

    def ray(self, point: Vector2) -> Matrix:
        local = np.array(
            [(point.x - self.centre.x) / self.focal, (point.y - self.centre.y) / self.focal, 1.0]
        )
        return np.asarray(self.rotation.T @ local)

    def ground(self, point: Vector2) -> Vector2 | None:
        ray = self.ray(point)
        if ray[2] >= 0:
            return None
        s = -self.position[2] / ray[2]
        return Vector2(float(self.position[0] + s * ray[0]), float(self.position[1] + s * ray[1]))


def _looking(yaw: float, pitch: float) -> Matrix:
    ahead = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), -math.sin(pitch)])
    right = np.cross(ahead, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    return np.array([right, np.cross(right, ahead), ahead])


@dataclass(frozen=True, slots=True)
class _Problem:
    row: ConeRow
    lines: tuple[ImageLine, ...]
    lane_width: float
    centre: Vector2
    typical: float
    focal_spread: float = FOCAL_SPREAD
    """How far (log) the focal length may lie off `typical`."""
    second: ConeRow | None = None
    """A row a lane width beside the first, counted the same way."""
    second_side: int = 1
    """Beyond the row (1) or nearer the camera (-1)."""
    second_start: float | None = None
    """Where along the row the second row's first cone stands, metres, once known."""
    across: tuple[ImageLine, ...] = ()
    """Lines at a right angle to the lane lines, each wherever along them it lies."""
    # Fixed arrays the residuals use thousands of times.
    _cones: Matrix = dataclasses.field(init=False, repr=False, compare=False)
    _bases: Matrix = dataclasses.field(init=False, repr=False, compare=False)
    _second_bases: Matrix = dataclasses.field(init=False, repr=False, compare=False)
    _second_steps: Matrix = dataclasses.field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        steps = np.array(self.row.steps) * CONE_SPACING
        object.__setattr__(self, "_cones", np.column_stack([steps, np.zeros((len(steps), 2))]))
        object.__setattr__(self, "_bases", _points(self.row.bases))
        second = self.second.bases if self.second is not None else ()
        object.__setattr__(self, "_second_bases", _points(second))
        second_steps = self.second.steps if self.second is not None else ()
        object.__setattr__(self, "_second_steps", np.array(second_steps, dtype=float) * CONE_SPACING)

    def lines_of(self, matched: Sequence[tuple[ImageLine, int]]) -> tuple[Matrix, Matrix]:
        """For `residuals`: where across the lane lines of `matched` lie (metres) and the ends of their lines
        found (homogeneous pixels)."""
        ys = np.array([lanes * self.lane_width for _, lanes in matched])
        ends = np.array([[[q.x, q.y, 1.0] for q in (line.start, line.end)] for line, _ in matched])
        return ys, ends

    def lens(self, start: _Lens, p: Matrix) -> _Lens:
        """`p`: log of the focal length's change, the turn, the shift along the ground and log of the
        height's change."""
        focal, rotation, position = self.lenses(start, p[None])
        return _Lens(float(focal[0]), self.centre, rotation[0], position[0])

    def lenses(self, start: _Lens, p: Matrix) -> tuple[Matrix, Matrix, Matrix]:
        """Focal lengths, rotations and positions of the cameras `lens(start, q)` for every row `q` of `p`."""
        x, y, z = start.position
        position = np.column_stack([x + p[:, 4], y + p[:, 5], z * np.exp(p[:, 6])])
        return start.focal * np.exp(p[:, 0]), turns(p[:, 1:4]) @ start.rotation, position

    def residuals(
        self,
        lens: _Lens,
        matched: Sequence[tuple[ImageLine, int]],
        lines: tuple[Matrix, Matrix] | None = None,
    ) -> list[float]:
        """`lines`: `lines_of(matched)`, if known already."""
        cameras = (np.array([lens.focal]), lens.rotation[None], lens.position[None])
        return list(self.all_residuals(cameras, matched, lines)[0].tolist())

    def all_residuals(
        self,
        cameras: tuple[Matrix, Matrix, Matrix],
        matched: Sequence[tuple[ImageLine, int]],
        lines: tuple[Matrix, Matrix] | None = None,
    ) -> Matrix:
        """`residuals` of several cameras at once (focal lengths, rotations, positions as from `lenses`),
        one row each: least squares asks for one per parameter at every step."""
        focal, rotation, position = cameras
        count = len(focal)
        intrinsic = np.zeros((count, 3, 3))
        intrinsic[:, 0, 0] = intrinsic[:, 1, 1] = focal
        intrinsic[:, 0, 2], intrinsic[:, 1, 2], intrinsic[:, 2, 2] = self.centre.x, self.centre.y, 1.0
        k = intrinsic @ rotation
        seen = (self._cones[None] - position[:, None]) @ k.transpose(0, 2, 1)
        ahead = seen[..., 2] > 1e-9
        depth = np.where(ahead, seen[..., 2], 1.0)
        off = np.where(
            ahead[..., None], (seen[..., :2] / depth[..., None] - self._bases) / _CONE_PIXELS, 20.0
        )
        parts = [
            (np.log(focal / self.typical) / self.focal_spread)[:, None],
            rotation[:, 0, 2:3] / math.sin(math.radians(10)),
            off.reshape(count, -1),
            self._second_off(cameras, k),
        ]
        if self.across:
            lenses = [
                _Lens(float(f), self.centre, r, q) for f, r, q in zip(focal, rotation, position, strict=True)
            ]
            parts.append(
                np.array([[o for line in self.across for o in _across_off(c, line)] for c in lenses])
            )
        if matched:
            ys, ends = self.lines_of(matched) if lines is None else lines
            points = np.zeros((count, len(ys), 3))
            points[..., 0], points[..., 1] = position[:, :1], ys
            near = (points - position[:, None]) @ k.transpose(0, 2, 1)
            points[..., 0] += 10
            far = (points - position[:, None]) @ k.transpose(0, 2, 1)
            images = _cross(near, far)
            images /= np.maximum(np.sqrt(images[..., 0] ** 2 + images[..., 1] ** 2), 1e-12)[..., None]
            parts.append((np.einsum("mlj,lej->mle", images, ends) / LINE_PIXELS).reshape(count, -1))
        return np.concatenate(parts, axis=1)

    def second_along(self, lens: _Lens) -> float | None:
        """Where along the row the second row's first cone stands as `lens` sees it, metres."""
        along = self._second_along((np.array([lens.focal]), lens.rotation[None], lens.position[None]))
        return None if along is None or np.isnan(along[0]) else float(along[0])

    def _second_along(self, cameras: tuple[Matrix, Matrix, Matrix]) -> Matrix | None:
        """`second_along` of several cameras; NaN where a camera does not see the row on the ground."""
        if self.second is None:
            return None
        focal, rotation, position = cameras
        local = np.ones((len(focal), len(self._second_bases), 3))
        local[..., :2] = (self._second_bases - [self.centre.x, self.centre.y]) / focal[:, None, None]
        rays = local @ rotation  # each the rotation's transpose times the local ray
        with np.errstate(invalid="ignore", divide="ignore"):  # rays along the ground: not seen on it
            xs = position[:, :1] + -position[:, 2:] / rays[..., 2] * rays[..., 0]
        return np.where((rays[..., 2] < 0).all(axis=1), np.mean(xs - self._second_steps, axis=1), np.nan)

    def _second_off(self, cameras: tuple[Matrix, Matrix, Matrix], k: Matrix) -> Matrix:
        """How far the second row's cones show off their places, in `_CONE_PIXELS`, per camera: a lane
        width beside the row, a spacing apart, from `second_start` or else from where they stand along it as
        the camera sees them."""
        count = len(cameras[0])
        if self.second is None:
            return np.zeros((count, 0))
        start = (
            np.full(count, self.second_start)
            if self.second_start is not None
            else self._second_along(cameras)
        )
        assert start is not None
        position = cameras[2]
        world = np.zeros((count, len(self._second_steps), 3))
        world[..., 0], world[..., 1] = start[:, None] + self._second_steps, self.second_side * self.lane_width
        seen = (world - position[:, None]) @ k.transpose(0, 2, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            off = ((seen[..., :2] / seen[..., 2:] - self._second_bases) / _CONE_PIXELS).reshape(count, -1)
        valid = ~np.isnan(start) & (seen[..., 2] > 1e-9).all(axis=1)
        return np.where(valid[:, None], off, 20.0)

    def match(self, lens: _Lens) -> list[tuple[ImageLine, int]]:
        """The lines found that lie on a lane line near the row within `_MATCH_PIXELS` (a line found in
        pieces counts with each), and how many lanes from the row."""
        matched = []
        for line in self.lines:
            ground = lens.ground(line.middle)
            if ground is None:
                continue
            k = round(ground.y / self.lane_width)
            if abs(k) <= _LANES and _off(lens, line, k * self.lane_width) < _MATCH_PIXELS:
                matched.append((line, k))
        return matched

    def cost(self, lens: _Lens, matched: Sequence[tuple[ImageLine, int]]) -> float:
        """What is left over: every line costs at most what one that fits no lane line does."""
        cones = np.array(self.residuals(lens, ()))
        lines = [
            min(
                _MISSING,
                float(sum(_rho(_off(lens, line, k * self.lane_width, end) / LINE_PIXELS) for end in (0, 1))),
            )
            for line, k in matched
        ]
        return float(np.sum(_rho(cones))) + sum(lines) + _MISSING * (len(self.lines) - len(matched))


def _points(points: Sequence[Vector2]) -> Matrix:
    return np.array([[p.x, p.y] for p in points], dtype=float).reshape(-1, 2)


def _cross(a: Matrix, b: Matrix) -> Matrix:
    """`np.cross` along the last axis, without its overhead on small arrays."""
    return np.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        axis=-1,
    )


def _across_off(lens: _Lens, line: ImageLine) -> tuple[float, float]:
    """How far the ends of `line` lie off the picture of the line at a right angle to the lanes that fits them
    best, in `LINE_PIXELS`."""
    one, two = lens.ground(line.start), lens.ground(line.end)
    if one is None or two is None:
        return 20.0, 20.0
    x = (one.x + two.x) / 2
    image = np.cross(lens.project(np.array([x, one.y, 0.0])), lens.project(np.array([x, two.y, 0.0])))
    image = image / max(float(np.linalg.norm(image[:2])), 1e-12)
    return (
        float(image @ [line.start.x, line.start.y, 1.0]) / LINE_PIXELS,
        float(image @ [line.end.x, line.end.y, 1.0]) / LINE_PIXELS,
    )


def _rho(r: float | NDArray[np.float64]) -> NDArray[np.float64]:
    """The soft-L1 loss of `least_squares`."""
    return np.asarray(2 * (np.sqrt(1 + np.asarray(r) ** 2) - 1))


def _off(lens: _Lens, line: ImageLine, y: float, end: int | None = None) -> float:
    """Pixels between the ends of `line` (or one `end`) and the picture of the lane line across `y`."""
    image = lens.line(y)
    ends = (line.start, line.end) if end is None else ((line.start, line.end)[end],)
    return max(abs(float(image @ [q.x, q.y, 1.0])) for q in ends)


def _on_track(image: NDArray[np.uint8], line: ImageLine) -> bool:
    """Whether the red track lies beside most of `line`: on one side at least (a lane line may border the
    infield), unlike the edge of a bench or the wall behind the track."""
    height, width = image.shape[:2]
    direction = line.end - line.start
    normal = Vector2(-direction.y, direction.x) * (_BESIDE / max(line.length, 1e-9))
    beside = 0
    for t in np.linspace(0.05, 0.95, 15):
        point = line.start + direction * float(t)
        for side in (normal, normal * -1):
            x, y = round(point.x + side.x), round(height - 1 - (point.y + side.y))
            if 0 <= x < width and 0 <= y < height:
                r, g, b = (int(v) for v in image[y, x])
                if r > 60 and g < _GREEN_SHARE * r and b < _BLUE_SHARE * r:
                    beside += 1
                    break
    return beside >= 8


def same_track(image: NDArray[np.uint8], row: ImageLine, line: ImageLine) -> bool:
    """Whether no strip of green lies between `line` and the cone `row` along most of `line`. Beyond one is
    another track, whose lane lines do not lie whole lanes from the cones."""
    height, width = image.shape[:2]
    along = row.end - row.start
    squared = along.x * along.x + along.y * along.y
    looked = split = 0
    for t in np.linspace(0.05, 0.95, 15):
        point = line.start + (line.end - line.start) * float(t)
        offset = point - row.start
        foot = row.start + along * ((offset.x * along.x + offset.y * along.y) / max(squared, 1e-9))
        steps = np.linspace(0.0, 1.0, max(round(point.distance_to(foot)), 1) + 1)
        xs = np.rint(point.x + (foot.x - point.x) * steps).astype(int)
        ys = np.rint(height - 1 - (point.y + (foot.y - point.y) * steps)).astype(int)
        inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        if not inside.all():  # the row's line leaves the picture there
            continue
        r, g, b = (image[ys, xs, c].astype(int) for c in range(3))
        green = ((g >= r) & (g > b + 15)).astype(int)
        looked += 1
        if len(green) >= _STRIP and np.convolve(green, np.ones(_STRIP, dtype=int), "valid").max() == _STRIP:
            split += 1
    return 2 * split <= looked


def parallel(line: ImageLine, row: ImageLine) -> bool:
    """Whether `line` runs about along `row` in the picture."""
    a = math.atan2(line.end.y - line.start.y, line.end.x - line.start.x)
    b = math.atan2(row.end.y - row.start.y, row.end.x - row.start.x)
    turn = abs((a - b + math.pi / 2) % math.pi - math.pi / 2)
    return turn < _PARALLEL


def _start(problem: _Problem, focal: float, height: float, yaw: float) -> _Lens:
    """A camera that sees the row about where it is: across from the cone in the middle of the picture."""
    row = problem.row
    steps, xs = np.array(row.steps, dtype=float), np.array([b.x for b in row.bases])
    at = float(np.polyval(np.polyfit(xs, steps, 1), problem.centre.x)) * CONE_SPACING
    scale = abs(float(np.polyfit(steps, xs, 1)[0])) / CONE_SPACING  # pixels per metre
    distance = focal / max(scale, 1e-6)
    y = float(np.median([b.y for b in row.bases]))
    pitch = math.atan2(height, distance) + math.atan2(y - problem.centre.y, focal)
    rotation = _looking(yaw, pitch)
    position = np.array([at - distance * math.sin(yaw), -distance * math.cos(yaw), height])
    return _Lens(focal, problem.centre, rotation, position)


def _ordered(row: ConeRow, lines: Sequence[ImageLine]) -> list[list[tuple[ImageLine, int]]]:
    """Ways to count the lines outward from the row in the picture: neighbouring lines one lane apart,
    pieces of one line (within `_SAME_LINE` pixels of each other) counted once, and where a gap is much
    wider than the one before it or next to the row (lines hidden or not found), two or three lanes as
    well."""
    middle = (row.bases[0] + row.bases[-1]) * 0.5
    direction = row.bases[-1] - row.bases[0]
    normal = Vector2(-direction.y, direction.x) * (1 / max(math.hypot(direction.x, direction.y), 1e-9))
    if normal.y < 0:  # positive: higher in the picture, i.e. beyond the row
        normal = normal * -1

    def offset(line: ImageLine) -> float:
        # Where the line crosses the normal through the row's middle.
        h = line.homogeneous()
        denominator = float(h[0] * normal.x + h[1] * normal.y)
        if abs(denominator) < 1e-12:
            return math.inf
        return -float(h @ [middle.x, middle.y, 1.0]) / denominator

    own = 2 * _SAME_LINE  # the row's own line may lie a little off the cones' feet
    sides = []
    for sign in (1, -1):
        groups: list[tuple[float, list[ImageLine]]] = []
        for o, line in sorted((sign * o, line) for line in lines if (o := offset(line)) * sign > own):
            if groups and o - groups[-1][0] < _SAME_LINE:
                groups[-1][1].append(line)
            else:
                groups.append((o, [line]))
        choices: list[list[tuple[ImageLine, int]]] = [[]]
        for i, (o, members) in enumerate(groups):
            gap = o - (groups[i - 1][0] if i else 0.0)
            before = groups[i - 1][0] - (groups[i - 2][0] if i > 1 else 0.0) if i else math.inf
            # The first may lie lanes away too: the lines next to the row can be hidden (cones, a strip
            # of another colour).
            steps = (1,) if i and gap < _WIDER * before else (1, 2, 3)
            grown = []
            for choice, step in itertools.product(choices, steps):
                lanes = (abs(choice[-1][1]) if choice else 0) + step
                if lanes <= _LANES:
                    grown.append(choice + [(line, sign * lanes) for line in members])
                else:
                    grown.append(choice)
            choices = grown[:_CHOICES]
        sides.append(choices)
    return [far + near for far, near in itertools.product(*sides)][:_CHOICES]


type _Start = tuple[_Lens, list[tuple[ImageLine, int]]]
"""A camera to start from, and how many lanes from the row each line is taken to lie."""
type _Fit = tuple[_Lens, list[tuple[ImageLine, int]], float]
"""A camera, the lines matched with how many lanes from the row each lies, and what is left over."""


def _solve(
    problem: _Problem,
    start: _Lens,
    fixed: Sequence[tuple[ImageLine, int]] | None = None,
    rough: bool = False,
) -> _Fit:
    """The camera fitted from `start` to the lines `fixed` to their lanes (else matched to the nearest),
    then to the lines matched anew, and what is left over (lines that fit no lane line count too).
    `rough`: fitted once, only near enough to tell good starts from bad ones."""
    tolerance = _SCREENING if rough else 1e-8
    lens = start
    matched = list(fixed) if fixed is not None else problem.match(lens)
    p = np.zeros(7)
    for _ in range(1 if rough else 2):
        lines = problem.lines_of(matched)

        def residuals(
            ps: Matrix, m: Sequence[tuple[ImageLine, int]] = matched, a: tuple[Matrix, Matrix] = lines
        ) -> Matrix:
            return problem.all_residuals(problem.lenses(start, ps), m, a)

        solved = optimize.least_squares(
            lambda q: residuals(q[None])[0],
            p,
            loss="soft_l1",
            ftol=tolerance,
            xtol=tolerance,
            gtol=tolerance,
            # The steps of the numerical derivative, all in one go instead of one by one.
            workers=lambda _, steps: list(residuals(np.array(list(steps)))),
        )
        p = solved.x
        lens = problem.lens(start, p)
        matched = problem.match(lens)
    return lens, matched, problem.cost(lens, matched)


def _best_fit(
    problem: _Problem, starts: Sequence[_Lens], orders: Sequence[list[tuple[ImageLine, int]]]
) -> _Fit | None:
    """The best camera from any of the `starts` with the lines counted in any of these ways (`orders`): every
    combination is fitted roughly, only the best ones exactly."""

    def fits(tried: Sequence[_Start], rough: bool) -> list[tuple[_Fit, _Start]]:
        found = []
        for start, ordered in tried:
            try:
                fit = _solve(problem, start, ordered, rough)
            except UNSOLVABLE:
                continue
            found.append((fit, (start, ordered)))
        return sorted(found, key=lambda f: f[0][2])

    best = fits(list(itertools.product(starts, orders)), rough=True)[:_FINALISTS]
    exact = fits([tried for _, tried in best], rough=False)
    return exact[0][0] if exact else None


def _from_left(row: ConeRow) -> ConeRow:
    """The row counted from its leftmost cone."""
    if row.bases[-1].x < row.bases[0].x:
        return ConeRow(row.bases[::-1], tuple(row.steps[-1] - s for s in row.steps[::-1]))
    return row


def lane_between(row: ConeRow, second: ConeRow) -> int:
    """The lane between the two rows, counted from the first: 0 beyond it, -1 in front of it."""
    return 0 if _side(_from_left(row), _from_left(second)) > 0 else -1


def _side(row: ConeRow, second: ConeRow) -> int:
    """Whether the second row stands beyond the first (1: higher in the picture) or nearer (-1)."""
    a, b = row.bases[0], row.bases[-1]
    middle = (second.bases[0] + second.bases[-1]) * 0.5
    # Left of the row's direction (counted from the left) is up in the picture.
    return 1 if (b.x - a.x) * (middle.y - a.y) - (b.y - a.y) * (middle.x - a.x) > 0 else -1


def _feet(lens: _Lens, athlete: PoseSequence | None) -> float | None:
    """Where across (metres from the row) the athlete's feet touch the ground: where the lower foot is
    lowest in the picture (`GROUND_SHARE` of the frames), not in flight."""
    if athlete is None:
        return None
    found = []
    for frame in athlete.frames:
        if frame.pose is None:
            continue
        foot = lowest_foot(frame.pose)
        if foot is not None and (ground := lens.ground(foot)) is not None:
            found.append(ground.y)
    if not found:
        return None
    return float(np.percentile(found, 100 * GROUND_SHARE))


def athlete_lane(calibration: Calibration, athlete: PoseSequence | None, lane_width: float) -> int | None:
    """The lane the athlete's feet are in, counted as `calibration` (from the cones) counts."""
    camera = calibration.camera()
    if camera is None:
        return None
    lens = _Lens(camera.focal, camera.centre, np.array(camera.rotation), np.array(camera.position))
    feet = _feet(lens, athlete)
    return None if feet is None else math.floor(feet / lane_width)


def beside_row(
    image: NDArray[np.uint8], row: ConeRow, lines: Sequence[ImageLine], second: ConeRow | None = None
) -> tuple[ImageLine, ...]:
    """The `lines` that may be lane lines beside the cone `row`: about parallel to it, on the red track.

    With a `second` row of cones, only those on the cones' own track: without one, the lines of a track across
    the infield are what tells the depth, with one they can only mislead."""
    row_line = ImageLine(row.bases[0], row.bases[-1])
    return tuple(
        line
        for line in lines
        if parallel(line, row_line)
        and _on_track(image, line)
        and (second is None or same_track(image, row_line, line))
    )


def calibrate_from_cones(
    row: ConeRow,
    lines: Sequence[ImageLine],
    lane_width: float,
    image_width: int,
    image_height: int,
    frame_index: int,
    recorded: str | None = None,
    focal: float | None = None,
    second: ConeRow | None = None,
    across: Sequence[ImageLine] = (),
) -> ConeFit:
    """The calibration from the cone `row` standing on a lane line, the lane `lines` beside it (`beside_row`)
    and a `second` row on the other line of the athlete's lane. With neither, the camera stays a guess:
    `calibration` is `None`. The lines `across` run at a right angle to the lane lines: they tell how the
    camera is turned. `focal`: its focal length in pixels, as the recording names it."""
    row = _from_left(row)  # x runs rightward, y away from the camera
    second = None if second is None else _from_left(second)
    typical, spread = focal_guess(image_width, image_height, focal)
    problem = _Problem(
        row,
        tuple(lines),
        lane_width,
        Vector2(image_width / 2, image_height / 2),
        typical,
        focal_spread=spread,
        second=second,
        second_side=0 if second is None else _side(row, second),
    )
    # A focal length named by the recording is that or longer (zoomed in).
    starts = [
        _start(problem, typical * scale, 1.2, math.radians(yaw))
        for scale in ((0.7, 1.4) if focal is None else (1.0, 1.4))
        for yaw in (-25, 0, 25)
    ]
    best = None
    if second is not None and lines:
        # Both rows tell the camera without the lines, and it tells which line is which.
        alone = _best_fit(dataclasses.replace(problem, lines=()), starts, [[]])
        if alone is not None:
            best = _best_fit(problem, [alone[0]], [problem.match(alone[0])])
        if best is not None and len(best[1]) < len(lines):  # one is something else, or the camera wrong
            best = None
    if best is None:
        best = _best_fit(problem, starts, _ordered(row, lines))
    if best is None or (second is None and not any(k != 0 for _, k in best[1])):
        return ConeFit(None)
    lens, matched, _ = best
    # Only once the camera is about right: from a wrong start, lines across would pull it anywhere, and which
    # cone one of the second row stands opposite would be a guess.
    along, opposite = problem.second_along(lens), None
    if along is not None:
        nearest = round(along / CONE_SPACING) * CONE_SPACING
        opposite = nearest if abs(along - nearest) <= _OPPOSITE else None
    if across or opposite is not None:
        problem = dataclasses.replace(problem, across=tuple(across), second_start=opposite)
        try:
            lens, matched, _ = _solve(problem, lens)
        except UNSOLVABLE:
            logger.debug("Fitting what lies across failed; keeping the fit without it", exc_info=True)
    # Two points per line, as for lane lines: each row is one, from its first to its last cone. All lie where
    # the fitted camera sees them: put where they ought to stand, two end cones found a few pixels off would
    # bend the ground of all the others (cones 1 m apart then measured 1.03 m).
    points: list[Vector2] = []
    world: list[Vector2] = []
    for bases in (row.bases, () if second is None else second.bases):
        ends = [lens.ground(point) for point in (bases[0], bases[-1])] if bases else []
        if ends and all(g is not None for g in ends):
            points += [bases[0], bases[-1]]
            world += [g for g in ends if g is not None]
    for line in (*(line for line, _ in matched), *across):
        ends = [lens.ground(point) for point in (line.start, line.end)]
        if all(g is not None and g.distance_to(Vector2(0, 0)) < 100 for g in ends):
            points += [line.start, line.end]
            world += [g for g in ends if g is not None]
    try:
        calibration = Calibration(
            CalibrationSource.LANES,
            tuple(points),
            tuple(world),
            frame_index,
            image_width,
            image_height,
            recorded,
            lens.focal,
            lane_width,
        )
    except InvalidDataError:
        return ConeFit(None, tuple(matched))
    return ConeFit(calibration, tuple(matched))
