"""Calibrating from the lane lines: finding them in a picture and fitting the camera to them.

Lane lines are long, thin and white. They are found with a top-hat filter (bright structures narrower than a
lane line is wide), averaged along each direction so that the grain of the track drowns, and a Hough
transform whose peaks must be backed by a long, well-filled run of line pixels. Lines that meet in one
vanishing point form a family; the lane lines are the family the athlete runs along.

The lines alone leave the camera's focal length and its roll about the lane open. Lines across the lane
(a start line) and people standing upright tell them; what they leave open is taken from a typical phone
camera (about 65° across the longer side) held level. The lane width then gives the scale; the athlete's leg
length decides whether two lines found are one or more lanes apart.

shortcut: a curved lane is not modelled; lines are taken from one frame (the calibration's).
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray
from scipy import optimize

from sprintsplit.core.calibration import Calibration, CalibrationSource
from sprintsplit.core.camera import CameraSample
from sprintsplit.core.errors import UNSOLVABLE, InvalidDataError
from sprintsplit.core.focal import focal_guess
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.lines import ImageLine
from sprintsplit.core.model import PoseCandidate, PoseSequence, Side
from sprintsplit.core.perspective import PinholeCamera, background_offsets, side_view, turns, unpanned
from sprintsplit.core.posecues import athlete_legs, athlete_way, ground_top, still_frames, upright_people

type Matrix = NDArray[np.float64]

STANDARD_LANE_WIDTH = 1.22
"""Metres between the lines of a lane (World Athletics)."""
_SAME_POINT = math.radians(1.5)
"""Lines of one family point at their vanishing point within this angle."""
_ACROSS = math.radians(25)
"""A line at least this far from the lane direction runs across the lane."""
_FARTHEST = 80.0
"""Metres from the camera beyond which line ends are left out of the calibration: too close to the horizon."""
LINE_PIXELS = 1.5
"""How far off its true place a line found may be, in pixels."""
_LONG_WAY = 100.0
"""Pixels the athlete's way must be long to tell a direction."""
_TURNED = 0.6
"""Likewise for poses to count for the camera."""


class LaneFitQuality(StrEnum):
    GOOD = "good"
    GUESSED_CAMERA = "guessedCamera"
    """Neither a line across the lane nor standing people: focal length and roll are assumed."""
    DOUBTFUL = "doubtful"
    """The lines and the athlete's legs disagree on the scale: lines or lane width are likely wrong."""
    FEW_LINES = "fewLines"
    """Fewer than two lane lines: no calibration."""


@dataclass(frozen=True, slots=True)
class FoundLines:
    lanes: tuple[ImageLine, ...]
    """Along the lane the athlete runs in."""
    across: tuple[ImageLine, ...]
    own: tuple[ImageLine, ImageLine] | None = None
    """The two lines of the athlete's lane, if found: exactly one lane apart."""


@dataclass(frozen=True, slots=True)
class LaneFit:
    calibration: Calibration | None
    quality: LaneFitQuality
    lines: FoundLines


# --- Families -------------------------------------------------------------------------------------------


def _towards(line: ImageLine, point: Matrix) -> float:
    """Angle between the line and the way from its middle to the homogeneous `point`."""
    m = line.middle
    way = point[:2] - np.array([m.x, m.y]) * point[2]
    own = np.array([line.end.x - line.start.x, line.end.y - line.start.y])
    norm = float(np.linalg.norm(way) * np.linalg.norm(own))
    if norm == 0:
        return math.pi / 2
    return math.acos(min(1.0, abs(float(way @ own)) / norm))


def _same_line(line: ImageLine, other: ImageLine) -> bool:
    """Whether `line` lies on `other`, within a little of the picture's height."""
    reach = 0.02 * max(abs(other.start.y - other.end.y), 1.0) + 0.012 * 1080
    h = other.homogeneous()
    return all(abs(float(h @ [p.x, p.y, 1.0])) < reach for p in (line.start, line.end))


def vanishing_point(lines: Sequence[ImageLine]) -> Matrix:
    """Homogeneous point closest to all lines (weighted by length), unit length."""
    stacked = np.array([line.homogeneous() * math.sqrt(line.length) for line in lines])
    return np.asarray(np.linalg.svd(stacked)[2][-1])


def _families(lines: Sequence[ImageLine]) -> list[list[ImageLine]]:
    """Groups of lines through one vanishing point, the longest first."""
    rest = list(lines)
    families = []
    while len(rest) >= 2:
        best: list[ImageLine] = []
        for one, two in itertools.combinations(rest, 2):
            point = np.cross(one.homogeneous(), two.homogeneous())
            if np.linalg.norm(point) == 0:
                continue
            members = [line for line in rest if _towards(line, point) < _SAME_POINT]
            if sum(m.length for m in members) > sum(m.length for m in best):
                best = members
        if len(best) < 2:
            break
        families.append(best)
        rest = [line for line in rest if line not in best]
    return families


def _side(line: ImageLine, point: Vector2) -> float:
    return float(line.homogeneous() @ [point.x, point.y, 1.0])


def _family_of(lines: Sequence[ImageLine], point: Matrix) -> list[ImageLine]:
    """The lines through `point`, pieces of one line counted once (the longest)."""
    members: list[ImageLine] = []
    for line in sorted(lines, key=lambda m: -m.length):
        if _towards(line, point) < _SAME_POINT and not any(_same_line(line, kept) for kept in members):
            members.append(line)
    return members


def _crossing(lines: Sequence[ImageLine], lanes: Sequence[ImageLine]) -> tuple[ImageLine, ...]:
    """The two longest of `lines` that run across the `lanes`."""
    point = vanishing_point(lanes)
    across = [line for line in lines if line not in lanes and _towards(line, point) > _ACROSS]
    return tuple(sorted(across, key=lambda line: -line.length)[:2])


def sort_lines(
    lines: Sequence[ImageLine],
    athlete_way: tuple[Vector2, Vector2] | None = None,
    ground_top: float | None = None,
) -> FoundLines:
    """The lane lines and the lines across them.

    Lines reaching above `ground_top` (the highest foot in the picture) are not on the track. The athlete
    stays in their lane: its two lines are the closest pair that has the athlete's way (first and last foot
    position) between them; the lane lines are all lines through the same vanishing point that the way does
    not cross. Without such a pair, the longest family the way does not cross.
    """
    if ground_top is not None:
        lines = [line for line in lines if max(line.start.y, line.end.y) <= ground_top]
    lanes: list[ImageLine] = []
    if athlete_way is not None:
        first, last = athlete_way
        middle = (first + last) * 0.5
        long = first.distance_to(last) > _LONG_WAY
        bounding = []
        for one, two in itertools.combinations(lines, 2):
            if _same_line(one, two) or _same_line(two, one):
                continue
            # On the side of each line where the other lies, whichever way round they were found.
            between = all(
                _side(one, p) * _side(one, two.middle) > 0 and _side(two, p) * _side(two, one.middle) > 0
                for p in athlete_way
            )
            point = np.cross(one.homogeneous(), two.homogeneous())
            along = not long or _towards(ImageLine(first, last), point) < math.radians(10)
            if between and along:
                bounding.append((abs(_side(one, middle)) + abs(_side(two, middle)), (one, two)))
        if bounding:
            own = min(bounding, key=lambda b: b[0])[1]
            family = _family_of(lines, vanishing_point(own))
            lanes = [line for line in family if _side(line, first) * _side(line, last) > 0]
            if len(lanes) >= 2:
                kept = tuple(next((m for m in lanes if m is o or _same_line(o, m)), o) for o in own)
                return FoundLines(tuple(lanes), _crossing(lines, lanes), (kept[0], kept[1]))
    if len(lanes) < 2:
        families = [_family_of(lines, vanishing_point(f)) for f in _families(lines)]
        if athlete_way is not None:
            a, b = athlete_way
            families = [f for f in families if all(_side(line, a) * _side(line, b) > 0 for line in f)]
        lanes = max(families, key=lambda f: sum(m.length for m in f), default=[])
    if len(lanes) < 2:
        return FoundLines(tuple(lanes), ())
    return FoundLines(tuple(lanes), _crossing(lines, lanes))


# --- The camera -----------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Setup:
    width: int
    height: int
    lanes: tuple[ImageLine, ...]
    across: tuple[ImageLine, ...]
    verticals: tuple[ImageLine, ...]
    own: tuple[ImageLine, ImageLine] | None = None
    legs: tuple[ImageLine, ...] = ()
    lane_width: float = STANDARD_LANE_WIDTH
    leg_length: float = 0.86
    focal: float | None = None
    """Pixels, as the recording names it."""

    @property
    def centre(self) -> Vector2:
        return Vector2(self.width / 2, self.height / 2)

    @property
    def typical_focal(self) -> float:
        return focal_guess(self.width, self.height, self.focal)[0]

    @property
    def focal_spread(self) -> float:
        return focal_guess(self.width, self.height, self.focal)[1]


def _inverse(focal: float, centre: Vector2) -> Matrix:
    return np.array([[1 / focal, 0, -centre.x / focal], [0, 1 / focal, -centre.y / focal], [0, 0, 1]])


def _axes(setup: _Setup, focal: float, roll: float) -> tuple[Matrix, Matrix, Matrix]:
    """Lane direction, across and up, in camera coordinates; `roll` turns up about the lane direction away
    from where it is for a camera held level (its x axis horizontal)."""
    along = _inverse(focal, setup.centre) @ vanishing_point(setup.lanes)
    along /= np.linalg.norm(along)
    level = np.cross(along, [1.0, 0.0, 0.0])
    if np.linalg.norm(level) < 1e-6:  # looking along the lane's own direction sideways: no level
        level = np.array([0.0, 1.0, 0.0])
    level /= np.linalg.norm(level)
    if level[1] < 0:
        level = -level
    up = math.cos(roll) * level + math.sin(roll) * np.cross(along, level)
    return along, np.cross(up, along), up


def _vanishing(direction: Matrix, focal: float, centre: Vector2) -> Matrix:
    k = np.array([[focal, 0, centre.x], [0, focal, centre.y], [0, 0, 1]])
    point = k @ direction
    return np.asarray(point / np.linalg.norm(point))


def _residuals(parameters: Matrix, setup: _Setup) -> Matrix:
    focal, roll = math.exp(float(parameters[0])), float(parameters[1])
    _, across, up = _axes(setup, focal, roll)
    result = [
        (parameters[0] - math.log(setup.typical_focal)) / setup.focal_spread,
        roll / math.radians(10),
    ]
    sideways = _vanishing(across, focal, setup.centre)
    result += [math.sin(_towards(line, sideways)) / math.radians(0.7) for line in setup.across]
    if setup.verticals:
        upward = _vanishing(up, focal, setup.centre)
        share = math.sqrt(min(1.0, 8 / len(setup.verticals)))  # many people count like a few lines
        result += [share * math.sin(_towards(line, upward)) / math.radians(3) for line in setup.verticals]
    if len(setup.lanes) >= 3:
        # Lane lines lie a whole number of lanes apart.
        # Lines above the horizon (a kerb, a bench) are no lane lines: they count, but as outliers.
        seen = _camera(setup, focal, roll, 1.0)
        offsets = _offsets(setup, seen) if seen is not None else []
        gaps = [b - a for a, b in itertools.pairwise(offsets)]
        lane = _unit(gaps)
        found = [(g / lane - round(g / lane)) / 0.05 for g in gaps] if lane > 0 else []
        result += found + [3.0] * (len(setup.lanes) - 1 - len(found))
    if setup.own is not None and setup.legs:
        # The athlete's legs come out about as long as legs are.
        result.append(_leg_residual(setup, focal, roll))
    return np.array(result)


def _leg_residual(setup: _Setup, focal: float, roll: float) -> float:
    seen = _camera(setup, focal, roll, 1.0)
    if seen is None or setup.own is None:
        return 10.0
    own = [seen.ground(line.middle) for line in setup.own]
    if own[0] is None or own[1] is None or abs(own[0].y - own[1].y) < 1e-9:
        return 10.0
    measured = _leg_length(seen, setup.lane_width / abs(own[0].y - own[1].y), setup.legs)
    return 10.0 if measured is None else math.log(measured / setup.leg_length) / 0.12


def _unit(gaps: Sequence[float]) -> float:
    """One lane, from the gaps between neighbouring lines: the smallest that is no mere double of a line."""
    if not gaps or max(gaps) <= 0:
        return 0.0
    typical = statistics.median(gaps)
    return min((g for g in gaps if g >= 0.35 * typical), default=0.0)


def _offsets(setup: _Setup, camera: PinholeCamera) -> list[float]:
    """Where across the lane each lane line lies (world y), from its middle."""
    found = [camera.ground(line.middle) for line in setup.lanes]
    return sorted(g.y for g in found if g is not None)


def _camera(setup: _Setup, focal: float, roll: float, height: float) -> PinholeCamera | None:
    along, across, up = _axes(setup, focal, roll)
    rotation = np.column_stack([along, across, up])  # world to camera
    camera = PinholeCamera(
        focal, setup.centre, tuple(tuple(float(v) for v in row) for row in rotation), (0.0, 0.0, height)
    )
    # The athlete's lane (else the longest line) lies on the ground below the horizon; else up points down.
    anchors = setup.own or setup.lanes[:1]
    if any(camera.ground(line.middle) is None for line in anchors):
        flipped = np.column_stack([along, -across, -up])
        camera = PinholeCamera(
            focal, setup.centre, tuple(tuple(float(v) for v in row) for row in flipped), (0.0, 0.0, height)
        )
        if any(camera.ground(line.middle) is None for line in anchors):
            return None
    return camera


def _solvable[**P, R](fit: Callable[P, R]) -> Callable[P, R]:
    """`fit`, raising `InvalidDataError` for whatever its solvers raise."""

    @functools.wraps(fit)
    def solved(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return fit(*args, **kwargs)
        except InvalidDataError:
            raise
        except UNSOLVABLE as e:
            raise InvalidDataError(f"lane lines: {e}") from e

    return solved


@_solvable
def fit_lanes(
    lines: FoundLines,
    verticals: Sequence[ImageLine],
    lane_width: float,
    image_width: int,
    image_height: int,
    frame_index: int,
    recorded: str | None = None,
    leg: Sequence[ImageLine] = (),
    leg_length: float = 0.86,
    lanes_apart: int | None = None,
    focal: float | None = None,
) -> LaneFit:
    """The calibration from lane lines (at least two), lines across them and upright people (`verticals`,
    feet to neck). `leg` are the athlete's hip-to-ankle lines on the ground (`leg_length` metres long), to
    tell how many lanes lie between the lines found, unless `lanes_apart` says so. Raises
    `InvalidDataError` for lines the camera cannot be solved from (a line of a single point, say)."""
    if len(lines.lanes) < 2:
        return LaneFit(None, LaneFitQuality.FEW_LINES, lines)
    step = max(1, len(leg) // 40)
    setup = _Setup(
        image_width,
        image_height,
        lines.lanes,
        lines.across,
        tuple(verticals),
        lines.own,
        tuple(leg[::step]),
        lane_width,
        leg_length,
        focal,
    )
    start = np.array([math.log(setup.typical_focal), 0.0])
    solved = optimize.least_squares(_residuals, start, args=(setup,), loss="soft_l1", f_scale=2.0)
    fitted, roll = math.exp(float(solved.x[0])), float(solved.x[1])
    unit = _camera(setup, fitted, roll, 1.0)
    if unit is None:
        return LaneFit(None, LaneFitQuality.FEW_LINES, lines)
    spacing = _unit([b - a for a, b in itertools.pairwise(_offsets(setup, unit))])
    if lines.own is not None:
        own = [unit.ground(line.middle) for line in lines.own]
        spacing = abs(own[0].y - own[1].y) if own[0] is not None and own[1] is not None else 0.0
    if spacing <= 0:
        return LaneFit(None, LaneFitQuality.FEW_LINES, lines)
    height = lane_width / spacing
    height *= lanes_apart or _lanes_between(unit, height, leg, leg_length)
    first = _camera(setup, fitted, roll, height)
    if first is None:
        return LaneFit(None, LaneFitQuality.FEW_LINES, lines)
    camera = _refined(first, setup, lane_width, lanes_apart or 1) or first

    def near(point: Vector2) -> bool:
        found = camera.ground(point)
        return found is not None and found.length < _FARTHEST

    on_ground = [line for line in (*lines.lanes, *lines.across) if near(line.start) and near(line.end)]
    image = [p for line in on_ground for p in (line.start, line.end)]
    world = [camera.ground(p) for p in image]
    kept = [(i, w) for i, w in zip(image, world, strict=True) if w is not None]
    try:
        calibration = Calibration(
            CalibrationSource.LANES,
            tuple(i for i, _ in kept),
            tuple(w for _, w in kept),
            frame_index,
            image_width,
            image_height,
            recorded,
            camera.focal,
        )
    except InvalidDataError:
        return LaneFit(None, LaneFitQuality.FEW_LINES, lines)
    guessed = not lines.across and len(verticals) < 3
    return LaneFit(calibration, LaneFitQuality.GUESSED_CAMERA if guessed else LaneFitQuality.GOOD, lines)


def _image_line(camera: PinholeCamera, rotation: Matrix, point: Matrix, direction: Matrix) -> Matrix:
    """The picture of the world line through `point` along `direction`, homogeneous, normalised so that it
    gives distances in pixels."""
    k = np.array([[camera.focal, 0, camera.centre.x], [0, camera.focal, camera.centre.y], [0, 0, 1]])
    near = k @ rotation @ (point - np.array(camera.position))
    far = k @ rotation @ direction
    line = np.cross(near, far)
    return np.asarray(line / max(float(np.linalg.norm(line[:2])), 1e-12))


def _refined(camera: PinholeCamera, setup: _Setup, lane_width: float, apart: int) -> PinholeCamera | None:
    """The camera fitted to the lines themselves: lane lines a whole number of lanes apart (those of the
    athlete's lane `apart` lanes), lines across at right angles to them. Where the lines meet tells less
    than how far apart they are, when they look nearly parallel. `None` without the athlete's lane."""
    if setup.own is None:
        return None
    first, second = (camera.ground(line.middle) for line in setup.own)
    if first is None or second is None or abs(second.y - first.y) < 1e-9:
        return None
    sign = 1.0 if second.y > first.y else -1.0
    unit = abs(second.y - first.y) / apart  # one lane, as the first estimate sees it
    numbered: list[tuple[ImageLine, int, float]] = []  # line, lanes from the first, where along
    for line in setup.lanes:
        ground = camera.ground(line.middle)
        if ground is None:
            continue
        lanes = (ground.y - first.y) * sign / unit
        if abs(lanes - round(lanes)) < 0.25:  # else a kerb or the like
            numbered.append((line, round(lanes), ground.x))
    across = [(line, g.x) for line in setup.across if (g := camera.ground(line.middle)) is not None]
    rotation0 = np.array(camera.rotation)
    verticals = setup.verticals

    def unpack(p: Matrix) -> tuple[PinholeCamera, Matrix, float]:
        turn = turns(p[None, 1:4])[0]
        rotation = turn @ rotation0
        lens = PinholeCamera(
            math.exp(float(p[0])),
            camera.centre,
            tuple(tuple(float(v) for v in row) for row in rotation),
            (0.0, 0.0, math.exp(float(p[5]))),
        )
        return lens, rotation, float(p[4])

    def residuals(p: Matrix) -> Matrix:
        lens, rotation, offset = unpack(p)
        result = [(p[0] - math.log(setup.typical_focal)) / setup.focal_spread]
        for line, lanes, x in numbered:
            point = np.array([x, offset + sign * lanes * lane_width, 0.0])
            seen = _image_line(lens, rotation, point, np.array([1.0, 0, 0]))
            result += [float(seen @ [q.x, q.y, 1.0]) / LINE_PIXELS for q in (line.start, line.end)]
        for (line, _), x in zip(across, p[6:], strict=True):
            seen = _image_line(lens, rotation, np.array([float(x), offset, 0.0]), np.array([0, 1.0, 0]))
            result += [float(seen @ [q.x, q.y, 1.0]) / LINE_PIXELS for q in (line.start, line.end)]
        if verticals:
            upward = _vanishing(rotation @ np.array([0, 0, 1.0]), lens.focal, lens.centre)
            share = math.sqrt(min(1.0, 8 / len(verticals)))
            result += [share * math.sin(_towards(line, upward)) / math.radians(3) for line in verticals]
        return np.array(result)

    start = np.array(
        [math.log(camera.focal), 0, 0, 0, first.y, math.log(camera.position[2]), *(x for _, x in across)]
    )
    solved = optimize.least_squares(residuals, start, loss="soft_l1", f_scale=2.0)
    if not solved.success:
        return None
    return unpack(solved.x)[0]


def _lanes_between(camera: PinholeCamera, height: float, leg: Sequence[ImageLine], leg_length: float) -> int:
    """1, 2 or 3: how many lanes apart the closest two lines found are, so that the athlete's legs come out
    about `leg_length` long. 1 without legs."""
    measured = _leg_length(camera, height, leg)
    if measured is None:
        return 1
    return min((1, 2, 3), key=lambda n: abs(math.log(n * measured / leg_length)))


def _leg_length(camera: PinholeCamera, height: float, leg: Sequence[ImageLine]) -> float | None:
    """Median length of the ankle-to-hip lines, seen by `camera` raised to `height`."""
    scaled = PinholeCamera(camera.focal, camera.centre, camera.rotation, (0.0, 0.0, height))
    lengths = []
    for line in leg:
        foot = scaled.ground(line.start)
        if foot is None:
            continue
        hip = scaled.on_plane(line.end, foot.y)
        if hip is not None:
            lengths.append(math.hypot(hip.x - foot.x, hip.y))
    return statistics.median(lengths) if lengths else None


# --- What the poses tell ----------------------------------------------------------------------------------

_LEG_SHARE = 0.49
"""Thigh and shank (hip to ankle joint) as a share of the body height."""
_TYPICAL_HEIGHT = 1.75
_LEG_TOLERANCE = 0.15
"""How much longer or shorter than expected the legs may come out before the fit is doubted."""


def calibrate_from_lanes(
    lines: Sequence[ImageLine],
    athlete: PoseSequence,
    people: Sequence[Sequence[PoseCandidate]],
    camera: Sequence[CameraSample],
    frame_index: int,
    lane_width: float,
    recorded: str | None = None,
    focal: float | None = None,
) -> LaneFit:
    """The calibration from lines in the picture of frame `frame_index`: found by `find_lines`. `people`
    are everybody's poses per frame, `camera` the background's movement and `focal` the camera's focal length
    (pixels, as the recording names it) if known.

    Whether the two lines around the athlete are one lane apart or more (lines in between not found) tells
    the length of the athlete's legs on their plane.

    Poses of other frames count where the camera has turned not too far: turned back with a typical focal
    length for what tells the camera, only from nearly the same view for which lane the athlete runs in.
    """
    width, height = round(athlete.image_width), round(athlete.image_height)
    size = max(width, height)
    moved = background_offsets(camera, frame_index)
    still = still_frames(camera, frame_index, size)
    typical = focal_guess(width, height, focal)[0]
    back = unpanned(camera, frame_index, typical, Vector2(width / 2, height / 2))

    def turned(index: int) -> bool:
        return moved(index).length < _TURNED * size

    top = ground_top([found for i, found in enumerate(people) if still(i)])
    found = sort_lines(lines, athlete_way(athlete, back, still), top)
    leg_length = _LEG_SHARE * _TYPICAL_HEIGHT
    verticals, legs = upright_people(people, back, turned), athlete_legs(athlete, back, turned)

    def fit(apart: int) -> LaneFit:
        return fit_lanes(
            found, verticals, lane_width, width, height, frame_index, recorded, legs, leg_length, apart, focal
        )

    one = fit(1)
    lens = None if one.calibration is None else one.calibration.camera()
    view = None if lens is None else side_view(athlete, lens, frame_index, camera)
    if view is None:
        return one
    lengths = [
        n for f in view.poses.frames if f.pose is not None for s in Side if (n := f.pose.leg_length(s))
    ]
    if not lengths:
        return one
    measured = statistics.median(lengths)
    apart = min((1, 2, 3), key=lambda n: abs(math.log(n * measured / leg_length)))
    chosen = one if apart == 1 else fit(apart)
    off = abs(math.log(apart * measured / leg_length))
    if chosen.calibration is not None and off > math.log(1 + _LEG_TOLERANCE):
        return dataclasses.replace(chosen, quality=LaneFitQuality.DOUBTFUL)
    return chosen
