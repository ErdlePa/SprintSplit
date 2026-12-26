"""Following a panning camera by the cones: where it stood and looked in every frame.

Chaining the ground's movement from picture to picture (`camera`) adds up small errors, and the track shows
little to hold on to along the lane but the cones themselves. They stand still on a known grid, so each
picture in which some of both rows show tells its camera by itself. All of these pictures are then fitted
together: one focal length, one offset between the rows, one place and view per picture. It no longer matters
which picture the calibration started from, and the many angles of view tell the focal length, which a single
one leaves loose. Nobody sets cones to the millimetre: each may stand a little off its place along the lane.

Away from the cones the fit has nothing to hold on to. Measured by leaving out the last cones of a clip:
between the cones the athlete's place is right to 1 cm, 1 m beyond them to 1.5 cm, 2.5 m beyond them to 3 cm,
and past the last cone always too far on, which looks like speed. Lengths and speeds are therefore only
measured near them (`reach`), and the top speed, a maximum that seeks out such errors, between them if
possible (`between`).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import optimize, sparse

from sprintsplit.core.calibration import Calibration, CalibrationSource, straight_poses
from sprintsplit.core.camera import CameraSample
from sprintsplit.core.cones import CONE_SPACING, ConeRow, Strip, cone_spots
from sprintsplit.core.geometry import Rect2, Vector2
from sprintsplit.core.model import PoseSequence
from sprintsplit.core.perspective import PinholeCamera, background_offsets, ground_moves, turns
from sprintsplit.core.posecues import lowest_foot

type Matrix = NDArray[np.float64]
type Spots = Mapping[int, tuple[Vector2, ...]]
"""By frame: what looks like the base of a cone (pixels, y up), of the rows or not."""

_INTERVAL = 0.025
"""Seconds between the pictures looked at: the camera turns by a few per cent of the picture in it."""
_TALL_ENOUGH = 0.6
"""Share of their greatest height in the picture from which on the athlete is near enough to be measured."""
_MOST = 160
"""Pictures searched closely at most: 4 s, more than a sprint past the cones takes."""
_SPARSE = 40
"""Pictures of a longer clip looked at first, to find the cones."""
_BESIDE_FEET = 0.6
"""How far above and below the athlete's feet cones are looked for, in their heights."""
_AROUND_REFERENCE = 0.25
"""Seconds around the reference frame in which the athlete shows about as they do there."""
_OFF = (0.12, 0.0075)
"""How far a cone may show off its expected place: share of a spacing, and of the picture's longer side."""
_BEYOND = 12
"""Metres the grid goes on beyond the cones of the first picture, both ways."""
_FEWEST_CONES = 4
"""Fewer in a picture do not tell its camera."""
_MISSED = 2
"""Pictures in a row without enough cones after which following ends."""
_FEWEST_FRAMES = 8
_CONE_PIXELS = 1.5
"""How precisely a cone's base is found, pixels (measured: 0.9-1.4 half the time)."""
_PLACED = 0.005
"""Metres a cone stands off its place along the lane (leaving out the last cones, 5 mm told the places beyond
best: a third nearer than none)."""
_WANDER = 0.005
"""Metres the camera's place wanders between two pictures looked at: a hand, not a step."""
_START = 1.0
"""Metres the camera of the single picture the calibration started from may lie off its place."""
_ROUNDS = 3
"""Fits, each with the cones matched anew."""
_LARGEST_ERROR = 0.0025
"""Share of the picture's longer side the cones may lie off on average (measured: 0.0013)."""
_REACH = 1.0
"""Metres beyond the outermost cones up to which the athlete is measured."""


def frames_to_search(athlete: PoseSequence, frame_rate: float) -> dict[int, tuple[Vector2, float]]:
    """The frames of a panned clip to look for cones in: where the athlete's lowest foot is and how tall they
    show, while they are near the camera."""
    seen = {
        f.index: (foot, box.height)
        for f in athlete.frames
        if f.pose is not None and (box := f.pose.bounding_box) and (foot := lowest_foot(f.pose)) is not None
    }
    if not seen:
        return {}
    tallest = float(np.percentile([height for _, height in seen.values()], 95))
    near = [i for i, (_, height) in seen.items() if height >= _TALL_ENOUGH * tallest]
    step = max(1, round(_INTERVAL * frame_rate))
    return {i: seen[i] for i in range(near[0], near[-1] + 1, step) if i in seen}


def sparsely(frames: Sequence[int]) -> list[int] | None:
    """Of `frames` to search those that tell where the cones are, if searching all would take minutes."""
    return (
        None if len(frames) <= _MOST else [frames[i] for i in range(0, len(frames), len(frames) // _SPARSE)]
    )


def nearest(frames: Sequence[int], best: int) -> list[int]:
    """The most of `frames` that may be searched, around the one that shows most cones."""
    middle = min(range(len(frames)), key=lambda i: abs(frames[i] - best))
    first = max(0, min(middle - _MOST // 2, len(frames) - _MOST))
    return list(frames[first : first + _MOST])


def search(
    image: NDArray[np.uint8], people: Sequence[Rect2], foot: Vector2, tall: float
) -> tuple[tuple[Vector2, ...], int]:
    """The spots like cones around the athlete's `foot` in `image` (upright RGB), and how many of them stand
    in the two rows. `people` are left out."""
    return cone_spots(image, people, Strip(foot.y, 0.0, _BESIDE_FEET * tall), tall)


def around(athlete: PoseSequence, frame_index: int, frame_rate: float) -> PoseSequence:
    """`athlete` only while they show about as they do in `frame_index`."""
    reach = _AROUND_REFERENCE * frame_rate
    kept = (
        f if abs(f.index - frame_index) <= reach else dataclasses.replace(f, pose=None)
        for f in athlete.frames
    )
    return dataclasses.replace(athlete, frames=tuple(kept))


@dataclass(frozen=True, slots=True)
class _Pose:
    rotation: Matrix
    position: Matrix


@dataclass(frozen=True, slots=True)
class _Grid:
    """The places of the cones on the ground, metres."""

    places: Matrix
    second: Matrix
    """1 for those of the second row, else 0."""
    off: Matrix = dataclasses.field(default_factory=lambda: np.zeros(1))
    """How far along the lane each cone was found to stand off its place, metres."""

    @property
    def standing(self) -> Matrix:
        """Where the cones stand."""
        return np.asarray(self.places + np.outer(self.off * np.ones(len(self.places)), [1.0, 0.0, 0.0]))

    @staticmethod
    def of(camera: PinholeCamera, rows: Sequence[ConeRow], lane_width: float) -> tuple[_Grid, Matrix] | None:
        """The grid of both `rows`, which `camera` sees a lane width apart, each cone of one opposite one of
        the other; and the places in it of the cones of `rows`."""
        along, across = [], []
        for row in rows:
            ground = [p for base in row.bases if (p := camera.ground(base)) is not None]
            if len(ground) < len(row.bases):
                return None
            # The steps may count against the world's x.
            steps = np.array(row.steps) * CONE_SPACING * (1 if ground[-1].x > ground[0].x else -1)
            along.append(steps + float(np.mean(np.array([p.x for p in ground]) - steps)))
            across.append(round(float(np.median([p.y for p in ground])) / lane_width) * lane_width)
        if across[0] == across[1]:
            return None
        origin = along[0][0]
        along[1] += round((along[1][0] - origin) / CONE_SPACING) * CONE_SPACING - (along[1][0] - origin)
        ends = np.concatenate(along)
        grid = np.arange(ends.min() - _BEYOND, ends.max() + _BEYOND + CONE_SPACING / 2, CONE_SPACING)

        def places(xs: Sequence[Matrix]) -> Matrix:
            return np.concatenate(
                [
                    np.column_stack([x, np.full(len(x), y), np.zeros(len(x))])
                    for x, y in zip(xs, across, strict=True)
                ]
            )

        return _Grid(places([grid, grid]), np.repeat([0.0, 1.0], len(grid))), places(along)


class _View:
    """The pictures' common size, and how they show the ground."""

    def __init__(self, width: float, height: float) -> None:
        self.size = np.array([width, height])
        self.centre = self.size / 2

    def shows(self, focal: float, pose: _Pose, places: Matrix) -> Matrix:
        local = (places - pose.position) @ pose.rotation.T
        ahead = local[:, 2:] > 0.1
        return np.where(
            ahead, self.centre + focal * local[:, :2] / np.where(ahead, local[:, 2:], 1.0), np.inf
        )

    def match(self, focal: float, pose: _Pose, grid: _Grid, spots: Matrix) -> tuple[Matrix, Matrix]:
        """The indices in `grid` and in `spots` of the cones found where they should show."""
        shown = self.shows(focal, pose, grid.standing)
        beside = self.shows(focal, pose, grid.standing + np.array([CONE_SPACING, 0.0, 0.0]))
        inside = np.flatnonzero(
            np.isfinite(shown).all(axis=1)
            & np.isfinite(beside).all(axis=1)
            & (shown > 0).all(axis=1)
            & (shown < self.size).all(axis=1)
        )
        if not len(inside) or not len(spots):
            return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
        apart = np.linalg.norm(shown[inside, None] - spots[None], axis=2)
        nearest = apart.argmin(axis=1)
        spacing = np.linalg.norm(beside[inside] - shown[inside], axis=1)
        close = apart.min(axis=1) < np.minimum(_OFF[0] * spacing, _OFF[1] * self.size.max())
        return inside[close], nearest[close]

    def fit(
        self, focal: float, start: _Pose, places: Matrix, spots: Matrix, wander: float = _WANDER
    ) -> _Pose:
        """The camera near `start` (its place within about `wander` metres) that shows `places` at `spots`."""

        def moved(p: Matrix) -> _Pose:
            return _Pose(turns(p[None, :3])[0] @ start.rotation, start.position + p[3:])

        def off(p: Matrix) -> Matrix:
            shown = self.shows(focal, moved(p), places)
            apart = np.where(np.isfinite(shown), shown - spots, self.size.max())
            return np.concatenate([(apart / _CONE_PIXELS).ravel(), p[3:] / wander])

        return moved(optimize.least_squares(off, np.zeros(6), loss="soft_l1").x)


def _turned(pose: _Pose, turn: Matrix) -> _Pose:
    return _Pose(turn @ pose.rotation, pose.position)


def _walk(
    view: _View,
    focal: float,
    start: _Pose,
    reference: int,
    grid: _Grid,
    spots: Mapping[int, Matrix],
    samples: Sequence[CameraSample],
) -> dict[int, _Pose]:
    """The camera in the pictures before and after `reference`, one after the other: each is expected to go
    on turning as before, the first as the background moved."""
    moved = background_offsets(samples, reference)
    poses = {reference: start} if reference in spots else {}
    for way in (1, -1):
        pose, last, missed = start, reference, 0
        rate = np.zeros(3)  # turn per frame
        for index in sorted((i for i in spots if (i - reference) * way > 0), key=lambda i: i * way):
            away = abs(index - last)
            guesses = [rate * away]
            if last == reference:
                shift = moved(index)
                guesses.append(np.array([-shift.y, shift.x, 0.0]) / focal)
            tried = [_turned(pose, turns(g[None])[0]) for g in guesses]
            guess = max(tried, key=lambda t: len(view.match(focal, t, grid, spots[index])[0]))
            found: _Pose | None = guess
            for _ in range(2):
                if found is not None:
                    places, seen = view.match(focal, found, grid, spots[index])
                    enough = len(places) >= _FEWEST_CONES and len(set(grid.second[places])) == 2
                    found = (
                        view.fit(focal, guess, grid.places[places], spots[index][seen]) if enough else None
                    )
            if found is None:
                missed += 1
                if missed > _MISSED:
                    break
                continue
            rate = _axis(found.rotation @ pose.rotation.T) / away
            pose, last, missed = found, index, 0
            poses[index] = found
    return poses


def _axis(turn: Matrix) -> Matrix:
    """The axis times the angle of a small turn, the inverse of `turns`."""
    across = np.array([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]]) / 2
    sine = float(np.linalg.norm(across))
    return across if sine < 1e-9 else np.asarray(across * math.asin(min(1.0, sine)) / sine)


@dataclass(frozen=True, slots=True)
class _Joint:
    """All pictures fitted together."""

    focal: float
    poses: dict[int, _Pose]
    grid: _Grid
    error: float
    """Root mean square, pixels, of how far the cones show off their places."""
    ends: tuple[float, float]
    """Metres along the lane of the outermost cones seen."""


def _together(
    view: _View, focal: float, poses: dict[int, _Pose], grid: _Grid, spots: Mapping[int, Matrix]
) -> _Joint | None:
    joint = _Joint(focal, poses, grid, math.inf, (0.0, 0.0))
    for _ in range(_ROUNDS):
        refined = _refined(view, joint, spots)
        if refined is None:
            return None
        joint = refined
    return joint


def _refined(view: _View, joint: _Joint, spots: Mapping[int, Matrix]) -> _Joint | None:
    """`joint` fitted to the cones that show near where it expects them."""
    grid, order = joint.grid, sorted(joint.poses)
    count, gaps = len(order), np.diff(order)[:, None]
    wander = _WANDER * np.sqrt(gaps / np.median(gaps))
    matches = [view.match(joint.focal, joint.poses[i], grid, spots[i]) for i in order]
    picture = np.repeat(np.arange(count), [len(places) for places, _ in matches])
    which = np.concatenate([places for places, _ in matches])
    seen = np.concatenate([spots[i][found] for i, (_, found) in zip(order, matches, strict=True)])
    # Single spots beyond the rows are something else.
    often = np.flatnonzero(np.bincount(which, minlength=len(grid.places)) >= _FEWEST_FRAMES)
    if len(often) < _FEWEST_CONES:
        return None
    # Cones seen rarely hold their pictures' cameras too, but do not tell how far off they stand.
    shared = 2 + len(often)
    number = np.full(len(grid.places), len(often))
    number[often] = np.arange(len(often))
    cone = number[which]
    rotations = np.array([joint.poses[i].rotation for i in order])
    positions = np.array([joint.poses[i].position for i in order])
    places, second = grid.places[which], grid.second[which]

    # Parameters: log of the focal length's change, the second row's shift, how far off each cone stands, a
    # turn and a move per picture.
    def cameras(p: Matrix) -> tuple[Matrix, Matrix]:
        each = p[shared:].reshape(count, 6)
        return turns(each[:, :3]) @ rotations, positions + each[:, 3:]

    def off(p: Matrix) -> Matrix:
        turned, moved = cameras(p)
        stands = np.append(p[2:shared], 0.0)[cone]
        shifted = places + np.outer(second * p[1] + stands, [1.0, 0.0, 0.0])
        local = np.einsum("nij,nj->ni", turned[picture], shifted - moved[picture])
        shown = view.centre + joint.focal * math.exp(p[0]) * local[:, :2] / np.maximum(local[:, 2:], 0.1)
        return np.concatenate(
            [
                ((shown - seen) / _CONE_PIXELS).ravel(),
                (np.diff(moved, axis=0) / wander).ravel(),
                p[2:shared] / _PLACED,
            ]
        )

    # Each cone seen depends on its own picture's camera and place only, each move on two cameras.
    cones, pairs = 2 * len(which), np.arange(count - 1)
    moves = cones + 3 * len(pairs)
    depends = sparse.lil_matrix((moves + len(often), shared + 6 * count), dtype=int)
    depends[:cones, :2] = 1
    for axis in (0, 1):
        known = np.flatnonzero(cone < len(often))
        depends[2 * known + axis, 2 + cone[known]] = 1
        for k in range(6):
            depends[2 * np.arange(len(which)) + axis, shared + 6 * picture + k] = 1
    for axis in range(3):
        for k in (0, 1):
            depends[cones + 3 * pairs + axis, shared + 6 * (pairs + k) + 3 + axis] = 1
    depends[moves + np.arange(len(often)), 2 + np.arange(len(often))] = 1
    start = np.zeros(shared + 6 * count)
    start[2:shared] = (grid.off * np.ones(len(grid.places)))[often]
    p = optimize.least_squares(off, start, jac_sparsity=depends, loss="soft_l1", x_scale="jac", max_nfev=30).x
    turned, moved = cameras(p)
    apart = (off(p)[:cones] * _CONE_PIXELS).reshape(-1, 2)
    along = grid.places[often, 0] + grid.second[often] * p[1]
    off_place = np.zeros(len(grid.places))
    off_place[often] = p[2:shared]
    return _Joint(
        joint.focal * math.exp(p[0]),
        {index: _Pose(turned[k], moved[k]) for k, index in enumerate(order)},
        _Grid(grid.places + np.outer(grid.second * p[1], [1.0, 0.0, 0.0]), grid.second, off_place),
        float(np.sqrt((apart**2).sum(axis=1).mean())),
        (float(along.min()), float(along.max())),
    )


def follow(
    calibration: Calibration,
    rows: Sequence[ConeRow],
    spots: Spots,
    athlete: PoseSequence,
    samples: Sequence[CameraSample],
    lane_width: float,
) -> Calibration | None:
    """`calibration`, made on one picture of a panned clip with the two `rows` of cones, fitted to all
    pictures and with the camera's path; `None` if the cones cannot be followed. `spots` as from
    `search`, `athlete` the runner's poses in the picture, `samples` the background's movement.

    shortcut: the bends of a lens that is not known are not fitted along: the athlete stays near the middle of
    the picture, and it changed their speed by less than 0.5 %.
    """
    lens = calibration.lens

    def straight(points: Sequence[Vector2]) -> Matrix:
        seen = points if lens is None else [lens.straight(p) for p in points]
        return np.array([[p.x, p.y] for p in seen], dtype=np.float64).reshape(-1, 2)

    camera, reference = calibration.camera(), calibration.frame_index
    known = None if camera is None or len(rows) < 2 else _Grid.of(camera, rows, lane_width)
    if camera is None or known is None:
        return None
    grid, places = known
    view = _View(calibration.image_width, calibration.image_height)
    found = {i: straight(seen) for i, seen in spots.items()}
    bases = straight([p for row in rows for p in row.bases])
    start = view.fit(
        camera.focal,
        _Pose(np.array(camera.rotation), np.array(camera.position)),
        places,
        bases,
        _START,
    )
    walked = _walk(view, camera.focal, start, reference, grid, found, samples)
    if len(walked) < _FEWEST_FRAMES:
        return None
    joint = _together(view, camera.focal, walked, grid, found)
    if joint is None or joint.error > _LARGEST_ERROR * view.size.max():
        return None
    poses = straight_poses(athlete, lens)
    reach = _reach(view, joint, poses, _REACH)
    if reach is None:
        return None
    # The calibration's points are the outermost places of the rows in the picture nearest the reference that
    # shows two of each: the ends of a long row may lie behind that camera.
    for first in sorted(joint.poses, key=lambda i: abs(i - reference)):
        corners = _corners(view, joint, joint.poses[first])
        if corners is not None:
            break
    else:
        return None
    points = [Vector2(float(x), float(y)) for x, y in view.shows(joint.focal, joint.poses[first], corners)]
    return Calibration(
        CalibrationSource.LANES,
        tuple(points if lens is None else map(lens.bent, points)),
        tuple(Vector2(float(x), float(y)) for x, y, _ in corners),
        first,
        calibration.image_width,
        calibration.image_height,
        calibration.recorded,
        joint.focal,
        lane_width,
        lens=lens,
        path=_path(view, joint, samples, athlete),
        reach=reach,
        between=_reach(view, joint, poses, 0.0),
    )


def _corners(view: _View, joint: _Joint, pose: _Pose) -> Matrix | None:
    """The outermost places of both rows between the outermost cones that `pose` shows; `None` without two in
    each."""
    places = joint.grid.places
    shown = view.shows(joint.focal, pose, places)
    seen = (shown > 0).all(axis=1) & (shown < view.size).all(axis=1)
    seen &= (places[:, 0] > joint.ends[0] - 0.5) & (places[:, 0] < joint.ends[1] + 0.5)
    corners = []
    for number in (0, 1):
        row = places[seen & (joint.grid.second == number)]
        if len(row) < 2:
            return None
        corners += [row[0], row[-1]]
    return np.array(corners)


def _path(
    view: _View, joint: _Joint, samples: Sequence[CameraSample], athlete: PoseSequence
) -> tuple[CameraSample, ...]:
    """The camera's way as `camera.CameraTracker` tells it, from the first picture with the cones on. Before
    and after them it goes on as the background moved: good enough for angles, not for lengths."""
    lens = np.array([[joint.focal, 0, view.centre[0]], [0, joint.focal, view.centre[1]], [0, 0, 1]])

    def ground(pose: _Pose) -> Matrix:
        return np.asarray(lens @ pose.rotation @ np.column_stack([np.eye(3)[:, :2], -pose.position]))

    order = sorted(joint.poses)
    origin = np.linalg.inv(ground(joint.poses[order[0]]))
    start = joint.poses[order[0]].rotation

    def sample(index: int, matrix: Matrix, x: float, y: float) -> CameraSample:
        matrix = matrix / np.cbrt(np.linalg.det(matrix))
        return CameraSample(index, x, y, 0.0, tuple(float(v) for v in matrix.flat))

    path = []
    for index in order:
        ahead = joint.poses[index].rotation @ start.T @ np.array([0.0, 0.0, 1.0])
        x, y = joint.focal * ahead[:2] / max(float(ahead[2]), 0.1)
        path.append(sample(index, ground(joint.poses[index]) @ origin, float(x), float(y)))

    frames = {athlete.frames[0].index, athlete.frames[-1].index, *(s.frame_index for s in samples)}

    def beyond(end: CameraSample, indices: Sequence[int]) -> list[CameraSample]:
        moved = background_offsets(samples, end.frame_index)
        followed = ground_moves(samples, end.frame_index, float(view.size[0]))
        at = np.array(end.ground).reshape(3, 3)
        found = []
        for index in indices:
            shift = moved(index)
            if followed is not None:
                step = followed(index)
            else:  # a camera that only turns
                step = (
                    lens @ turns(np.array([[-shift.y, shift.x, 0.0]]) / joint.focal)[0] @ np.linalg.inv(lens)
                )
            found.append(sample(index, step @ at, end.x + shift.x, end.y + shift.y))
        return found

    before = beyond(path[0], sorted(i for i in frames if i < order[0]))
    after = beyond(path[-1], sorted(i for i in frames if i > order[-1]))
    return (*before, *path, *after)


def _reach(view: _View, joint: _Joint, athlete: PoseSequence, beyond: float) -> tuple[int, int] | None:
    """The first and last frame in which the athlete runs beside the cones, or up to `beyond` metres from the
    outermost ones."""
    order = np.array(sorted(joint.poses))
    middle = float(np.mean(sorted(set(joint.grid.places[:, 1]))))
    inside = []
    for frame in athlete.frames:
        hip = None if frame.pose is None else frame.pose.hip_center
        if hip is None or not order[0] <= frame.index <= order[-1]:
            continue
        # Between two pictures looked at the nearer one's camera is near enough.
        pose = joint.poses[int(order[np.abs(order - frame.index).argmin()])]
        ray = np.array([*((np.array([hip.x, hip.y]) - view.centre) / joint.focal), 1.0]) @ pose.rotation
        way = (middle - pose.position[1]) / ray[1] if abs(ray[1]) > 1e-9 else -1.0
        along = pose.position[0] + way * ray[0]
        if way > 0 and joint.ends[0] - beyond <= along <= joint.ends[1] + beyond:
            inside.append(frame.index)
    return (min(inside), max(inside)) if inside else None
