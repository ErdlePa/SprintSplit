import dataclasses
import itertools
from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from sprintsplit.core import autocalibration
from sprintsplit.core.autocalibration import calibrate
from sprintsplit.core.calibration import Calibration, CalibrationSource, body_height_pixels
from sprintsplit.core.conefit import beside_row, calibrate_from_cones
from sprintsplit.core.cones import ConeRow, find_cones
from sprintsplit.core.errors import InvalidDataError
from sprintsplit.core.events import Contact, EventKind, KeyframeEvent
from sprintsplit.core.features import CalibrationFeatures
from sprintsplit.core.geometry import Rect2, Vector2
from sprintsplit.core.heightcheck import accuracy_percent, check_heights, contact_time_error
from sprintsplit.core.kinematics import JointAngles, RunningDirection
from sprintsplit.core.lanes import LaneFit, LaneFitQuality, fit_lanes, sort_lines
from sprintsplit.core.lens import Lens
from sprintsplit.core.lines import find_lines
from sprintsplit.core.linetrace import Ridges, lines_across, track_lines
from sprintsplit.core.model import Joint, PoseCandidate, Side
from sprintsplit.core.modes import RunMode
from sprintsplit.core.perspective import PinholeCamera, SideView, side_view
from sprintsplit.core.placement import place
from tests.core.synthetic import SyntheticRunner, oblique_camera, seen, with_poses

# A lane section of 1.22 m x 5 m on the ground, seen from the side and above: the far edge is shorter.
WORLD = (Vector2(0, 0), Vector2(5, 0), Vector2(5, 1.22), Vector2(0, 1.22))
IMAGE = (Vector2(200, 150), Vector2(1700, 160), Vector2(1450, 420), Vector2(420, 415))


def homography(image: tuple[Vector2, ...], world: tuple[Vector2, ...] = WORLD) -> Calibration:
    return Calibration(CalibrationSource.LANES, image, world, 3, 1920, 1080)


def test_calibration_measures_distances_with_their_uncertainty() -> None:
    exact = homography(IMAGE)
    for image, world in zip(IMAGE, WORLD, strict=True):
        assert exact.to_world(image).distance_to(world) < 1e-6
    assert exact.reprojection_error < 1e-6
    # More points of the same plane, set a pixel off: close, and the error estimate says by how much.
    more = (Vector2(2.5, 0), Vector2(2.5, 1.22), Vector2(1, 0.6), Vector2(4, 0.6))
    noise = np.random.default_rng(1).normal(0, 1, (8, 2))
    clicked = tuple(
        exact.to_image(w) + Vector2(*n) for w, n in zip(WORLD + more, noise.tolist(), strict=True)
    )
    noisy = homography(clicked, WORLD + more)
    assert noisy.distance(IMAGE[0], IMAGE[1]) == pytest.approx(5, abs=0.03)
    assert 0.0005 < noisy.relative_uncertainty < 0.02

    scale = Calibration.scale(Vector2(100, 200), Vector2(600, 200), 5, 0, 1920, 1080, "2026-12-01T10:00:00Z")
    assert scale.distance(Vector2(0, 0), Vector2(30, 40)) == pytest.approx(0.5)
    assert scale.to_world(Vector2(100, 300)).y == pytest.approx(1)  # y stays up
    assert scale.relative_uncertainty == pytest.approx(2**0.5 / 500)
    assert Calibration.from_dict(scale.to_dict()) == scale
    assert Calibration.from_dict(exact.to_dict()) == exact

    grid = exact.grid()
    assert len(grid) == 9  # x = 0..5 and y = 0, 1, 1.22
    assert grid[0][0].distance_to(IMAGE[0]) < 1e-6
    assert grid[-1][1].distance_to(IMAGE[2]) < 1e-6
    assert scale.grid() == ()

    # A runner with thigh and shank in human proportion to 1.80 m at 400 px/m; the trunk is not.
    pixels = 1.8 * 400
    runner = SyntheticRunner(thigh_length=0.245 * pixels, shank_length=0.246 * pixels)
    estimated = Calibration.body_height(body_height_pixels(runner.sequence()), 1.8, 0, 1920, 1080)
    assert estimated.distance(Vector2(0, 0), Vector2(400, 0)) == pytest.approx(1, rel=0.03)
    assert estimated.relative_uncertainty == 0.07
    assert Calibration.from_dict(estimated.to_dict()) == estimated

    invalid_inputs: tuple[Callable[[], object], ...] = (
        lambda: Calibration.scale(Vector2(1, 1), Vector2(1, 1), 5, 0, 1920, 1080),
        lambda: Calibration.scale(Vector2(1, 1), Vector2(9, 1), float("nan"), 0, 1920, 1080),
        lambda: homography(IMAGE[:3], WORLD[:3]),
        lambda: homography((IMAGE[0], IMAGE[1], Vector2(950, 155), IMAGE[3])),  # three on a line
        lambda: homography(IMAGE, (WORLD[0], WORLD[1], WORLD[3], WORLD[2])),  # two swapped
        lambda: dataclasses.replace(scale, image_width=0),
        # As from a damaged file: coincident points must be rejected on loading, not fail later.
        lambda: dataclasses.replace(scale, image_points=(Vector2(1, 1), Vector2(1, 1))),
        lambda: dataclasses.replace(estimated, image_points=(Vector2(1, 1), Vector2(1, 1))),
        lambda: dataclasses.replace(scale, world_points=(Vector2(1, 1), Vector2(1, 1))),
        lambda: Calibration.body_height(100, 0, 0, 1920, 1080),
        # So flat that a point set a pixel off no longer determines the plane.
        lambda: homography((Vector2(100, 100), Vector2(900, 100), Vector2(880, 100.9), Vector2(120, 100.9))),
    )
    for invalid in invalid_inputs:
        with pytest.raises(InvalidDataError):
            invalid()


def test_camera_behind_the_ground_measures_on_the_athletes_plane() -> None:
    camera = oblique_camera()
    corners = [seen(camera, w.x, w.y) for w in WORLD]
    found = homography(tuple(corners)).camera()
    assert found is not None
    assert found.focal == pytest.approx(1500, rel=1e-3)
    assert found.position == pytest.approx((7.5, -7.0, 1.3), abs=1e-3)

    # The runner (600 px per metre, the lower ankle on the ground) in the middle of the lane, the left leg
    # 8 cm nearer the camera, the right one 8 cm farther, filmed obliquely: on the plane the angles and
    # positions are those of the runner, in the picture they are not.
    runner = SyntheticRunner().sequence()
    across = {j: 0.61 + (-0.08 if side is Side.LEFT else 0.08) for side in Side for j in Joint.leg(side)}
    frames = []
    for frame in runner.frames:
        assert frame.pose is not None
        ground = min(frame.pose.joints[Joint.ankle(side)].position.y for side in Side)
        joints = {
            j: dataclasses.replace(
                k,
                position=seen(camera, k.position.x / 600, across.get(j, 0.61), (k.position.y - ground) / 600),
            )
            for j, k in frame.pose.joints.items()
        }
        frames.append(dataclasses.replace(frame, pose=PoseCandidate(joints)))
    image = dataclasses.replace(runner, frames=tuple(frames))
    view = side_view(image, found, 0)
    assert view is not None
    assert view.direction is RunningDirection.RIGHTWARD
    assert view.lane == pytest.approx(0.61, abs=0.02)
    # With the lane lines known the plane is the middle of the lane the feet are in, however they land.
    centred = side_view(image, found, 0, lane_width=1.22)
    assert centred is not None
    assert centred.lane == pytest.approx(0.61)
    # What a leg's own plane shows, as it lies on the lane's (the block's foot spacing).
    apart = dataclasses.replace(view, depths={Side.LEFT: view.lane + 0.4, Side.RIGHT: view.lane})
    point = Vector2(900, 300)
    nearer, on_lane = (found.on_plane(point, view.lane + d) for d in (0.4, 0.0))
    assert nearer is not None
    assert on_lane is not None
    assert apart.on_lane(nearer, Side.LEFT).distance_to(on_lane) < 1e-9
    # Put farther away (where the body height says), the same runner comes out taller.
    farther = side_view(image, found, 0, plane=view.lane + 0.6)
    assert farther is not None
    assert farther.lane == pytest.approx(view.lane + 0.6)
    assert body_height_pixels(farther.poses) > body_height_pixels(view.poses)
    # The height check measures the runner alike all along their way, and taller on the farther plane.
    measured = [check_heights(image, v.poses) for v in (view, farther)]
    assert measured[0] is not None
    assert measured[1] is not None
    assert len(measured[0].regions) > 1
    assert max(measured[0].regions) / min(measured[0].regions) < 1.03
    assert measured[1].height > measured[0].height
    assert measured[0].error(measured[0].height) < 0.02
    given = ((240, 0), (199.8, 0), (190, 0), (120, 0), (60, 0), (240, 0.03), (120, 0.03), (240, 2))  # fps
    assert [accuracy_percent(*g) for g in given] == [100, 100, 99, 99, 95, 97, 97, 0]
    assert contact_time_error(120) == pytest.approx(0.0034, abs=1e-4)
    # A knee found in the wrong place in every third frame: its impossible bones do not count.
    broken, knee = {}, Joint.LEFT_KNEE
    for i, frame in enumerate(view.poses.frames):
        if i % 3 == 0 and frame.pose is not None:
            off = dataclasses.replace(k := frame.pose.joints[knee], position=k.position + Vector2(0.45, 0.45))
            broken[i] = frame.pose.replacing(knee, off)
    steady = check_heights(image, with_poses(view.poses, broken))
    assert steady is not None
    assert steady.height == pytest.approx(measured[0].height, rel=0.03)
    # Measured in the middle of their lane, the feet the step width apart, running to the right the left one
    # farther from the camera.
    plain = side_view(image, found, 0, lane_width=1.22, step_width=0.03)
    placed = place(image, found, 0, (), 1.22, RunMode.TOP_SPEED)
    assert plain is not None
    assert placed is not None
    assert placed.lane == pytest.approx(0.61)
    assert placed.depths[Side.LEFT] - placed.depths[Side.RIGHT] == pytest.approx(0.03)

    # With a ground contact the plane is where the toe is planted, 2 cm above the ground.
    def planted(*toes: tuple[float, float]) -> SideView:
        frames, contacts = list(image.frames), []
        for n, (x, y) in enumerate(toes):
            at = 10 + 20 * n
            for i in range(at, at + 9):
                pose = frames[i].pose
                assert pose is not None
                on_toe = dataclasses.replace(
                    pose.joints[Joint.ankle(Side.LEFT)], position=seen(found, x, y, 0.02)
                )
                frames[i] = dataclasses.replace(
                    frames[i], pose=PoseCandidate({**pose.joints, Joint.big_toe(Side.LEFT): on_toe})
                )
            ends = ((EventKind.TOUCHDOWN, frames[at]), (EventKind.TOE_OFF, frames[at + 8]))
            contacts.append(Contact(*(KeyframeEvent(k, Side.LEFT, f.time, f.index) for k, f in ends)))
        standing = dataclasses.replace(image, frames=tuple(frames))
        stood = place(standing, found, 0, (), 1.22, RunMode.TOP_SPEED, contacts, bow=0.0)
        assert stood is not None
        return stood

    assert planted((3.0, 0.82)).lane == pytest.approx(0.82, abs=0.01)
    # Running aslant through the lane, somebody measures as tall and as fast on either side of the picture,
    # also with one footprint found in the wrong place.
    aslant = planted((-2, 0.4), (1, 0.5), (4, 0.6), (7, 0.7), (10, 0.8))
    astray = planted((-2, 0.4), (1, 0.5), (4, 1.6), (7, 0.7), (10, 0.8))
    for stood in (aslant, astray):
        ends = [stood.camera.on_plane(seen(found, x, y, 1.0), stood.lane) for x, y in ((-2, 0.4), (10, 0.8))]
        assert ends[0] is not None
        assert ends[1] is not None
        assert ends[1].y / ends[0].y == pytest.approx(1, abs=0.025)  # 0.06 off on a straight plane
        assert ends[1].x - ends[0].x == pytest.approx(12, rel=0.01)
    worst = 0.0
    for true, flat, pictured in zip(runner.frames, view.poses.frames, image.frames, strict=True):
        assert true.pose is not None
        assert flat.pose is not None
        assert pictured.pose is not None
        knees = [JointAngles(p, RunningDirection.RIGHTWARD).knee(Side.LEFT) for p in (true.pose, flat.pose)]
        assert knees[1] == pytest.approx(knees[0], abs=0.5)
        toes = [p.position(Joint.ankle(Side.LEFT)) for p in (true.pose, flat.pose)]
        assert toes[0] is not None
        assert toes[1] is not None
        assert toes[1].x == pytest.approx(toes[0].x / 600, abs=0.02)
        image_knee = JointAngles(pictured.pose, RunningDirection.RIGHTWARD).knee(Side.LEFT)
        worst = max(worst, abs((image_knee or 0) - (knees[0] or 0)))
    assert worst > 5


COLOURS = ((120, 215, 135), (230, 210, 40), (225, 125, 80), (235, 130, 165), (125, 115, 165))


def pixel(camera: PinholeCamera, x: float, y: float) -> tuple[int, int]:
    """Row and column of a point on the ground."""
    point = seen(camera, x, y)
    return 1080 - round(point.y), round(point.x)


def paint_line(
    picture: NDArray[np.uint8], camera: PinholeCamera, start: tuple[float, float], end: tuple[float, float]
) -> None:
    for s in np.linspace(0, 1, 6000):
        point = camera.project(start[0] + s * (end[0] - start[0]), start[1] + s * (end[1] - start[1]), 0)
        if point is not None and 3 <= point.x < 1917 and 3 <= point.y < 1077:
            row, column = 1080 - round(point.y), round(point.x)
            picture[row - 2 : row + 3, column - 2 : column + 3] = 240


def track_picture(camera: PinholeCamera) -> NDArray[np.uint8]:
    """Lines of four lanes and a start line as the camera sees them, on a grainy red track, with a railing
    above it. Cones of mixed colours every metre on the farthest line (one hidden, a stray one between two),
    others a lane nearer, and small specks in a row behind."""
    grain = np.random.default_rng(2).normal(0, 12, (1080, 1920, 3))
    picture: NDArray[np.uint8] = (grain + np.array([170, 80, 65])).clip(0, 255).astype(np.uint8)
    for y in (0, 1.22, 2.44, 3.66):
        paint_line(picture, camera, (-20, y), (40, y))
    paint_line(picture, camera, (5, -1), (5, 6))
    picture[60:64] = 250
    far = [(x, 3.66, COLOURS[x % 5]) for x in range(-2, 9) if x != 3]
    for x, y, colour in [*far, (4.5, 3.66, COLOURS[1]), *((x, 2.44, COLOURS[-x % 5]) for x in range(5))]:
        row, column = pixel(camera, x, y)
        for up in range(14):
            half = 6 - up * 6 // 14
            picture[row - up, column - half : column + half + 1] = colour
    for k in range(9):
        row, column = pixel(camera, k / 4, 5.5)
        picture[row - 3 : row + 1, column - 1 : column + 2] = COLOURS[4]
    return picture


def test_cones_and_lane_lines_give_camera_and_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    camera = oblique_camera()
    picture = track_picture(camera)

    def ten_metres(calibration: Calibration | None) -> bool:
        assert calibration is not None
        measured = calibration.distance(seen(camera, 0, 0.61), seen(camera, 10, 0.61))
        return bool(measured == pytest.approx(10, rel=0.02))

    foot = seen(camera, 3, 2.44)  # the foot of one cone is hidden behind white
    row, column = pixel(camera, 3, 2.44)
    picture[row - 8 : row + 2, column - 8 : column + 9] = 240
    cones, second = find_cones(picture)
    assert cones is not None
    assert cones.steps == (0, 1, 2, 3, 4, 6, 7, 8, 9, 10)
    assert second is not None
    assert second.steps == (0, 1, 2, 3, 4)
    assert second.bases[3].distance_to(foot) < 3  # its foot where the others' height puts it
    # Cones every half metre, joined by a yellowish line: the athlete's size tells which are a metre apart.
    closer = picture.copy()
    closer[(picture == 240).all(axis=2)] = (250, 215, 150)
    for x in range(-2, 9):
        row, column = pixel(camera, x + 0.5, 3.66)
        closer[row - 13 : row + 1, column - 4 : column + 5] = COLOURS[x % 5]
    metre = seen(camera, 3, 3.66).distance_to(seen(camera, 4, 3.66))
    halves = find_cones(closer, athlete_height=1.7 * metre)[0]
    assert halves is not None
    assert len(halves.bases) >= 8
    apart = halves.bases[0].distance_to(halves.bases[-1]) / halves.steps[-1]
    assert apart == pytest.approx(metre, rel=0.15)
    # Somebody big beside the end cone, a shoe where the next one would be: only the cone counts, unless
    # their box cuts through it.
    end, shoe = max(cones.bases, key=lambda b: b.x), seen(camera, 9, 3.66)
    shod = picture.copy()
    row, column = pixel(camera, 9, 3.66)
    shod[row - 13 : row + 1, column - 4 : column + 5] = COLOURS[0]
    person = Rect2(end.x + 15, end.y - 200, shoe.x + 60, end.y + 600)
    for box, missing in ((person, set()), (dataclasses.replace(person, min_x=end.x), {end})):
        beside = find_cones(shod, [box], athlete_height=1.7 * metre)[0]
        assert beside is not None
        assert set(beside.bases) == set(cones.bases) - missing

    # The lane lines alone, and the cones with the lines beside them, tell the same camera.
    lines = find_lines(picture, ground=cones.top + 30)
    found = sort_lines(lines, (seen(camera, 0, 0.61), seen(camera, 10, 0.61)))
    assert len(found.lanes) >= 3
    assert len(found.across) >= 1
    fit = fit_lanes(found, (), 1.22, 1920, 1080, 0, lanes_apart=1)
    assert fit.quality is LaneFitQuality.GOOD
    assert ten_metres(fit.calibration)
    assert fit.calibration is not None
    lens = fit.calibration.camera()
    assert lens is not None
    assert (lens.focal, lens.position[2]) == pytest.approx((1500, 1.3), rel=0.03)
    coned = calibrate_from_cones(cones, beside_row(picture, cones, lines), 1.22, 1920, 1080, 0)
    assert ten_metres(coned.calibration)
    # So do two rows of cones without lines: each cone stands opposite one of the other row.
    paired = calibrate_from_cones(cones, (), 1.22, 1920, 1080, 0, second=second)
    assert paired.calibration is not None
    across = paired.calibration.distance(seen(camera, 0, 0), seen(camera, 0, 3.66))
    assert across == pytest.approx(3.66, rel=0.03)

    # Lane lines beyond a strip of infield are another track's: left out where a second row tells the depth.
    parted = picture.copy()
    for along in np.linspace(-20, 40, 6000):
        for y in np.linspace(1.6, 2.05, 40):
            point = camera.project(along, y, 0)
            if point is not None and 0 <= point.x < 1919 and 1 <= point.y < 1080:
                parted[1080 - round(point.y), round(point.x)] = (150, 185, 125)
    assert beside_row(picture, cones, lines, second) == beside_row(picture, cones, lines)
    assert set(beside_row(parted, cones, lines, second)) < set(beside_row(parted, cones, lines))

    # Followed through the picture: the lane lines from edge to edge, and a line painted across them, but not
    # in somebody's box.
    def project(x: float, y: float) -> Vector2 | None:
        return camera.project(x, y, 0)

    paint_line(picture, camera, (6.5, -0.6), (6.5, 3.6))
    ridges = Ridges.of(picture)
    traced = track_lines(ridges, project, 1.22, (0, 2))
    assert len(traced.lanes) >= 3
    assert traced.bow == pytest.approx(0, abs=0.3)
    crossing = lines_across(ridges, project, 1.22, (0, 2), traced.lanes)
    assert any(abs(paired.calibration.to_world(line.start).x - 8.5) < 0.2 for line in crossing)
    everywhere = [Rect2(0, 0, 1920, 1080)]
    assert not lines_across(ridges, project, 1.22, (0, 2), traced.lanes, everywhere)
    crossed = calibrate_from_cones(cones, traced.lanes, 1.22, 1920, 1080, 0, across=crossing)
    assert ten_metres(crossed.calibration)
    features = CalibrationFeatures(0, cones, (*traced.lanes, *crossing), (), cross_lines=crossing, bow=0.1)
    assert CalibrationFeatures.from_dict(features.to_dict()) == features

    # Bent by a lens that is known, the same picture gives the same distances, everywhere in it.
    athlete, glass = SyntheticRunner().sequence(), Lens(0.054, -0.037, 1920, 1080)
    rows = [ConeRow(tuple(map(glass.bent, r.bases)), r.steps) for r in (cones, second)]
    shown = CalibrationFeatures(0, rows[0], (), (), focal=1500, second_cones=rows[1], lens=glass)
    unbent = calibrate(shown, athlete, (), (), 1.22).calibration
    assert unbent is not None
    for metre_mark in (-1, 4, 9):
        one, two = (glass.bent(seen(camera, metre_mark + step, 3.05)) for step in (0, 1))
        assert unbent.distance(one, two) == pytest.approx(1, rel=0.01)
        assert unbent.to_image(unbent.to_world(one)).distance_to(one) < 1e-3

    # Where both disagree the cones win, unless their fit fails or measures the athlete as tall as a house.
    lanes = LaneFit(homography(IMAGE), LaneFitQuality.GOOD, found)
    monkeypatch.setattr(autocalibration, "calibrate_from_lanes", lambda *a, **k: lanes)
    features = CalibrationFeatures(0, cones, tuple(lines), ())
    failed = dataclasses.replace(coned, calibration=None)
    for cone_fit, height, method in ((coned, 1.95, "cones"), (coned, 31.0, "lanes"), (failed, 1.8, "lanes")):
        heights = itertools.chain([height], itertools.repeat(1.8))
        monkeypatch.setattr(autocalibration, "_measured_height", lambda *a, h=heights: next(h))
        monkeypatch.setattr(autocalibration, "calibrate_from_cones", lambda *a, fit=cone_fit, **k: fit)
        assert calibrate(features, athlete, (), (), 1.22, body_height=1.8).method == method
