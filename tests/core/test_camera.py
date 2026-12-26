import dataclasses
import math

import numpy as np
from numpy.typing import NDArray

from sprintsplit.core.camera import IDENTITY, CameraSample, CameraTracker, _homography, camera_moved
from sprintsplit.core.geometry import Rect2, Vector2
from sprintsplit.core.perspective import PinholeCamera, ground_mapping, plane_mapping
from tests.core.synthetic import oblique_camera, seen

WIDTH, HEIGHT = 960, 540


def test_camera_motion_is_told_from_motion_in_the_picture() -> None:
    rng = np.random.default_rng(7)
    coarse = rng.integers(0, 255, (100, 160)).astype(np.float64)
    scene = np.kron(coarse, np.ones((8, 8)))  # 1280 x 800 with structure of 8 px

    def view(x: float, y: float, scale: float = 1.0) -> NDArray[np.uint8]:
        """The scene seen from (x, y), with a person walking through it."""
        columns = (160 + x + (np.arange(WIDTH) - WIDTH / 2) / scale + WIDTH / 2).astype(int)
        rows = (130 + y + (np.arange(HEIGHT) - HEIGHT / 2) / scale + HEIGHT / 2).astype(int)
        gray = scene[np.ix_(rows, columns)] + rng.normal(0, 3, (HEIGHT, WIDTH))
        return np.repeat(np.clip(gray, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)

    def track(views: list[tuple[float, float, float]]) -> CameraTracker:
        tracker = CameraTracker()
        for i, (x, y, scale) in enumerate(views):
            left = 20 * (i % 20)
            image = view(x, y, scale)
            image[200:500, left : left + 120] = 20  # the athlete, y down
            tracker.add(6 * i, image, [Rect2(left, HEIGHT - 500, left + 120, HEIGHT - 200)])
        return tracker

    def moved(tracker: CameraTracker) -> bool:
        return camera_moved(tracker.samples, WIDTH, 0.01, 0.01)

    assert not moved(track([(0, 0, 1)] * 8))
    # Panning right by 12 px a sample: the background moves left.
    panned = track([(12 * i, 0, 1) for i in range(8)])
    assert moved(panned)
    assert abs(panned.samples[-1].x + 84) < 4
    assert abs(panned.samples[-1].y) < 4
    assert moved(track([(0, 8 * (i % 2) * 2, 1) for i in range(8)]))  # shaking
    zoomed = track([(0, 0, 1 + 0.01 * i) for i in range(6)])
    assert moved(zoomed)
    assert abs(zoomed.samples[-1].zoom - 0.05) < 0.015
    creeping = track([(i, 0, 1) for i in range(30)])  # small shifts must not add up wrongly
    assert abs(creeping.samples[-1].x + 29) < 2
    plain = CameraTracker()
    for i in range(8):
        image = np.clip(rng.normal(128, 3, (HEIGHT, WIDTH)), 0, 255).astype(np.uint8)
        image[200:500, 60 * i : 60 * i + 120] = 30
        box = Rect2(60 * i, HEIGHT - 500, 60 * i + 120, HEIGHT - 200)
        plain.add(i, np.repeat(image[:, :, None], 3, axis=2), [box])
    assert not moved(plain)
    flat = CameraTracker()
    for i in range(3):
        flat.add(i, np.full((HEIGHT, WIDTH, 3), 90, np.uint8))
    assert not moved(flat)  # nothing to hold on to: no motion invented

    # A camera turning about itself: the ground changes its perspective, not just its place, and is followed.
    focal = 700.0
    lens = np.array([[focal, 0, WIDTH / 2], [0, focal, HEIGHT / 2], [0, 0, 1]])

    def turn(angle: float) -> NDArray[np.float64]:
        """Picture of the first view (rows down) to that of the turned one."""
        c, s = math.cos(angle), math.sin(angle)
        tilt = math.radians(10)  # looking down at the ground
        down = np.array(
            [[1, 0, 0], [0, math.cos(tilt), -math.sin(tilt)], [0, math.sin(tilt), math.cos(tilt)]]
        )
        pan = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        return np.asarray(lens @ down @ pan @ down.T @ np.linalg.inv(lens))

    columns, rows = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    pixels = np.stack([columns.ravel(), rows.ravel(), np.ones(columns.size)])
    turning = CameraTracker()
    angles = [0.015 * i for i in range(10)]
    for i, angle in enumerate(angles):
        x, y, w = np.linalg.inv(turn(angle)) @ pixels
        at = (np.clip(y / w + 130, 0, 799).astype(int), np.clip(x / w + 160, 0, 1279).astype(int))
        gray = np.clip(scene[at].reshape(HEIGHT, WIDTH) + rng.normal(0, 3, (HEIGHT, WIDTH)), 0, 255)
        turning.add(6 * i, np.repeat(gray.astype(np.uint8)[:, :, None], 3, axis=2))
    forward = ground_mapping(turning.samples, 0, WIDTH, forward=True)
    assert forward is not None
    last = turning.samples[-1]
    for point in (Vector2(100, 100), Vector2(860, 120), Vector2(480, 270), Vector2(150, 440)):
        x, y, w = turn(angles[-1]) @ np.array([point.x, HEIGHT - point.y, 1.0])
        assert forward(point, last.frame_index).distance_to(Vector2(x / w, HEIGHT - y / w)) < 1.5
    assert CameraSample.from_dict(last.to_dict()) == last
    assert ground_mapping(track([(0, 0, 1)] * 4).samples, 0, WIDTH) is None  # a camera at rest keeps its view
    # One sample without the ground is bridged; a picture lost for good leaves nothing followed.
    bridged = [dataclasses.replace(s, ground=None) if i == 4 else s for i, s in enumerate(turning.samples)]
    assert ground_mapping(bridged, 0, WIDTH) is not None
    noise = rng.integers(0, 255, (5, HEIGHT, WIDTH, 3)).astype(np.uint8)
    for i, image in enumerate(noise):
        turning.add(60 + 6 * i, image)
    assert all(s.ground is None for s in turning.samples)

    camera = oblique_camera()
    # Held in the hand, the camera turns 6° and moves 25 cm along the lane: from how the ground moved, the
    # runner's plane is followed too, although it moves otherwise.
    c, s = math.cos(math.radians(6)), math.sin(math.radians(6))
    turned = np.array(camera.rotation) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    position = (camera.position[0] + 0.25, camera.position[1] + 0.05, camera.position[2] + 0.02)
    after = PinholeCamera(camera.focal, camera.centre, tuple(map(tuple, turned.tolist())), position)
    spots = [(x, y) for x in (5.0, 7.0, 9.0) for y in (-1.0, 1.0, 3.0)]
    shown = [np.array([[p.x, p.y] for x, y in spots for p in [seen(lens, x, y)]]) for lens in (camera, after)]
    matrix = _homography(*shown)
    assert matrix is not None
    samples = [
        CameraSample(0, 0, 0, 0, IDENTITY),
        CameraSample(6, -80, 0, 0, tuple(matrix.flatten().tolist())),
    ]
    on_plane = plane_mapping(samples, 0, camera, 0.61, forward=True)
    on_ground = ground_mapping(samples, 0, 1920, forward=True)
    assert on_plane is not None
    assert on_ground is not None
    for x, z in ((6.0, 0.0), (7.0, 1.0), (8.0, 1.8)):
        expected = seen(after, x, 0.61, z)
        assert on_plane(seen(camera, x, 0.61, z), 6).distance_to(expected) < 0.5
        if z > 0:  # the ground's homography misses points above the ground
            assert on_ground(seen(camera, x, 0.61, z), 6).distance_to(expected) > 5
