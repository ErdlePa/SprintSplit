"""The plane the athlete is measured on.

It lies where across their lane their toes are on the ground during their contacts, without contacts in the
middle of their lane; their feet a typical distance apart on either side of it. Their height in the profile
takes no part, and checks the result (`heightcheck`).

Nobody runs quite along the lane lines: a sprinter crossing the lane by 35 cm on their way through the
picture is nearer the camera on one side, and seemed 4 % faster and 6 % taller there than on the other. At top
speed the plane therefore lies as slanted in the lane as their footprints. That takes knowing how the lens
bends the lane lines: 3 pixels are 30 cm across the lane for a low camera, and with more footprints on one
side of the picture they pass for a slant. Without knowing it the plane stays straight.

The depth is not adjusted along their way to make them measure the same height everywhere: their legs look
a few per cent longer running away from the camera than coming towards it, which taken for depth made
the same sprinter 10–15 % slower on one side of the picture than on the other.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import statistics
from collections.abc import Sequence
from collections.abc import Set as AbstractSet

import numpy as np
from numpy.typing import NDArray
from scipy import optimize

from sprintsplit.core.calibration import Calibration
from sprintsplit.core.camera import CameraSample
from sprintsplit.core.edges import body_at_edge
from sprintsplit.core.events import Contact
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.identity import Same
from sprintsplit.core.model import Joint, PoseSequence, Side
from sprintsplit.core.modes import RunMode
from sprintsplit.core.perspective import (
    PinholeCamera,
    SideView,
    athlete_lane,
    ground_mapping,
    side_view,
    unpanned,
)

STEP_WIDTHS = {RunMode.TOP_SPEED: 0.03, RunMode.BLOCK_START: 0.15}
"""Metres between the feet across the lane.

At top speed sprinters' feet land about 1.5 cm to either side of their midline (Arellano et al. 2015,
doi:10.1371/journal.pone.0115637). Out of the blocks the first two land 31–39 cm apart and they close in
over some fourteen steps; over the steps of a start clip 15 cm measures the test athletes most evenly.
"""

_TOE_HEIGHT = 0.02
"""Metres above the ground at which the pose model puts the big toe of a planted foot (fitted on the test
clips). Taken to be on the ground, a low camera would see it tens of centimetres too far away."""
_FOOTPRINT = 0.1
"""Metres a footprint may seem off its place across the lane (measured: 0.09-0.13)."""
_USUAL_SLANT = 0.015
"""Metres across the lane per metre along it by which sprinters usually leave its direction (what five runs
showed beyond the footprints' scatter): with few or scattered footprints the plane stays nearly straight."""
_FEWEST_FOOTPRINTS = 3


def _footprints(
    sequence: PoseSequence,
    camera: PinholeCamera,
    reference: int,
    samples: Sequence[CameraSample],
    contacts: Sequence[Contact],
    cut: AbstractSet[int],
    bow: float,
) -> list[tuple[Side, float, float]]:
    """Where the toes are, along and across the lane (world x and y), in the middle half of each of the
    `contacts`, when the foot is planted. `bow`: `Calibration.bow`, taken out."""
    back = ground_mapping(samples, reference, 2 * camera.centre.x) or unpanned(
        samples, reference, camera.focal, camera.centre
    )
    poses = {f.index: f.pose for f in sequence.frames if f.pose is not None and f.index not in cut}
    along, across, height = camera.position
    found = []
    for contact in contacts:
        if contact.side is None:
            continue
        first, last = contact.touchdown.frame_index, contact.toe_off.frame_index
        quarter = (last - first) // 4
        xs, ys = [], []
        for index in range(first + quarter, last - quarter + 1):
            pose = poses.get(index)
            toe = None if pose is None else pose[Joint.big_toe(contact.side)]
            if toe is None or toe.is_interpolated:  # filled in, it tells no place
                continue
            seen = back(toe.position, index)
            # The straight lines the camera was fitted to run through the middle of the bent ones.
            aside = (seen.x / camera.centre.x - 1) ** 2 - 1 / 3
            ray = camera.ray(Vector2(seen.x, seen.y - bow * aside))
            if ray[2] < 0:
                way = (_TOE_HEIGHT - height) / ray[2]
                xs.append(along + way * ray[0])
                ys.append(across + way * ray[1])
        if xs:
            found.append((contact.side, statistics.median(xs), statistics.median(ys)))
    return found


def _slant(footprints: Sequence[tuple[Side, float, float]]) -> float:
    """How far across the lane the athlete runs per metre along it; single footprints far off count little."""
    if len(footprints) < _FEWEST_FOOTPRINTS:
        return 0.0
    xs, ys = np.array([x for _, x, _ in footprints]), np.array([y for _, _, y in footprints])
    xs -= xs.mean()

    def off(p: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.append((ys - p[0] - p[1] * xs) / _FOOTPRINT, p[1] / _USUAL_SLANT)

    return float(optimize.least_squares(off, [float(np.median(ys)), 0.0], loss="soft_l1").x[1])


def _turned(camera: PinholeCamera, slant: float, x: float, y: float) -> PinholeCamera:
    """`camera` in a world turned about the upright through (`x`, `y`), so that who runs `slant` across the
    lane per metre along it runs along the world's x axis."""
    angle = math.atan(slant)
    c, s = math.cos(angle), math.sin(angle)
    turn = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    pivot = np.array([x, y, 0.0])
    px, py, pz = (pivot + turn @ (np.array(camera.position) - pivot)).tolist()
    rotation = tuple(tuple(row) for row in (np.array(camera.rotation) @ turn.T).tolist())
    return dataclasses.replace(camera, rotation=rotation, position=(px, py, pz))


def place(
    sequence: PoseSequence,
    camera: PinholeCamera,
    reference: int,
    samples: Sequence[CameraSample],
    lane_width: float | None,
    mode: RunMode | None,
    contacts: Sequence[Contact] = (),
    bow: float | None = None,
    reach: tuple[int, int] | None = None,
) -> SideView | None:
    """`side_view` on the plane the athlete is measured on; `contacts` are their ground contacts, `bow` is
    `Calibration.bow`. Only footprints within `reach` (`Calibration.reach`) tell the plane: metres away from
    the cones a panning camera is not known well enough (they drifted up to 40 cm across the lane, the same
    way on both sides of the cones)."""
    width = None if mode is None else STEP_WIDTHS[mode]
    lane = athlete_lane(sequence, camera, reference, samples, lane_width)
    if lane is None:
        return None
    cut = frozenset(
        f.index for f in sequence.frames if body_at_edge(f.pose, sequence.image_width, sequence.image_height)
    )
    far = frozenset(f.index for f in sequence.frames if reach and not reach[0] <= f.index <= reach[1])
    footprints = (
        _footprints(sequence, camera, reference, samples, contacts, cut | far, bow or 0.0)
        if lane_width
        else []
    )
    if lane_width and footprints:
        slant = _slant(footprints) if mode is RunMode.TOP_SPEED and bow is not None else 0.0
        middle = statistics.fmean(x for _, x, _ in footprints)
        # Left and right land a hand's breadth apart across the lane: midway between them, however many
        # contacts each foot has in the clip.
        sides = [
            statistics.median(across)
            for side in Side
            if (across := [y - slant * (x - middle) for s, x, y in footprints if s is side])
        ]
        plane = min(max(statistics.fmean(sides), lane - lane_width / 2), lane + lane_width / 2)
        turned = _turned(camera, slant, middle, plane)
        if (view := side_view(sequence, turned, reference, samples, plane, lane_width, width)) is not None:
            return view
    return side_view(sequence, camera, reference, samples, None, lane_width, width)


def calibrated_view(
    sequence: PoseSequence,
    calibration: Calibration | None,
    samples: Sequence[CameraSample],
    mode: RunMode | None,
    contacts: Sequence[Contact] = (),
) -> SideView | None:
    """`place` for a calibration; `None` unless it tells the camera. Asked the same again it answers at once:
    after every correction the figures, the angles, the speeds and the library want it, one after the
    other."""
    if calibration is None:
        return None
    return _calibrated_view(Same(sequence), Same(calibration), Same(samples), mode, tuple(contacts))


@functools.lru_cache(maxsize=2)  # two: an analysis may run while another one is reviewed
def _calibrated_view(
    sequence: Same[PoseSequence],
    calibration: Same[Calibration],
    samples: Same[Sequence[CameraSample]],
    mode: RunMode | None,
    contacts: tuple[Contact, ...],
) -> SideView | None:
    known = calibration.value
    poses, camera = known.followed(sequence.value), known.camera()
    if known.path:
        poses, camera = known.straightened(poses)
    if camera is None:
        return None
    view = place(
        poses,
        camera,
        known.frame_index,
        known.moves(samples.value),
        known.lane_width,
        mode,
        contacts,
        known.bow,
        known.reach,
    )
    lens = known.lens if known.path else None
    if view is None or lens is None:
        return view
    shown = view.forward
    return dataclasses.replace(view, forward=lambda point, index: lens.bent(shown(point, index)))
