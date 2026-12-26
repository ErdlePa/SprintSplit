"""The calibration found by itself: from the cones, the lane lines and the athlete's body height.

With cones, a first camera fitted to them tells about where the track's lines show. The lane lines around the
cones and the athlete's lane and the lines across them are followed through the picture (`linetrace`), and the
camera is fitted to all of these.

Both the cones and the lane lines are looked for in one picture. Where both tell the camera, they should
agree: the lane lines' camera has to measure the cone row as long as it is. The cones' fit already holds the
lane lines beside them and the body height, so it is taken when they agree, and also when they do not: the
lane lines' camera is fitted to the body height and measures it right however wrong it is, and anything long
and straight may pass for a lane line. Only cones that measure the athlete far off their height give way to
it. The lane lines' camera alone counts only if it measures the athlete about as tall as they are. Without a
camera from either, the outermost cones give a scale, else the body height does.

What was found is kept (`CalibrationFeatures`), so that points found wrongly can be removed and the
calibration fitted again without looking for them anew.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from sprintsplit.core.calibration import Calibration, body_height_pixels, straight_pose, straight_poses
from sprintsplit.core.camera import CameraSample, pans
from sprintsplit.core.conefit import (
    calibrate_from_cones,
)
from sprintsplit.core.conepath import follow
from sprintsplit.core.cones import CONE_SPACING, ConeRow
from sprintsplit.core.errors import UNSOLVABLE, CoreError
from sprintsplit.core.features import CalibrationFeatures, bent, straightened
from sprintsplit.core.lanes import LaneFitQuality, calibrate_from_lanes
from sprintsplit.core.lines import ImageLine
from sprintsplit.core.model import PoseCandidate, PoseSequence
from sprintsplit.core.perspective import PinholeCamera, side_view
from sprintsplit.core.serialization import (
    JSONObject,
    read_bool,
    read_field,
    read_float,
    read_object,
    to_enum,
)

logger = logging.getLogger(__name__)

AGREEMENT = 0.05
"""How far (share) the scales of the cones and of the lane lines may differ and still agree."""
_IMPOSSIBLE_HEIGHT = (1.0, 2.6)
"""Metres: a camera from cones that measures the athlete shorter or taller took something else for cones."""
LANE_HEIGHT_TOLERANCE = 0.07
"""How far (share) the lane lines' camera may measure the athlete off their height from the profile and still
count. Without cones, a camera from the lane lines alone was 5–94 % off in speed when it measured the athlete
farther off than this (or not at all), and the body height as the scale only up to 5.5 %."""
_PLAUSIBLE_HEIGHT = (1.45, 2.1)
"""Metres within which the lane lines' camera has to measure an athlete without a height in the profile."""


class CalibrationMethod(StrEnum):
    CONES_AND_LANES = "conesAndLanes"
    """Both told the camera and agree."""
    CONES = "cones"
    LANES = "lanes"
    CONE_SCALE = "coneScale"
    """A scale from the outermost cones, without perspective."""
    BODY_HEIGHT = "bodyHeight"
    NONE = "none"


@dataclass(frozen=True, slots=True)
class AutoCalibration:
    features: CalibrationFeatures
    method: CalibrationMethod
    calibration: Calibration | None
    cone_scale: float | None = None
    """The cone row's length as the lane lines' camera measures it, as a share of its true length."""
    cone_height: float | None = None
    """The athlete's height as the cones' camera measures it, metres."""
    lane_height: float | None = None
    """The athlete's height as the lane lines' camera measures it, metres."""
    doubtful_lanes: bool = False
    """The lane lines told a camera, but the athlete's legs or height do not fit it."""
    lane_width: float | None = None
    """Metres, as calibrated with; `None` if not known."""

    @property
    def agree(self) -> bool | None:
        """Whether cones and lane lines tell the same scale; `None` unless both told a camera."""
        return None if self.cone_scale is None else abs(self.cone_scale - 1) <= AGREEMENT

    def to_dict(self) -> JSONObject:
        result: JSONObject = {
            "features": self.features.to_dict(),
            "method": self.method.value,
            "doubtfulLanes": self.doubtful_lanes,
        }
        for key, value in (
            ("coneScale", self.cone_scale),
            ("coneHeight", self.cone_height),
            ("laneHeight", self.lane_height),
            ("laneWidth", self.lane_width),
        ):
            if value is not None:
                result[key] = value
        if self.calibration is not None:
            result["calibration"] = self.calibration.to_dict()
        return result

    @staticmethod
    def from_dict(data: object) -> AutoCalibration:
        obj = read_object(data, "AutoCalibration")

        def number(key: str) -> float | None:
            return read_float(obj, key) if key in obj else None

        return AutoCalibration(
            CalibrationFeatures.from_dict(read_field(obj, "features")),
            to_enum(read_field(obj, "method"), CalibrationMethod, "calibration method"),
            Calibration.from_dict(obj["calibration"]) if "calibration" in obj else None,
            number("coneScale"),
            number("coneHeight"),
            number("laneHeight"),
            read_bool(obj, "doubtfulLanes"),
            number("laneWidth"),
        )


def _measured_height(
    camera: PinholeCamera | None,
    athlete: PoseSequence,
    frame_index: int,
    samples: Sequence[CameraSample],
    lane_width: float,
    centred: bool = False,
) -> float | None:
    """The athlete's height on their plane, metres. `centred`: the camera's world has lane lines at whole
    multiples of the lane width, so that the plane is the middle of their lane."""
    if camera is None:
        return None
    view = side_view(athlete, camera, frame_index, samples, None, lane_width if centred else None)
    if view is None:
        return None
    try:
        return body_height_pixels(view.poses)
    except CoreError:
        return None


def _plausible(measured: float | None, body_height: float | None) -> bool:
    """Whether a camera that measures the athlete `measured` metres tall can be right: near their
    `body_height` if known, else as tall as people are."""
    if measured is None:
        return False
    if body_height:
        return abs(measured / body_height - 1) <= LANE_HEIGHT_TOLERANCE
    return _PLAUSIBLE_HEIGHT[0] <= measured <= _PLAUSIBLE_HEIGHT[1]


def _row_scale(calibration: Calibration, row: ConeRow) -> float | None:
    """The cone row's length measured by `calibration`, as a share of its true length."""
    true = (row.steps[-1] - row.steps[0]) * CONE_SPACING
    if true <= 0:
        return None
    try:
        return calibration.distance(row.bases[0], row.bases[-1]) / true
    except UNSOLVABLE:
        return None


def _followed(
    calibration: Calibration,
    features: CalibrationFeatures,
    athlete: PoseSequence,
    samples: Sequence[CameraSample],
    lane_width: float,
) -> Calibration:
    """`calibration` with the path of a panning camera, if both rows tell it."""
    first, second = features.usable_cones, features.second_cones
    if not features.spots or first is None or second is None:
        return calibration
    try:
        found = follow(calibration, (first, second), features.spots, athlete, samples, lane_width)
    except UNSOLVABLE:
        logger.debug("Following the cones failed", exc_info=True)
        return calibration
    return found or calibration


@dataclass(frozen=True, slots=True)
class _Scene:
    """What every step of `calibrate` needs besides the features."""

    athlete: PoseSequence
    camera: Sequence[CameraSample]
    lane_width: float
    recorded: str | None

    @property
    def width(self) -> int:
        return round(self.athlete.image_width)

    @property
    def height(self) -> int:
        return round(self.athlete.image_height)


def _cone_camera(features: CalibrationFeatures, scene: _Scene) -> Calibration | None:
    """The camera the cones and the lines beside them tell, with the path of a panning one."""
    row, straight = features.usable_cones, straightened(features)
    if row is None:
        return None
    # One cone set by hand does not tell a row yet.
    second = straight.second_cones
    try:
        cones = calibrate_from_cones(
            straight.usable_cones or row,
            straight.beside_cones,
            scene.lane_width,
            scene.width,
            scene.height,
            features.frame_index,
            scene.recorded,
            focal=features.focal,
            second=second if second and len(second.bases) >= 2 else None,
            across=straight.cross_lines,
        )
    except UNSOLVABLE:
        logger.debug("Fitting the cones failed", exc_info=True)
        return None
    found = bent(cones.calibration, features)
    if found is None:
        return None
    return _followed(found, features, scene.athlete, scene.camera, scene.lane_width)


def _lane_camera(
    features: CalibrationFeatures,
    along: Sequence[ImageLine],
    people: Sequence[Sequence[PoseCandidate]],
    scene: _Scene,
) -> tuple[Calibration | None, bool]:
    """The camera the lane lines `along` tell, and whether they told one that does not fit the athlete."""
    lens = features.lens
    if lens is not None:
        along = tuple(ImageLine(*lens.straight_line(line.start, line.end)) for line in along)
        people = [[straight_pose(pose, lens) for pose in found] for found in people]
    try:
        lanes = calibrate_from_lanes(
            along,
            straight_poses(scene.athlete, lens),
            people,
            scene.camera,
            features.frame_index,
            scene.lane_width,
            scene.recorded,
            focal=features.focal,
        )
    except UNSOLVABLE:
        logger.debug("Fitting the lane lines failed", exc_info=True)
        return None, False
    if lanes.quality is LaneFitQuality.DOUBTFUL:
        return None, True
    return bent(lanes.calibration, features), False


def _height_by(calibration: Calibration | None, frame: int, scene: _Scene) -> float | None:
    """The athlete's height as `calibration` measures it, metres."""
    if calibration is not None and calibration.path:
        poses, pinhole = calibration.straightened(calibration.in_reach(scene.athlete))
        return _measured_height(
            pinhole, poses, calibration.frame_index, calibration.path, scene.lane_width, centred=True
        )
    return _measured_height(
        None if calibration is None else calibration.camera(),
        scene.athlete,
        frame,
        scene.camera,
        scene.lane_width,
        calibration is not None and calibration.lane_width is not None,
    )


def _scale(
    features: CalibrationFeatures, row: ConeRow | None, scene: _Scene, body_height: float | None
) -> tuple[CalibrationMethod, Calibration | None]:
    """Without a camera: the length of the cone row, else the body height."""
    frame, size = features.frame_index, (scene.width, scene.height)
    # From one picture of a pan it holds in that one only.
    if row is not None and (features.edited or not pans(scene.camera, scene.width)):
        length = (row.steps[-1] - row.steps[0]) * CONE_SPACING
        try:
            return CalibrationMethod.CONE_SCALE, Calibration.scale(
                row.bases[0], row.bases[-1], length, frame, *size, scene.recorded
            )
        except CoreError:
            logger.debug("No scale from the cones", exc_info=True)
    if body_height:
        try:
            return CalibrationMethod.BODY_HEIGHT, Calibration.body_height(
                body_height_pixels(scene.athlete), body_height, frame, *size, scene.recorded
            )
        except CoreError:
            logger.debug("No scale from the body height", exc_info=True)
    return CalibrationMethod.NONE, None


def calibrate(
    features: CalibrationFeatures,
    athlete: PoseSequence,
    people: Sequence[Sequence[PoseCandidate]],
    camera: Sequence[CameraSample],
    lane_width: float,
    recorded: str | None = None,
    body_height: float | None = None,
) -> AutoCalibration:
    """The calibration from what was found, the `athlete`'s raw poses (all frames, image pixels), everybody's
    poses `people`, the background's movement `camera`, the width of a lane and the athlete's `body_height`
    (metres, from their profile) if known. The height is only the scale where nothing else gives one: a
    camera fitted to it could not be checked against it."""
    scene, row = _Scene(athlete, camera, lane_width, recorded), features.usable_cones
    by_cones = _cone_camera(features, scene)
    cone_height = _height_by(by_cones, features.frame_index, scene)
    if (
        cone_height is not None
        and not features.edited
        and not _IMPOSSIBLE_HEIGHT[0] <= cone_height <= _IMPOSSIBLE_HEIGHT[1]
    ):
        logger.warning("The cones found measure the athlete %.2f m tall: left out", cone_height)
        row = by_cones = None

    by_lanes, doubtful = None, False
    along = tuple(line for line in features.lines if line not in features.cross_lines)
    # Lines that all lie beside the cones are in the cones' fit: they tell no second camera, only one where
    # that fit failed.
    if len(along) >= 2 and (by_cones is None or not set(along) <= set(features.beside_cones)):
        by_lanes, doubtful = _lane_camera(features, along, people, scene)
    lane_height = _height_by(by_lanes, features.frame_index, scene)
    # Alone, the lane lines leave the scale along the track loose (seen from the side, they show nearly
    # parallel): their camera counts only if it measures the athlete about right.
    if by_cones is None and by_lanes is not None and not _plausible(lane_height, body_height):
        by_lanes, doubtful = None, True

    scale = None
    calibration: Calibration | None
    if by_cones is not None:
        method, calibration = CalibrationMethod.CONES, by_cones
        if by_lanes is not None and row is not None:
            scale = _row_scale(by_lanes, row)
    elif by_lanes is not None:
        method, calibration = CalibrationMethod.LANES, by_lanes
    else:
        method, calibration = _scale(features, row, scene, body_height)
    found = AutoCalibration(
        features, method, calibration, scale, cone_height, lane_height, doubtful, lane_width
    )
    return dataclasses.replace(found, method=CalibrationMethod.CONES_AND_LANES) if found.agree else found
