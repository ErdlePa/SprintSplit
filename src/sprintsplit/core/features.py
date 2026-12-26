"""What the automatic calibration looks for in the picture: cones, lane lines, lines across them."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sprintsplit.core.calibration import Calibration, straight_poses
from sprintsplit.core.camera import CameraSample
from sprintsplit.core.conefit import (
    athlete_lane,
    beside_row,
    calibrate_from_cones,
    lane_between,
    parallel,
    same_track,
)
from sprintsplit.core.conepath import Spots
from sprintsplit.core.cones import CONE_SPACING, ConeRow, Strip, cone_row, find_cones
from sprintsplit.core.errors import UNSOLVABLE, InvalidDataError
from sprintsplit.core.geometry import Rect2, Vector2
from sprintsplit.core.lanes import STANDARD_LANE_WIDTH
from sprintsplit.core.lens import Lens
from sprintsplit.core.lines import ImageLine, find_lines
from sprintsplit.core.linetrace import Project, Ridges, lines_across, track_lines
from sprintsplit.core.model import Joint, PoseCandidate, PoseSequence, Side
from sprintsplit.core.posecues import lowest_foot, still_frames, track_top
from sprintsplit.core.serialization import (
    JSONObject,
    read_bool,
    read_field,
    read_float,
    read_int,
    read_list,
    read_object,
)

logger = logging.getLogger(__name__)


_FEWEST_CONES = 3
SMALLEST_PERSON = 0.3
"""Share of the athlete's height in the picture below which somebody found is no person: the detector takes a
cone for a tiny one now and then."""
_SHOE = 0.1
"""Share of a person's longer side around the joints of a foot in which a spot may be their shoe."""
_STRIP_REACH = 0.5
"""How far above and below the athlete's feet the cones beside their lane may show, in the athlete's heights:
a lane is 0.7 of them wide and looks at most half that high, unless the camera looks steeply down."""
_FEET_APART = 2.0
"""Heights the athlete has to run in the picture to tell how the lane slopes in it."""


@dataclass(frozen=True, slots=True)
class CalibrationFeatures:
    """What was found in the picture of `frame_index` (pixels, y up)."""

    frame_index: int
    cones: ConeRow | None
    lines: tuple[ImageLine, ...]
    """All long straight lines low enough to lie on the track."""
    beside_cones: tuple[ImageLine, ...]
    """Those of `lines` that may be lane lines beside the cones (on the red track, along the row)."""
    edited: bool = False
    """Points were removed, moved or set by hand: a new analysis keeps them so."""
    focal: float | None = None
    """The camera's focal length in pixels as the recording names it, if it does."""
    second_cones: ConeRow | None = None
    """The row on the other line of the athlete's lane, a lane width beside `cones`, if there is one."""
    cross_lines: tuple[ImageLine, ...] = ()
    """Those of `lines` that run at a right angle to the lane lines."""
    bow: float | None = None
    """How far the lane lines are bent in the picture (`linetrace.TrackLines.bow`), if known."""
    lens: Lens | None = None
    """How the camera bends the picture, if known. The points above are where the picture shows them."""
    spots: Spots = dataclasses.field(default_factory=dict)
    """With a panning camera: by frame, what looks like cones (`conepath.search`)."""

    @property
    def usable_cones(self) -> ConeRow | None:
        """The row, if long enough to calibrate from: a row being set by hand may still be shorter."""
        return self.cones if self.cones is not None and len(self.cones.bases) >= _FEWEST_CONES else None

    def without_points(
        self, cones: Sequence[int], lines: Sequence[int], second: Sequence[int] = ()
    ) -> CalibrationFeatures:
        """Without the cones, lines and cones of the second row of these indices."""
        gone = {self.lines[i] for i in lines if i < len(self.lines)}
        return CalibrationFeatures(
            self.frame_index,
            _without(self.cones, cones),
            tuple(line for line in self.lines if line not in gone),
            tuple(line for line in self.beside_cones if line not in gone),
            edited=True,
            focal=self.focal,
            second_cones=_without(self.second_cones, second),
            cross_lines=tuple(line for line in self.cross_lines if line not in gone),
            bow=self.bow,
            lens=self.lens,
            spots=self.spots,
        )

    def with_cone(self, index: int | None, base: Vector2, second: bool = False) -> CalibrationFeatures:
        """With the cone `index` of the first (or `second`) row moved to `base`, or a new one there (`None`);
        the row is ordered anew."""
        row = self.second_cones if second else self.cones
        bases = list(row.bases) if row is not None else []
        if index is None:
            bases.append(base)
        else:
            bases[index] = base
        if second:
            return dataclasses.replace(self, second_cones=cone_row(bases), edited=True)
        return dataclasses.replace(self, cones=cone_row(bases), edited=True)

    def with_line(self, index: int | None, line: ImageLine, across: bool = False) -> CalibrationFeatures:
        """With the line `index` replaced by `line`, or `line` added (`None`): `across` the lanes, or else,
        along the cone row, as a lane line beside it."""
        old = None if index is None else self.lines[index]
        row = self.cones
        along = (
            not across
            and row is not None
            and len(row.bases) >= 2
            and parallel(line, ImageLine(row.bases[0], row.bases[-1]))
        )
        lines = [*self.lines, line] if old is None else [line if o == old else o for o in self.lines]
        cross = [line if o == old else o for o in self.cross_lines]
        if old is None and across:
            cross.append(line)
        if old is not None and old in self.beside_cones:
            beside = [line if o == old else o for o in self.beside_cones]
        else:
            beside = [*self.beside_cones, line] if along else list(self.beside_cones)
        return dataclasses.replace(
            self, lines=tuple(lines), beside_cones=tuple(beside), cross_lines=tuple(cross), edited=True
        )

    def to_dict(self) -> JSONObject:
        result: JSONObject = {
            "frameIndex": self.frame_index,
            "lines": [_line_dict(line) for line in self.lines],
            "besideCones": [_line_dict(line) for line in self.beside_cones],
            "edited": self.edited,
        }
        if self.cross_lines:
            result["crossLines"] = [_line_dict(line) for line in self.cross_lines]
        if self.focal is not None:
            result["focal"] = self.focal
        if self.bow is not None:
            result["bow"] = self.bow
        if self.lens is not None:
            result["lens"] = self.lens.to_dict()
        if self.spots:
            result["spots"] = {str(i): [p.to_dict() for p in seen] for i, seen in self.spots.items()}
        for key, row in (("cones", self.cones), ("blueCones", self.second_cones)):
            if row is not None:
                result[key] = {"bases": [b.to_dict() for b in row.bases], "steps": list(row.steps)}
        return result

    @staticmethod
    def from_dict(data: object) -> CalibrationFeatures:
        obj = read_object(data, "CalibrationFeatures")

        def cone_row_from(key: str) -> ConeRow | None:
            if key not in obj:
                return None
            row = read_object(obj[key], key)
            steps = []
            for step in read_list(read_field(row, "steps"), "steps"):
                if not isinstance(step, int) or isinstance(step, bool):
                    raise InvalidDataError("cone steps must be whole numbers")
                steps.append(step)
            return ConeRow(
                tuple(Vector2.from_dict(b) for b in read_list(read_field(row, "bases"), "bases")),
                tuple(steps),
            )

        cones = cone_row_from("cones")
        lines = [
            tuple(_line_from(line) for line in read_list(read_field(obj, key), key))
            for key in ("lines", "besideCones")
        ]
        return CalibrationFeatures(
            read_int(obj, "frameIndex"),
            cones,
            lines[0],
            lines[1],
            read_bool(obj, "edited"),
            read_float(obj, "focal") if "focal" in obj else None,
            cone_row_from("blueCones"),
            tuple(_line_from(line) for line in read_list(obj.get("crossLines", []), "crossLines")),
            read_float(obj, "bow") if "bow" in obj else None,
            Lens.from_dict(obj["lens"]) if "lens" in obj else None,
            {
                int(i): tuple(Vector2.from_dict(p) for p in read_list(seen, "spots"))
                for i, seen in read_object(obj.get("spots", {}), "spots").items()
            },
        )


def _without(row: ConeRow | None, gone: Sequence[int]) -> ConeRow | None:
    if row is None or not gone:
        return row
    kept = [i for i in range(len(row.bases)) if i not in set(gone)]
    if not kept:
        return None
    # Counted from the first cone left.
    return ConeRow(tuple(row.bases[i] for i in kept), tuple(row.steps[i] - row.steps[kept[0]] for i in kept))


def _line_dict(line: ImageLine) -> JSONObject:
    return {"start": line.start.to_dict(), "end": line.end.to_dict()}


def _line_from(data: object) -> ImageLine:
    obj = read_object(data, "ImageLine")
    return ImageLine(Vector2.from_dict(read_field(obj, "start")), Vector2.from_dict(read_field(obj, "end")))


def find_features(
    image: NDArray[np.uint8],
    people: Sequence[Sequence[PoseCandidate]],
    camera: Sequence[CameraSample],
    frame_index: int,
    focal: float | None = None,
    athlete: PoseSequence | None = None,
    lane_width: float = STANDARD_LANE_WIDTH,
    unposed: Sequence[Sequence[Rect2]] = (),
    lens: Lens | None = None,
) -> CalibrationFeatures:
    """Looks for the cone row and the lane lines in `image` (upright RGB, first row at the top), the picture
    of frame `frame_index`; `people` are the poses per frame, `focal` the camera's focal length in
    pixels as the recording names it, `athlete` the runner's raw poses, whose lane the lines are followed
    around, `lane_width` metres, `unposed` the boxes of the persons without poses per frame, `lens` how the
    camera bends the picture, if known. Slow (seconds)."""
    found = people[frame_index] if frame_index < len(people) else ()
    boxes: list[Rect2] = [b for p in found if (b := p.bounding_box)]
    boxes += unposed[frame_index] if frame_index < len(unposed) else ()
    tall = _athlete_height(athlete)
    boxes = [b for b in boxes if b.height >= SMALLEST_PERSON * tall]
    height, width = image.shape[:2]
    strip = _strip(athlete, camera, frame_index, max(width, height))
    row, second = find_cones(image, boxes, strip, tall, _feet(found))
    features = CalibrationFeatures(frame_index, row, (), (), focal=focal, second_cones=second, lens=lens)
    if row is not None and second is not None:
        # Two rows tell about where the lines show: they need not be found first.
        traced = _traced(features, image, row, boxes, athlete, lane_width)
        if traced.beside_cones:
            return traced
    top = track_top(people, camera, frame_index, width, height, row.top if row else None)
    lines = tuple(find_lines(image, boxes, top))
    beside = beside_row(image, row, lines, second) if row is not None else ()
    features = dataclasses.replace(features, lines=lines, beside_cones=beside)
    return features if row is None else _traced(features, image, row, boxes, athlete, lane_width)


def straightened(found: CalibrationFeatures) -> CalibrationFeatures:
    """`found` as a pinhole camera would show it."""
    lens = found.lens
    if lens is None:
        return found

    def cones(row: ConeRow | None) -> ConeRow | None:
        return None if row is None else ConeRow(tuple(lens.straight(b) for b in row.bases), row.steps)

    def lines(bent: Sequence[ImageLine]) -> tuple[ImageLine, ...]:
        return tuple(ImageLine(*lens.straight_line(line.start, line.end)) for line in bent)

    return dataclasses.replace(
        found,
        cones=cones(found.cones),
        second_cones=cones(found.second_cones),
        lines=lines(found.lines),
        beside_cones=lines(found.beside_cones),
        cross_lines=lines(found.cross_lines),
        lens=None,
    )


def bent(calibration: Calibration | None, found: CalibrationFeatures) -> Calibration | None:
    """`calibration`, fitted to `straightened(found)`, for the picture as it is."""
    if calibration is None:
        return None
    lens, bow = found.lens, found.bow
    if lens is None:
        return dataclasses.replace(calibration, bow=bow)
    if bow is not None and found.beside_cones:
        # Lines are bent a little more than the lens tells, the same whatever the camera's tilt.
        bow -= lens.bow(float(np.mean([line.middle.y for line in found.beside_cones])))
    points = tuple(lens.bent(point) for point in calibration.image_points)
    return dataclasses.replace(calibration, image_points=points, bow=bow, lens=lens)


def _athlete_height(athlete: PoseSequence | None) -> float:
    """How tall the athlete mostly shows, pixels; 0 if never."""
    frames = athlete.frames if athlete is not None else ()
    heights = [b.height for f in frames if f.pose is not None and (b := f.pose.bounding_box)]
    return float(np.median(heights)) if heights else 0.0


def _feet(people: Sequence[PoseCandidate]) -> list[Rect2]:
    """Around the feet of `people`: their joints lie within the shoes."""
    result = []
    for pose in people:
        body = pose.bounding_box
        for side in Side:
            joints = (Joint.ankle(side), Joint.heel(side), Joint.big_toe(side), Joint.small_toe(side))
            foot = Rect2.bounding(p for joint in joints if (p := pose.position(joint)) is not None)
            if body is not None and foot is not None:
                result.append(foot.inset_by(-_SHOE * max(body.width, body.height)))
    return result


def _strip(
    athlete: PoseSequence | None, camera: Sequence[CameraSample], frame_index: int, size: int
) -> Strip | None:
    """Where the cones beside the athlete's lane show: around their feet, as far as the camera shows the view
    of frame `frame_index`; `None` if they are not seen from there. `size`: the picture's longer side."""
    still, tall = still_frames(camera, frame_index, size), _athlete_height(athlete)
    feet = [
        foot
        for f in (athlete.frames if athlete is not None else ())
        if f.pose is not None and still(f.index) and (foot := lowest_foot(f.pose)) is not None
    ]
    if not feet:
        return None
    xs, ys = np.array([p.x for p in feet]), np.array([p.y for p in feet])
    if np.ptp(xs) < _FEET_APART * tall:
        return Strip(float(np.median(ys)), 0.0, _STRIP_REACH * tall)
    slope, level = (float(v) for v in np.polyfit(xs, ys, 1))
    return Strip(level, slope, _STRIP_REACH * tall)


def _traced(
    found: CalibrationFeatures,
    image: NDArray[np.uint8],
    row: ConeRow,
    people: Sequence[Rect2],
    athlete: PoseSequence | None,
    lane_width: float,
) -> CalibrationFeatures:
    """`found` with the track's lines followed through the picture instead of the pieces found; as it is
    without a first camera, only with the lines beside the cones if too few can be followed."""
    height, width = image.shape[:2]
    second = found.second_cones

    def shown(beside: CalibrationFeatures) -> tuple[Calibration, Project] | None:
        """The camera that the cones and the lines beside them tell so far."""
        straight = straightened(beside)
        fit = calibrate_from_cones(
            straight.cones or row,
            straight.beside_cones,
            lane_width,
            width,
            height,
            found.frame_index,
            focal=found.focal,
            second=straight.second_cones,
        )
        calibration = bent(fit.calibration, beside)
        camera = None if calibration is None else calibration.camera()
        if fit.calibration is None or camera is None:
            return None
        return fit.calibration, lambda x, y: camera.project(x, y, 0.0)

    try:
        rough = shown(found)
        if rough is None:
            return found
        lane = athlete_lane(rough[0], straight_poses(athlete, found.lens), lane_width)
        if second is not None:  # the athlete runs between the rows
            lane = lane_between(row, second)
        around, ridges = (-1, 0) if lane is None else (lane, lane), Ridges.of(image)
        length = float(row.steps[-1] - row.steps[0]) * CONE_SPACING
        traced = track_lines(ridges, rough[1], lane_width, around, (0.0, length))
        # Beyond a strip of infield the lines do not lie whole lanes from the cones.
        line = ImageLine(row.bases[0], row.bases[-1])
        lanes = tuple(lane_line for lane_line in traced.lanes if same_track(image, line, lane_line))
        # A second row tells the depth: then every line counts, else a single one could be a wrong one.
        if len(lanes) < (1 if second is not None else 3):
            return dataclasses.replace(found, lines=found.beside_cones)
        found = dataclasses.replace(found, lines=lanes, beside_cones=lanes, bow=traced.bow)
        # From two rows alone the camera is too rough to tell what runs at a right angle.
        camera = rough if second is None else shown(found) or rough
        across = lines_across(ridges, camera[1], lane_width, around, traced.lanes, people)
    except UNSOLVABLE:
        logger.debug("Following the track's lines failed", exc_info=True)
        return found
    return dataclasses.replace(found, lines=(*lanes, *across), cross_lines=across)
