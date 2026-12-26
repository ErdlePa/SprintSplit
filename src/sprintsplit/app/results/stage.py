"""The run itself as the picture at the top of the report: the measured poses as silhouettes along the track,
seen from the side and true to scale, with the ground contacts and the step lengths below."""

from __future__ import annotations

import dataclasses
import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen

from sprintsplit.app.library.figures import body_shape
from sprintsplit.app.results.page import WIDTH, Painter, advance, font
from sprintsplit.app.review.model import ReviewModel
from sprintsplit.app.review.overlay import COLORS
from sprintsplit.app.support import style
from sprintsplit.app.support.formatting import MeasurementFormatting
from sprintsplit.core.calibration import body_height_pixels
from sprintsplit.core.errors import InvalidDataError
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.kinematics import CenterOfMassModel
from sprintsplit.core.model import Joint, PoseCandidate, Side
from sprintsplit.core.modes import RunMode

HEIGHT = 338.0
_GROUND = 292.0
_ROOM = 186.0
"""Above the ground for the tallest figure."""
_EDGE = 26.0
_GHOSTS = 18
"""Faint figures between the main ones, at equal times: they draw apart as the athlete gets faster."""
_AROUND = 0.15
"""Seconds before and after a frame from which the body height in it is taken: some limb lies across the
view."""
_TWIST = 0.07
"""How far a hip or shoulder may lie before or behind the middle of both, in body heights."""
_LIMBS = (
    (Joint.hip, Joint.knee, 0.28), (Joint.knee, Joint.ankle, 0.28),
    (Joint.ankle, Joint.heel, 0.07), (Joint.ankle, Joint.big_toe, 0.15),
    (Joint.shoulder, Joint.elbow, 0.21), (Joint.elbow, Joint.wrist, 0.18),
)  # fmt: skip
"""From joint to joint, from the trunk outwards, and how long each may be: the usual length in body heights
and some room."""
FADED = "#a6ffffff"


@dataclass(frozen=True)
class Foot:
    """A ground contact, or the front foot in its block."""

    frame: int
    side: Side | None
    time: float | None = None
    """Seconds on the ground."""
    length: float | None = None
    """Metres from the foot before."""


type _Place = Callable[[Vector2], QPointF]


def side_color(side: Side | None) -> str:
    return COLORS[side].name()


def _backdrop() -> QImage:
    """The gradient behind the run. As an image: not every PDF viewer draws a gradient."""
    image = QImage(round(2 * WIDTH), round(2 * HEIGHT), QImage.Format.Format_RGB32)
    fill = QLinearGradient(0, 0, image.width(), image.height() * 0.9)
    for at, color in ((0.0, "#150d33"), (0.45, "#2d1c66"), (0.75, "#7a2a72"), (1.0, "#d6336c")):
        fill.setColorAt(at, QColor(color))
    painter = QPainter(image)
    painter.fillRect(image.rect(), fill)
    painter.end()
    return image


def paint_stage(model: ReviewModel, draw: Painter, main: Sequence[int], feet: Sequence[Foot]) -> None:
    """`main` are the frames shown as full figures, in the order of time."""
    p = draw.p
    p.save()
    rect = QRectF(0, 0, WIDTH, HEIGHT)
    p.setClipRect(rect.adjusted(-2, -2, 2, 0))
    p.drawImage(rect.adjusted(-2, -2, 2, 0), _backdrop())  # past the edges of the page: no light seam
    p.fillRect(QRectF(-2, _GROUND, WIDTH + 4, HEIGHT - _GROUND), QColor(10, 5, 30, 110))
    p.setPen(QPen(QColor(255, 255, 255, 130), 0.8))
    p.drawLine(QPointF(0, _GROUND), QPointF(WIDTH, _GROUND))
    view = model.measured()
    poses = {f.index: f.pose for f in view.sequence.frames if f.pose is not None}
    main = [i for i in main if i in poses]
    if main:
        if view.metric:
            _to_scale(model, draw, poses, main, feet)
        else:
            _side_by_side(model, draw, poses, main)
    p.restore()


def _lowest(pose: PoseCandidate) -> float:
    return min(k.position.y for k in pose.joints.values())


def _to_scale(
    model: ReviewModel,
    draw: Painter,
    poses: dict[int, PoseCandidate],
    main: Sequence[int],
    feet: Sequence[Foot],
) -> None:
    p, view = draw.p, model.measured()
    sign = view.direction.sign
    boxes = [box for i in main if (box := poses[i].bounding_box) is not None]
    start = min(sign * x for b in boxes for x in (b.min_x, b.max_x))
    end = max(sign * x for b in boxes for x in (b.min_x, b.max_x))
    # A touchdown may lie out of the calibration's reach: then the figures themselves tell the ground.
    stood = [_lowest(poses[f.frame]) for f in feet if f.frame in poses]
    ground = statistics.median(stood or [_lowest(poses[i]) for i in main])
    top = max(b.max_y for b in boxes) - ground + 0.12
    scale = min((WIDTH - 2 * _EDGE) / max(end - start, 0.5), _ROOM / max(top, 0.5))
    left = (WIDTH - (end - start) * scale) / 2

    def place(at: Vector2) -> QPointF:
        return QPointF(left + (sign * at.x - start) * scale, _GROUND - (at.y - ground) * scale)

    # A mark every metre, fading into the depth.
    first = int((start - left / scale) // 1)
    p.setPen(QPen(QColor(255, 255, 255, 45), 0.6))
    for metre in range(first, first + int(WIDTH / scale) + 3):
        x = left + (metre - start) * scale
        p.drawLine(QPointF(x, _GROUND), QPointF(x + (x - WIDTH / 2) * 0.1, HEIGHT))

    tall = model.athlete_height or 1.75
    height = scale * tall
    shown = [i for i in sorted(poses) if i not in view.cut]
    from_block = model.result.manifest.mode is RunMode.BLOCK_START
    begin = main[0] if from_block or not shown else shown[0]
    between = [i for i in shown if i >= begin]
    ghosts = (
        {between[round(k * (len(between) - 1) / _GHOSTS)] for k in range(_GHOSTS + 1)} if between else set()
    )
    p.setPen(Qt.PenStyle.NoPen)
    for i in sorted(ghosts - set(main)):
        p.fillPath(body_shape(_from_the_side(poses[i], tall), height, place), QColor(255, 255, 255, 20))
    for i in main:
        _figure(model, draw, _from_the_side(poses[i], tall), height, place)

    centre = CenterOfMassModel()
    way = [place(c) for i in between if (c := centre.center_of_mass(poses[i])) is not None]
    for width, alpha in ((5.0, 40), (1.3, 255)):
        color = QColor(style.YELLOW)
        color.setAlpha(alpha)
        p.setPen(
            QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        )
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolyline(way)
    p.setPen(QPen(QColor("#ffffff"), 1))
    p.setBrush(QColor(style.YELLOW))
    for i in main:
        if (c := centre.center_of_mass(poses[i])) is not None:
            p.drawEllipse(place(c), 3, 3)
    _feet(draw, poses, feet, place)


def _from_the_side(pose: PoseCandidate, height: float) -> PoseCandidate:
    """`pose` as it is seen exactly from the side, like in the side view of the video export; the body is
    `height` high in its units. A camera looking along the track at an angle also shows the width of the body,
    which the athlete's plane stretches along the track: from the side, hips and shoulders lie one behind the
    other but for the twist of the trunk, and no limb is longer than its bone."""
    joints = dict(pose.joints)

    def put(joint: Joint, x: float) -> None:
        joints[joint] = dataclasses.replace(joints[joint], position=Vector2(x, joints[joint].position.y))

    def follow(start: Joint, joint: Joint, longest: float) -> None:
        before, at = pose.position(start), pose.position(joint)
        if before is None or at is None:
            return
        room = math.sqrt(max(0.0, (longest * height) ** 2 - (at.y - before.y) ** 2))
        put(joint, joints[start].position.x + min(max(at.x - before.x, -room), room))

    for side in Side:
        for root in (Joint.hip, Joint.shoulder):
            own, other = pose.position(root(side)), pose.position(root(side.opposite))
            if own is not None and other is not None:
                middle, twist = (own.x + other.x) / 2, _TWIST * height
                put(root(side), min(max(own.x, middle - twist), middle + twist))
        for start, joint, longest in _LIMBS:
            follow(start(side), joint(side), longest)
    return PoseCandidate(joints)


def _feet(
    draw: Painter,
    poses: dict[int, PoseCandidate],
    feet: Sequence[Foot],
    place: _Place,
) -> None:
    """Below the ground: where each foot stood and how long, and the step lengths between them."""
    p = draw.p
    before: float | None = None
    small, big = font(7, QFont.Weight.Bold), font(10, QFont.Weight.Bold, True)
    for foot in feet:
        pose = poses.get(foot.frame)
        if pose is None or foot.side is None:
            before = None
            continue
        toe = pose.foot(foot.side)
        if toe is None:
            before = None
            continue
        x = place(toe).x()
        color = side_color(foot.side)
        draw.box(QRectF(x - 13, _GROUND - 1.5, 26, 3), color, 1.5)
        if foot.time is not None:
            text = MeasurementFormatting.number(foot.time * 1000, 0, "ms")
            draw.text(QRectF(x - 30, _GROUND + 5, 60, 10), text, small, color, Qt.AlignmentFlag.AlignHCenter)
        y = _GROUND + 28
        if before is not None and foot.length is not None:
            text = MeasurementFormatting.distance(foot.length)
            half = advance(big, text) / 2 + 5
            middle = (before + x) / 2
            p.setPen(QPen(QColor(255, 255, 255, 170), 0.8))
            for end, stop in ((before, middle - half), (x, middle + half)):
                p.drawLine(QPointF(end, y - 3), QPointF(end, y + 3))
                if (stop - end) * (middle - end) > 0:
                    p.drawLine(QPointF(end, y), QPointF(stop, y))
            box = QRectF(middle - half, y - 8, 2 * half, 16)
            draw.text(box, text, big, style.ON_NAVY, Qt.AlignmentFlag.AlignCenter)
        before = x


def _side_by_side(
    model: ReviewModel, draw: Painter, poses: dict[int, PoseCandidate], main: Sequence[int]
) -> None:
    """Without the ways run: the figures at equal distances and equally large, also where the athlete came
    nearer to the camera."""
    sequence = model.measured().sequence
    around = max(3, round(_AROUND * sequence.frame_rate))
    height = min(_ROOM / 1.1, 0.8 * (WIDTH - 2 * _EDGE) / len(main))
    sign = model.direction.sign
    for n, i in enumerate(main):
        pose, middle = poses[i], _EDGE + (n + 0.5) * (WIDTH - 2 * _EDGE) / len(main)
        box, low = pose.bounding_box, _lowest(pose)
        if box is None:
            continue
        centre = (box.min_x + box.max_x) / 2
        near = dataclasses.replace(sequence, frames=sequence.frames[max(0, i - around) : i + around + 1])
        try:
            scale = height / body_height_pixels(near)
        except InvalidDataError:  # hardly a joint seen
            scale = height / max(box.max_y - box.min_y, 1.0)

        start = middle - sign * centre * scale

        def place(at: Vector2, start: float = start, low: float = low, scale: float = scale) -> QPointF:
            return QPointF(start + sign * at.x * scale, _GROUND - (at.y - low) * scale)

        _figure(model, draw, _from_the_side(pose, height / scale), height, place)


def _figure(
    model: ReviewModel,
    draw: Painter,
    pose: PoseCandidate,
    height: float,
    place: _Place,
) -> None:
    """Body with bones as in the logo, the legs in the colours of their sides."""
    p = draw.p
    p.fillPath(body_shape(pose, height, place), QColor(255, 255, 255, 105))
    near = Side.RIGHT if model.direction.sign > 0 else Side.LEFT  # the side the camera sees

    def line(joints: Sequence[Joint], color: QColor, width: float) -> None:
        found = [place(at) for j in joints if (at := pose.position(j)) is not None]
        path = QPainterPath()
        for k, point in enumerate(found):
            path.moveTo(point) if k == 0 else path.lineTo(point)
        p.strokePath(
            path,
            QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin),
        )

    unit = height / 100
    for side in (near.opposite, near):
        white = QColor(255, 255, 255, 235 if side is near else 120)
        line((Joint.shoulder(side), Joint.elbow(side), Joint.wrist(side)), white, 0.9 * unit)
        leg = QColor(COLORS[side])
        leg.setAlpha(255 if side is near else 215)
        line((Joint.hip(side), Joint.knee(side), Joint.ankle(side), Joint.big_toe(side)), leg, 1.5 * unit)
    line((Joint.hip(near), Joint.shoulder(near)), QColor("#ffffff"), 1.1 * unit)
