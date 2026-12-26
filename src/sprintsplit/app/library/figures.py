"""The sprinters that stand for "Blockstart" and "VMax", drawn like the one of the logo.

The segment lengths are fractions of the body height (Winter, Biomechanics and Motor Control of Human
Movement), the postures typical joint angles: hips above the shoulders and knees at about 100° and 130° in
the blocks, the push-off with the other thigh nearly level at top speed.
"""

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QTransform

from sprintsplit.app.support import style
from sprintsplit.app.support.icons import blank_pixmap
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.model import Joint, PoseCandidate, Side
from sprintsplit.storage.library import AnalysisMode

_LOGO_START, _LOGO_END = "#2a1b5e", "#d6336c"
"""The gradient of logo.svg."""
_CANVAS = 256
_GROUND = 222
_TRUNK, _UPPER_ARM, _FOREARM, _HAND = 0.288, 0.186, 0.146, 0.05
_THIGH, _SHANK, _FOOT = 0.245, 0.246, 0.152
_NECK = 0.128
"""Shoulder to the middle of the head."""


def _towards(start: QPointF, length: float, angle: float) -> QPointF:
    """`length` from `start`; 0° is straight down, 90° forward (right), 180° up."""
    a = math.radians(angle)
    return start + QPointF(length * math.sin(a), length * math.cos(a))


@dataclass(frozen=True)
class _Leg:
    hip: QPointF
    knee: QPointF
    ankle: QPointF
    heel: QPointF
    toe: QPointF


@dataclass(frozen=True)
class _Arm:
    shoulder: QPointF
    elbow: QPointF
    wrist: QPointF
    fingers: QPointF


@dataclass(frozen=True)
class _Figure:
    height: float
    """Body height in the units of the canvas."""
    hip: QPointF
    shoulder: QPointF
    head: QPointF
    head_tilt: float
    far_leg: _Leg
    near_leg: _Leg
    far_arm: _Arm
    near_arm: _Arm


def _foot(height: float, ankle: QPointF, sole: float) -> tuple[QPointF, QPointF]:
    """Heel and toe; `sole` is how far the heel is lifted, in degrees."""
    s = math.radians(sole)
    back = QPointF(-math.cos(s), -math.sin(s))
    up = QPointF(math.sin(s), -math.cos(s))
    toe = ankle - back * (0.72 * _FOOT * height) - up * (0.04 * height)
    return toe + back * (0.95 * _FOOT * height), toe


def _leg(height: float, hip: QPointF, thigh: float, shank: float, sole: float) -> _Leg:
    knee = _towards(hip, _THIGH * height, thigh)
    ankle = _towards(knee, _SHANK * height, shank)
    return _Leg(hip, knee, ankle, *_foot(height, ankle, sole))


def _arm(height: float, shoulder: QPointF, upper: float, fore: float) -> _Arm:
    elbow = _towards(shoulder, _UPPER_ARM * height, upper)
    wrist = _towards(elbow, _FOREARM * height, fore)
    return _Arm(shoulder, elbow, wrist, _towards(wrist, _HAND * height, fore))


def _figure(
    height: float,
    hip: QPointF,
    trunk: float,
    neck: float,
    legs: tuple[tuple[float, float, float], tuple[float, float, float]],
    arms: tuple[tuple[float, float], tuple[float, float]],
) -> _Figure:
    """From the angles of trunk, neck, legs (thigh, shank, sole) and arms (upper arm, forearm), far first."""
    shoulder = _towards(hip, _TRUNK * height, trunk)
    return _Figure(
        height,
        hip,
        shoulder,
        _towards(shoulder, _NECK * height, neck),
        180 - neck,
        _leg(height, hip, *legs[0]),
        _leg(height, hip, *legs[1]),
        _arm(height, shoulder, *arms[0]),
        _arm(height, shoulder, *arms[1]),
    )


_FIGURES = {
    AnalysisMode.BLOCK_START: _figure(
        272, QPointF(110, 91), 73, 82, ((-13, -63, 50), (23, -59, 48)), ((7, 5), (-5, -4))
    ),
    AnalysisMode.TOP_SPEED: _figure(
        208, QPointF(120, 113), 172, 166, ((-23, -43, 62), (72, -28, 8)), ((38, 134), (-66, 14))
    ),
}


def _hull(stations: list[tuple[QPointF, float]]) -> QPainterPath:
    """The outline around circles in a row, each joined to the next by its tangents."""
    path = QPainterPath()
    for (a, r), (b, s) in pairwise(stations):
        along = b - a
        length = math.hypot(along.x(), along.y())
        part = QPainterPath()
        part.addEllipse(a, r, r)
        end = QPainterPath()
        end.addEllipse(b, s, s)
        part = part.united(end)
        if length > abs(r - s):
            tilt = math.acos((r - s) / length)
            heading = math.atan2(along.y(), along.x())
            corners = [
                center + QPointF(math.cos(heading + side), math.sin(heading + side)) * radius
                for side, center, radius in ((tilt, a, r), (tilt, b, s), (-tilt, b, s), (-tilt, a, r))
            ]
            band = QPainterPath(corners[0])
            for corner in corners[1:]:
                band.lineTo(corner)
            band.closeSubpath()
            part = part.united(band)
        path = path.united(part)
    return path


def _between(a: QPointF, b: QPointF, share: float, aside: float = 0) -> QPointF:
    """A point of the way from `a` to `b`, moved `aside` to the back of a limb pointing down."""
    along = b - a
    length = math.hypot(along.x(), along.y())
    return a + along * share + QPointF(-along.y(), along.x()) * (aside / length if length else 0)


def _leg_shape(leg: _Leg, h: float) -> QPainterPath:
    thigh = _hull(
        [
            (leg.hip, 0.056 * h),
            (_between(leg.hip, leg.knee, 0.35), 0.053 * h),
            (_between(leg.hip, leg.knee, 0.75), 0.040 * h),
            (leg.knee, 0.030 * h),
        ]
    )
    shank = _hull(
        [
            (leg.knee, 0.030 * h),
            (_between(leg.knee, leg.ankle, 0.3, 0.006 * h), 0.031 * h),  # the calf
            (_between(leg.knee, leg.ankle, 0.7), 0.020 * h),
            (leg.ankle, 0.016 * h),
        ]
    )
    foot = _hull([(leg.ankle, 0.018 * h), (leg.heel, 0.015 * h)]).united(
        _hull([(leg.ankle, 0.019 * h), (_between(leg.heel, leg.toe, 0.72), 0.016 * h), (leg.toe, 0.010 * h)])
    )
    instep = QPainterPath(leg.ankle)
    instep.lineTo(leg.heel)
    instep.lineTo(leg.toe)
    instep.closeSubpath()
    sole = _hull([(leg.heel, 0.015 * h), (_between(leg.heel, leg.toe, 0.72), 0.014 * h)])
    return thigh.united(shank).united(foot).united(sole).united(instep)


def _arm_shape(arm: _Arm, h: float) -> QPainterPath:
    return _hull(
        [
            (arm.shoulder, 0.034 * h),
            (_between(arm.shoulder, arm.elbow, 0.45), 0.027 * h),
            (arm.elbow, 0.020 * h),
            (_between(arm.elbow, arm.wrist, 0.3), 0.021 * h),
            (arm.wrist, 0.013 * h),
            (arm.fingers, 0.014 * h),
        ]
    )


def _trunk_shape(figure: _Figure) -> QPainterPath:
    return _trunk_part(figure.height, figure.hip, figure.shoulder, figure.head, figure.head_tilt)


def _trunk_part(h: float, hip: QPointF, shoulder: QPointF, head: QPointF, tilt: float) -> QPainterPath:
    trunk = _hull(
        [
            (hip, 0.060 * h),
            (_between(hip, shoulder, 0.38), 0.048 * h),  # the waist
            (_between(hip, shoulder, 0.75), 0.060 * h),  # the chest
            (shoulder, 0.040 * h),
        ]
    )
    neck = _hull([(shoulder, 0.030 * h), (_between(shoulder, head, 0.7), 0.026 * h)])
    skull = QPainterPath()
    skull.addEllipse(QPointF(0, 0), 0.050 * h, 0.064 * h)
    place = QTransform().translate(head.x(), head.y()).rotate(tilt)
    return trunk.united(neck).united(place.map(skull))


def _paint_surroundings(painter: QPainter, figure: _Figure, mode: AnalysisMode) -> None:
    faint = QPen(QColor(255, 255, 255, 80), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    painter.setPen(faint)
    painter.drawLine(QPointF(12, _GROUND), QPointF(244, _GROUND))
    if mode is AnalysisMode.TOP_SPEED:
        for y, start, end in ((66, 18, 56), (94, 30, 60), (150, 16, 50)):
            painter.drawLine(QPointF(start, y), QPointF(end, y))
        return
    painter.setPen(Qt.PenStyle.NoPen)
    for leg in (figure.far_leg, figure.near_leg):  # the pedal lies against the sole, on a prop
        sole = leg.heel - leg.toe
        away = QPointF(sole.y(), -sole.x()) / math.hypot(sole.x(), sole.y())
        low, high = leg.toe + away * 7, leg.toe + sole * 0.8 + away * 7
        prop = QPainterPath(QPointF(low.x(), _GROUND))
        for corner in (high, high + away * 6, QPointF(high.x() - 4, _GROUND)):
            prop.lineTo(corner)
        prop.closeSubpath()
        painter.fillPath(prop, QColor(style.YELLOW))


def paint_figure(painter: QPainter, rect: QRectF, mode: AnalysisMode) -> None:
    """The sprinter in the square `rect`: body, bones and joints as in the logo; blocks or speed lines."""
    figure = _FIGURES[mode]
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.translate(rect.topLeft())
    painter.scale(rect.width() / _CANVAS, rect.height() / _CANVAS)
    _paint_surroundings(painter, figure, mode)
    body = _silhouette(mode)
    painter.fillPath(body, QColor(255, 255, 255, 115))
    far = [_bones(figure.far_leg), _bones(figure.far_arm)]
    near = [
        [figure.hip, figure.shoulder, figure.head],
        _bones(figure.near_leg),
        _bones(figure.near_arm),
    ]
    for bones, opacity in ((far, 150), (near, 255)):
        color = QColor(255, 255, 255, opacity)
        painter.setPen(
            QPen(color, 3.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        )
        for bone in bones:
            painter.drawPolyline(bone)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(style.YELLOW))
    for bone in (*far, *near):
        for joint in bone:
            painter.drawEllipse(joint, 4.4, 4.4)
    painter.restore()


def _bones(limb: _Leg | _Arm) -> list[QPointF]:
    if isinstance(limb, _Leg):
        return [limb.hip, limb.knee, limb.ankle, limb.toe]
    return [limb.shoulder, limb.elbow, limb.fingers]


@functools.cache
def _silhouette(mode: AnalysisMode) -> QPainterPath:
    figure = _FIGURES[mode]
    h = figure.height
    body = _trunk_shape(figure)
    for leg in (figure.far_leg, figure.near_leg):
        body = body.united(_leg_shape(leg, h))
    for arm in (figure.far_arm, figure.near_arm):
        body = body.united(_arm_shape(arm, h))
    return body


def body_shape(pose: PoseCandidate, height: float, place: Callable[[Vector2], QPointF]) -> QPainterPath:
    """The silhouette of a measured pose, running to the right; `place` maps its positions to the canvas (y
    down), on which the body is `height` high. Limbs with a missing joint are left out."""

    def at(joint: Joint) -> QPointF | None:
        position = pose.position(joint)
        return None if position is None else place(position)

    def middle(*joints: Joint) -> QPointF | None:
        found = [p for j in joints if (p := at(j)) is not None]
        return sum(found, QPointF()) / len(found) if found else None

    body = QPainterPath()
    for side in Side:
        hip, knee, ankle = (at(j(side)) for j in (Joint.hip, Joint.knee, Joint.ankle))
        if hip is not None and knee is not None and ankle is not None:
            heel, toe = at(Joint.heel(side)), at(Joint.big_toe(side))
            if heel is None or toe is None:
                heel, toe = _foot(height, ankle, 20)
            body = body.united(_leg_shape(_Leg(hip, knee, ankle, heel, toe), height))
        shoulder, elbow, wrist = (at(j(side)) for j in (Joint.shoulder, Joint.elbow, Joint.wrist))
        if shoulder is not None and elbow is not None and wrist is not None:
            fore = wrist - elbow
            fingers = wrist + fore * (_HAND * height / max(math.hypot(fore.x(), fore.y()), 1e-6))
            body = body.united(_arm_shape(_Arm(shoulder, elbow, wrist, fingers), height))
    hip = middle(Joint.LEFT_HIP, Joint.RIGHT_HIP)
    shoulder = middle(Joint.LEFT_SHOULDER, Joint.RIGHT_SHOULDER)
    if hip is None or shoulder is None:
        return body
    head = middle(Joint.LEFT_EAR, Joint.RIGHT_EAR) or middle(Joint.NOSE, Joint.LEFT_EYE, Joint.RIGHT_EYE)
    if head is None:
        head = shoulder + (shoulder - hip) * (_NECK / _TRUNK)
    up = head - shoulder
    tilt = math.degrees(math.atan2(up.x(), -up.y()))
    return body.united(_trunk_part(height, hip, shoulder, head, tilt))


def logo_fill(rect: QRectF) -> QLinearGradient:
    fill = QLinearGradient(rect.topLeft(), rect.bottomRight())
    fill.setColorAt(0, QColor(_LOGO_START))
    fill.setColorAt(1, QColor(_LOGO_END))
    return fill


@functools.cache
def figure_pixmap(mode: AnalysisMode, side: int, ratio: float) -> QPixmap:
    """A small tile in the colours of the logo with the plain white silhouette: bones would blur."""
    pixmap = blank_pixmap(side, ratio)
    rect = QRectF(0, 0, side, side)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(logo_fill(rect))
    painter.drawRoundedRect(rect, side / 5, side / 5)
    if mode in _FIGURES:
        shape = _silhouette(mode)
        bounds = shape.boundingRect()
        scale = 0.74 * side / max(bounds.width(), bounds.height())
        painter.translate(rect.center())
        painter.scale(scale, scale)
        painter.translate(-bounds.center())
        painter.fillPath(shape, QColor(style.ON_NAVY))
    painter.end()
    return pixmap
