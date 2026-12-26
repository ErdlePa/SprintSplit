"""Draws the stick figure, the centre of mass and the angles over a video image with `QPainter`.

Independent of the widgets and of the review, so that the video export can draw the same.
"""

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen

from sprintsplit.app.review.image_space import ImageSpace
from sprintsplit.core.compute import AngleGeometry
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.model import SKELETON, Joint, PoseCandidate, Side

# Blue and orange stay distinguishable with a red-green deficiency.
COLORS = {Side.LEFT: QColor(255, 150, 40), Side.RIGHT: QColor(40, 170, 255), None: QColor(245, 245, 245)}
CENTER_OF_MASS_COLOR = QColor(255, 230, 0)
SELECTION_COLOR = QColor(255, 60, 200)
HIGHLIGHT_COLOR = CENTER_OF_MASS_COLOR
"""Highlighted angles end in the centre of mass, so they share its colour."""
LABEL_BACKGROUND = QColor(0, 0, 0, 170)


@dataclass(frozen=True)
class AngleMark:
    geometry: AngleGeometry
    side: Side | None
    label: str
    highlight: bool = False
    """Drawn larger, with both lines in full: the take-off angle at the push-offs of a start."""


@dataclass(frozen=True)
class Marks:
    """What is drawn besides the stick figure; positions in image pixels."""

    angles: Sequence[AngleMark] = ()
    lines: Sequence[tuple[Vector2, Vector2]] = ()
    """Reference lines, e.g. from the foot to the centre of mass."""
    corrected: Collection[Joint] = ()
    """Joints the user placed."""
    selected: Joint | None = None
    speed: str = ""
    """Shown above the skeleton; empty for none."""
    figures: str = ""
    """Shown after the speed at a keyframe only: an image in between does not keep them."""


def line_width(space: ImageSpace) -> float:
    return max(2.0, 4 * space.scale * space.image_height / 1080)


class OverlayRenderer:
    def __init__(self, labels: bool = True) -> None:
        """Without `labels` nothing depends on the fonts of the system."""
        self._labels = labels

    def paint(
        self,
        painter: QPainter,
        space: ImageSpace,
        pose: PoseCandidate | None,
        center_of_mass: Vector2 | None,
        marks: Marks | None = None,
    ) -> None:
        if pose is None:
            return
        marks = marks or Marks()
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width = line_width(space)

        def point(position: Vector2) -> QPointF:
            return QPointF(*space.to_view(position))

        for bone in SKELETON:
            start, end = pose.position(bone.start), pose.position(bone.end)
            if start is None or end is None:
                continue
            pen = QPen(COLORS[bone.side], width)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawLine(point(start), point(end))
        painter.setPen(Qt.PenStyle.NoPen)
        for joint, keypoint in pose.joints.items():
            painter.setBrush(COLORS[joint.side])
            painter.drawEllipse(point(keypoint.position), width, width)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for joint, keypoint in pose.joints.items():
            if joint in marks.corrected or joint is marks.selected:
                color = SELECTION_COLOR if joint is marks.selected else Qt.GlobalColor.white
                painter.setPen(QPen(color, max(1.5, width / 2)))
                painter.drawEllipse(point(keypoint.position), 2.5 * width, 2.5 * width)

        painter.setPen(QPen(CENTER_OF_MASS_COLOR, width / 2, Qt.PenStyle.DashLine))
        for start, end in marks.lines:
            painter.drawLine(point(start), point(end))
        taken: list[QRectF] = []
        for index, mark in enumerate(marks.angles):
            if mark.highlight:
                self._highlighted(painter, space, mark, width, taken)
            else:
                self._angle(painter, space, mark, width * (6 + 1.5 * (index % 3)), width, taken)
        label = " · ".join(part for part in (marks.speed, marks.figures) if part)
        if label and self._labels and (box := pose.bounding_box) is not None:
            self._speed(painter, space, label, box.center.x, box.max_y, width)

        if center_of_mass is not None:
            painter.setPen(QPen(Qt.GlobalColor.black, 2))
            painter.setBrush(CENTER_OF_MASS_COLOR)
            painter.drawEllipse(point(center_of_mass), 2 * width, 2 * width)
        painter.restore()

    def _highlighted(
        self, painter: QPainter, space: ImageSpace, mark: AngleMark, width: float, taken: list[QRectF]
    ) -> None:
        """An angle against the ground: the ground both ways, the measured line in full, the angle filled and
        its label large."""
        g = mark.geometry
        vertex = QPointF(*space.to_view(g.vertex))
        end = QPointF(*space.to_view(g.second))
        ahead = QPointF(*space.to_view(g.first)) - vertex
        length = math.hypot(ahead.x(), ahead.y())
        if length == 0:
            return
        unit = ahead / length
        radius = 0.45 * length
        start, stop = (math.atan2(p.y(), p.x()) for p in (unit, end - vertex))
        sweep = math.remainder(stop - start, math.tau)

        def at(angle: float, distance: float) -> QPointF:
            return vertex + QPointF(distance * math.cos(angle), distance * math.sin(angle))

        painter.setPen(QPen(HIGHLIGHT_COLOR, width / 2, Qt.PenStyle.DashLine))
        painter.drawLine(vertex - unit * 0.3 * length, vertex + unit * 1.2 * length)  # the ground
        wedge = QPainterPath(vertex)
        for i in range(25):
            wedge.lineTo(at(start + sweep * i / 24, radius))
        wedge.closeSubpath()
        fill = QColor(HIGHLIGHT_COLOR)
        fill.setAlpha(70)
        painter.fillPath(wedge, fill)
        pen = QPen(HIGHLIGHT_COLOR, width)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawLine(vertex, end)
        painter.drawPolyline([at(start + sweep * i / 24, radius) for i in range(25)])
        if not self._labels:
            return
        font = QFont(painter.font())
        font.setPixelSize(round(max(14.0, 7 * width)))
        font.setBold(True)
        painter.setFont(font)
        size = QFontMetricsF(font).boundingRect(mark.label).adjusted(-6, -3, 6, 3).size()
        # Beyond the arc, on the side away from the measured line.
        center = at(start + sweep / 2, radius + size.width() / 2 + width)
        box = QRectF(center - QPointF(size.width() / 2, size.height() / 2), size)
        # Kept in the view: next to the toe it would leave a picture cut to the athlete.
        box.moveLeft(max(0.0, min(box.left(), space.view_width - box.width())))
        box.moveTop(max(0.0, min(box.top(), space.view_height - box.height())))
        taken.append(box)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(LABEL_BACKGROUND)
        painter.drawRoundedRect(box, 4, 4)
        painter.setPen(HIGHLIGHT_COLOR)
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, mark.label)

    def _speed(
        self, painter: QPainter, space: ImageSpace, text: str, x: float, top: float, width: float
    ) -> None:
        """`text` centred above the image point (`x`, `top`), the top of the skeleton."""
        font = QFont(painter.font())
        font.setPixelSize(round(max(14.0, 7 * width)))
        font.setBold(True)
        painter.setFont(font)
        size = QFontMetricsF(font).boundingRect(text).adjusted(-8, -3, 8, 3).size()
        anchor = QPointF(*space.to_view(Vector2(x, top)))
        box = QRectF(anchor - QPointF(size.width() / 2, size.height() + 4 * width), size)
        painter.setPen(QPen(Qt.GlobalColor.white, 1))
        painter.setBrush(LABEL_BACKGROUND)
        painter.drawRoundedRect(box, size.height() / 2, size.height() / 2)
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def _angle(
        self,
        painter: QPainter,
        space: ImageSpace,
        mark: AngleMark,
        radius: float,
        width: float,
        taken: list[QRectF],
    ) -> None:
        """The arc of one angle and its label; `radius` in view pixels."""
        g = mark.geometry
        vertex = QPointF(*space.to_view(g.vertex))
        ends = [QPointF(*space.to_view(p)) for p in (g.first, g.second)]
        start, end = (math.atan2(p.y() - vertex.y(), p.x() - vertex.x()) for p in ends)
        sweep = math.remainder(end - start, math.tau)  # the shorter way round

        def at(angle: float, distance: float) -> QPointF:
            return vertex + QPointF(distance * math.cos(angle), distance * math.sin(angle))

        color = COLORS[mark.side]
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if g.reference:
            painter.setPen(QPen(color, width / 2, Qt.PenStyle.DashLine))
            painter.drawLine(vertex, at(start, 1.5 * radius))
        painter.setPen(QPen(color, width / 2))
        painter.drawPolyline([at(start + sweep * i / 24, radius) for i in range(25)])
        if not self._labels:
            return
        font = QFont(painter.font())
        font.setPixelSize(round(max(12.0, 5 * width)))
        painter.setFont(font)
        size = QFontMetricsF(font).boundingRect(mark.label).adjusted(-3, -1, 3, 1).size()
        # Outward along the bisector until it covers no earlier label.
        for step in range(8):
            center = at(start + sweep / 2, radius + size.width() / 2 + step * size.height())
            box = QRectF(center - QPointF(size.width() / 2, size.height() / 2), size)
            if not any(box.intersects(other) for other in taken):
                break
        taken.append(box)
        painter.fillRect(box, LABEL_BACKGROUND)
        painter.setPen(color)
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, mark.label)
