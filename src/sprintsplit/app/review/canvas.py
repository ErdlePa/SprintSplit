"""Shows the current video frame with the overlay.

Wheel zooms, dragging the picture pans, a click picks a person. While `editable`, a joint can be dragged
(with a magnifier) or moved with the arrow keys, and the context menu places missing ones. Calibration
markers (cones and lane line ends) are dragged or moved the same way; their context menu removes them.
"""

import dataclasses

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QContextMenuEvent,
    QImage,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from sprintsplit.app.review.image_space import ImageSpace
from sprintsplit.app.review.overlay import SELECTION_COLOR, Marks, OverlayRenderer
from sprintsplit.app.support import style
from sprintsplit.core.geometry import Vector2
from sprintsplit.core.model import Joint, Keypoint, PoseCandidate

_CLICK_DISTANCE = 4
_GRAB = 10
_LOUPE = 200
_LOUPE_ZOOM = 4
_NUDGE_COMMIT_MS = 400
_CONE_COLOR = QColor(60, 220, 90)
_SECOND_CONE_COLOR = QColor(70, 130, 255)
_CROSS_LINE_COLOR = QColor(255, 90, 230)


class VideoCanvas(QWidget):
    clicked = Signal(object)
    """A click without dragging, as `Vector2` in image pixels."""
    joint_moved = Signal(int, object, object)
    """Pose frame position, `Joint` and its new `Vector2` in image pixels."""
    marker_moved = Signal(int, object)
    """Index of a calibration marker and its new `Vector2` in image pixels."""
    marker_menu_requested = Signal(int, QPoint)
    """Index of the marker under the cursor and the global position."""
    menu_requested = Signal(object, QPoint)
    """The point under the cursor in image pixels and the global position."""

    def __init__(self, image_width: int, image_height: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.space = ImageSpace(image_width, image_height, 320, 240)
        self._image: QImage | None = None
        self.pose: PoseCandidate | None = None
        self.center_of_mass: Vector2 | None = None
        self.marks = Marks()
        self._renderer = OverlayRenderer()
        self._pressed: QPoint | None = None
        self._last = QPoint()
        self._dragged = False
        self.editable = False
        self.selected: Joint | None = None
        self.frame = 0
        """Pose frame position of `pose`."""
        self.markers: tuple[Vector2, ...] = ()
        """Calibration points in image pixels; empty unless calibrating."""
        self.marker: int | None = None
        """The selected marker."""
        self.grid: tuple[tuple[Vector2, Vector2], ...] = ()
        """Lines of the calibrated plane, in image pixels."""
        self.cone_count = 0
        """The first markers are cones, the next `second_count` those of the second row; the others are the
        ends of lines, two by two."""
        self.second_count = 0
        self.cross_lines: frozenset[int] = frozenset()
        """The lines (counted from the first) that run across the lanes."""
        self.calibrating = False
        """Clicks and drags are for the markers."""
        self.line_start: Vector2 | None = None
        """The first end of a lane line being set by hand."""
        self._preview: Vector2 | None = None
        """Where the selected joint or marker is being moved to, not saved yet."""
        self._dragging = False
        # Arrow keys save once they pause: computing everything anew takes too long for every press.
        self._idle = QTimer(self)
        self._idle.setSingleShot(True)
        self._idle.timeout.connect(self.commit)

    def show_image(self, image: NDArray[np.uint8]) -> None:
        height, width, _ = image.shape
        # `copy`: the QImage must not depend on the array's lifetime.
        self._image = QImage(image.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()
        self.update()

    def current_space(self) -> ImageSpace:
        return dataclasses.replace(self.space, view_width=self.width(), view_height=self.height())

    # --- Joints -----------------------------------------------------------------------------------------

    def go_to(self, frame: int) -> None:
        """Call before showing the pose of another frame: saves a pending move and drops the selection."""
        if frame != self.frame:
            self.commit()
            self.deselect()
            self.frame = frame

    def deselect(self) -> None:
        self.selected = self.marker = self._preview = self.line_start = None
        self._dragging = False
        self.update()

    def commit(self) -> None:
        self._idle.stop()
        point, self._preview = self._preview, None
        shown = self._selected_position()
        if point is None or (shown is not None and (point - shown).length <= 1e-6):  # moved there and back
            return
        if self.marker is not None:
            self.marker_moved.emit(self.marker, point)
        elif self.selected is not None and self.pose is not None:
            self.joint_moved.emit(self.frame, self.selected, point)

    def nudge(self, dx: float, dy: float) -> bool:
        """Moves the selected joint or marker by image pixels; `False` if there is none to move."""
        if not self.editable and self.marker is None:
            return False
        base = self._preview or self._selected_position()
        if base is None:
            return False
        moved = base + Vector2(dx, dy)
        # A cone or line carried along with the camera may lie outside the picture.
        self._preview = moved if self.marker is not None else self._inside(moved)
        self._idle.start(_NUDGE_COMMIT_MS)
        self.update()
        return True

    def _inside(self, point: Vector2) -> Vector2:
        """No joint outside the picture."""
        return Vector2(
            min(max(point.x, 0.0), self.space.image_width), min(max(point.y, 0.0), self.space.image_height)
        )

    def _selected_position(self) -> Vector2 | None:
        if self.marker is not None:
            return self.markers[self.marker] if self.marker < len(self.markers) else None
        if self.selected is None or self.pose is None:
            return None
        return self.pose.position(self.selected)

    def marker_at(self, x: float, y: float) -> int | None:
        space = self.current_space()
        near = []
        for i, point in enumerate(self.markers):
            px, py = space.to_view(point)
            near.append((abs(complex(px - x, py - y)), i))
        distance, found = min(near, default=(float("inf"), None))
        return found if distance <= _GRAB else None

    def joint_at(self, x: float, y: float) -> Joint | None:
        if self.pose is None:
            return None
        space = self.current_space()
        near = []
        for joint, keypoint in self.pose.joints.items():
            jx, jy = space.to_view(keypoint.position)
            near.append((abs(complex(jx - x, jy - y)), joint))
        distance, found = min(near, default=(float("inf"), None))
        return found if distance <= _GRAB else None

    # --- Painting ---------------------------------------------------------------------------------------

    def paintEvent(self, event: QPaintEvent) -> None:
        space = self.current_space()
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(style.NAVY))
        if self._image is not None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            x, y = space.origin
            target = QRectF(x, y, space.image_width * space.scale, space.image_height * space.scale)
            painter.drawImage(target, self._image)
        pose = self.pose
        if pose is not None and self.selected is not None and self._preview is not None:
            pose = pose.replacing(self.selected, Keypoint(self._preview))
        marks = dataclasses.replace(self.marks, selected=self.selected)
        # A skeleton running out of the picture leaves it, not the picture's surround.
        x, y = space.origin
        painter.setClipRect(QRectF(x, y, space.image_width * space.scale, space.image_height * space.scale))
        self._renderer.paint(painter, space, pose, self.center_of_mass, marks)
        # Cones and lines carried along with a moving camera may have left the picture: they too.
        self._paint_markers(painter, space)
        painter.setClipping(False)
        if self._dragging and self._preview is not None:
            self._paint_loupe(painter, space, self._preview)
        painter.end()

    def _paint_markers(self, painter: QPainter, space: ImageSpace) -> None:
        markers = list(self.markers)
        if self.marker is not None and self._preview is not None and self.marker < len(markers):
            markers[self.marker] = self._preview
        view = [QPointF(*space.to_view(p)) for p in markers]
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(Qt.GlobalColor.cyan, 1))
        for a, b in self.grid:
            painter.drawLine(QPointF(*space.to_view(a)), QPointF(*space.to_view(b)))
        chosen = self._chosen_markers()
        cones = self.cone_count + self.second_count
        ends = view[cones:]
        for line, (start, end) in enumerate(zip(ends[::2], ends[1::2], strict=False)):
            selected = cones + 2 * line in chosen
            painter.setPen(
                QPen(
                    SELECTION_COLOR
                    if selected
                    else _CROSS_LINE_COLOR
                    if line in self.cross_lines
                    else QColor(Qt.GlobalColor.yellow),
                    3 if selected else 2,
                )
            )
            painter.drawLine(start, end)
            for point in (start, end):
                painter.drawEllipse(point, 5, 5)
        for i, point in enumerate(view[:cones]):
            own = _CONE_COLOR if i < self.cone_count else _SECOND_CONE_COLOR
            color = SELECTION_COLOR if i in chosen else own
            painter.setPen(QPen(color, 3 if i in chosen else 2))
            painter.setBrush(QColor(color.red(), color.green(), color.blue(), 90))
            painter.drawEllipse(point, 8, 8)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if self.line_start is not None:
            painter.setPen(QPen(SELECTION_COLOR, 2, Qt.PenStyle.DashLine))
            painter.drawEllipse(QPointF(*space.to_view(self.line_start)), 6, 6)

    def _chosen_markers(self) -> set[int]:
        """The selected marker, and the other end of its line."""
        if self.marker is None:
            return set()
        cones = self.cone_count + self.second_count
        if self.marker < cones:
            return {self.marker}
        first = cones + (self.marker - cones) // 2 * 2
        return {first, first + 1}

    def _paint_loupe(self, painter: QPainter, space: ImageSpace, point: Vector2) -> None:
        """The surroundings of the dragged joint, magnified, in a corner away from it."""
        if self._image is None:
            return
        left = space.to_view(point)[0] > self.width() / 2
        target = QRectF(0 if left else self.width() - _LOUPE, 0, _LOUPE, _LOUPE)
        per_pixel = self._image.width() / space.image_width
        side = _LOUPE / (_LOUPE_ZOOM * space.scale)
        source = QRectF(0, 0, side * per_pixel, side * per_pixel)
        source.moveCenter(QPointF(point.x * per_pixel, (space.image_height - point.y) * per_pixel))
        painter.fillRect(target, Qt.GlobalColor.black)
        painter.drawImage(target, self._image, source)
        painter.setPen(QPen(SELECTION_COLOR, 1))
        c = target.center()
        painter.drawLine(c - QPointF(12, 0), c + QPointF(12, 0))
        painter.drawLine(c - QPointF(0, 12), c + QPointF(0, 12))
        painter.drawRect(target)

    # --- Input ------------------------------------------------------------------------------------------

    def wheelEvent(self, event: QWheelEvent) -> None:
        position = event.position()
        factor = 1.2 ** (event.angleDelta().y() / 120)
        self.space = self.current_space().zoomed(factor, position.x(), position.y())
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() is not Qt.MouseButton.LeftButton:
            return
        self._pressed = self._last = event.position().toPoint()
        self._dragged = False
        x, y = event.position().x(), event.position().y()
        if self.calibrating:
            self.commit()
            self.marker = self.marker_at(x, y)
            self._dragging = self.marker is not None
            self.update()
        elif self.editable:
            self.commit()
            self.selected = self.joint_at(x, y)
            self._dragging = self.selected is not None
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pressed is None:
            return
        position = event.position().toPoint()
        self._dragged |= (position - self._pressed).manhattanLength() > _CLICK_DISTANCE
        if self._dragged and self._dragging:
            point = self.current_space().to_image(event.position().x(), event.position().y())
            self._preview = self._inside(point)
            self.update()
        elif self._dragged and self.space.zoom > 1:
            step = QPointF(position - self._last)
            pan = (self.space.pan[0] + step.x(), self.space.pan[1] + step.y())
            self.space = dataclasses.replace(self.space, pan=pan)
            self.update()
        self._last = position

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            self._dragging = False
            self.commit()
            self.update()
        elif self._pressed is not None and not self._dragged:
            position = event.position()
            self.clicked.emit(self.current_space().to_image(position.x(), position.y()))
        self._pressed = None

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        position = event.pos()
        if self.calibrating:
            if (found := self.marker_at(position.x(), position.y())) is not None:
                self.marker_menu_requested.emit(found, event.globalPos())
            else:
                point = self._inside(self.current_space().to_image(position.x(), position.y()))
                self.menu_requested.emit(point, event.globalPos())
            return
        if not self.editable:
            return
        self.commit()
        self.selected = self.joint_at(position.x(), position.y())
        self.update()
        point = self._inside(self.current_space().to_image(position.x(), position.y()))
        self.menu_requested.emit(point, event.globalPos())
