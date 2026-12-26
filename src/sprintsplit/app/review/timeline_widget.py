"""The timeline under the video: contacts per side, keyframe markers and the current frame.

Click or drag to scrub; click a marker to jump to it, drag it to move it; double-click a contact to zoom to
it (elsewhere: show everything); Ctrl+wheel zooms, the wheel scrolls; the context menu edits events.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QContextMenuEvent,
    QHelpEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import QToolTip, QWidget

from sprintsplit.app.review.overlay import COLORS
from sprintsplit.app.review.timeline import TimelineModel
from sprintsplit.app.support import style
from sprintsplit.app.support.formatting import MeasurementFormatting
from sprintsplit.core.events import EventKind, EventSet, EventSource, KeyframeEvent
from sprintsplit.core.language import tr
from sprintsplit.core.metrics import EVENT_NAMES, SIDE_NAMES
from sprintsplit.core.model import Side

_LEFT_MARGIN, _RIGHT_MARGIN = 22, 8
_LANES: dict[Side | None, int] = {None: 14, Side.LEFT: 38, Side.RIGHT: 62}
_HEIGHT = 76
_SIZE = 6
_GRAB = 8
_DRAG = 4

# Corners of each symbol in units of the marker size.
_SYMBOLS: dict[EventKind, tuple[tuple[float, float], ...]] = {
    EventKind.TOUCHDOWN: ((-1, -1), (1, -1), (0, 1)),
    EventKind.TOE_OFF: ((-1, 1), (1, 1), (0, -1)),
    EventKind.MID_STANCE: ((-0.4, -1), (0.4, -1), (0.4, 1), (-0.4, 1)),
    EventKind.MAX_KNEE_LIFT: ((0, -1.2), (1, 0), (0, 1.2), (-1, 0)),
    EventKind.MAX_HIP_EXTENSION: ((-0.9, -0.9), (0.9, -0.9), (0.9, 0.9), (-0.9, 0.9)),
    EventKind.SET_POSITION: ((-1, -1), (1, -1), (1, 1), (-1, 1)),
    EventKind.MOVEMENT_ONSET: ((-1, -1.2), (1.2, 0), (-1, 1.2)),
    EventKind.REAR_BLOCK_EXIT: ((1, -1), (-1, 0), (1, 1)),
    EventKind.FRONT_BLOCK_EXIT: ((-1, -1), (1, 0), (-1, 1)),
}


def describe(event: KeyframeEvent) -> str:
    """Kind, side, time and how sure the program is, for tooltips and the side panel."""
    parts = [str(EVENT_NAMES[event.kind])]
    if event.side is not None:
        parts.append(str(SIDE_NAMES[event.side]))
    parts.append(MeasurementFormatting.time(event.time))
    if event.source is EventSource.MANUAL:
        parts.append(tr("manuell", "manual"))
    else:
        parts.append(
            tr(
                f"Sicherheit {MeasurementFormatting.percent(event.confidence)}",
                f"confidence {MeasurementFormatting.percent(event.confidence)}",
            )
        )
    return " · ".join(parts)


class TimelineWidget(QWidget):
    seek_requested = Signal(int)
    """A frame position."""
    selected = Signal(object)
    """A `KeyframeEvent` or `None`."""
    move_requested = Signal(object, int)
    """A dragged `KeyframeEvent` and the frame position it was dropped at."""
    menu_requested = Signal(object, int, QPoint)
    """The event under the cursor (or `None`), the frame position and the global position."""

    def __init__(self, model: TimelineModel, uncertain: float, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self._uncertain = uncertain
        self.events = EventSet()
        self.selection: KeyframeEvent | None = None
        self.position = 0
        self._pressed: float | None = None
        self._dragging: KeyframeEvent | None = None
        self._drag_x: float | None = None
        self.setFixedHeight(_HEIGHT)
        self.setAccessibleName(tr("Zeitleiste", "Timeline"))
        self.setToolTip("")

    # --- State ------------------------------------------------------------------------------------------

    def set_events(self, events: EventSet) -> None:
        self.events = events
        if self.selection not in events.events:
            self.select(None)
        self.update()

    def set_position(self, position: int) -> None:
        if position != self.position:
            self.position = position
            if self._pressed is None:  # the window must not move under a held mouse button
                self.model.follow(self.model.times[min(position, len(self.model.times) - 1)])
            if self.selection is not None and self.selection.frame_index != position:
                self.select(None)  # keys must not act on an event the user has left
            self.update()

    def select(self, event: KeyframeEvent | None) -> None:
        self.selection = event
        self.selected.emit(event)
        self.update()

    # --- Geometry ---------------------------------------------------------------------------------------

    def _width(self) -> float:
        return self.width() - _LEFT_MARGIN - _RIGHT_MARGIN

    def x_of(self, time: float) -> float:
        return _LEFT_MARGIN + self.model.x_of(time, self._width())

    def marker_point(self, event: KeyframeEvent) -> QPointF:
        return QPointF(self.x_of(event.time), _LANES[event.side])

    def event_at(self, point: QPointF) -> KeyframeEvent | None:
        near = [
            (abs(p.x() - point.x()), i, e)
            for i, e in enumerate(self.events.events)
            if abs((p := self.marker_point(e)).x() - point.x()) <= _GRAB and abs(p.y() - point.y()) <= 12
        ]
        return min(near)[2] if near else None

    def _position_at(self, x: float) -> int:
        return self.model.position_at(x - _LEFT_MARGIN, self._width())

    # --- Painting ---------------------------------------------------------------------------------------

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(style.SURFACE))
        for side, label in ((Side.LEFT, "L"), (Side.RIGHT, "R")):
            painter.setPen(QPen(QColor(style.LINE_STRONG), 1))
            painter.drawLine(QPointF(_LEFT_MARGIN, _LANES[side]), QPointF(self.width(), _LANES[side]))
            painter.setPen(QColor(style.TEXT_MUTED))
            painter.drawText(6, _LANES[side] + 4, label)
        painter.setClipRect(QRectF(_LEFT_MARGIN - _SIZE, 0, self._width() + 2 * _SIZE, _HEIGHT))
        for contact in self.events.contacts():
            if contact.side is None:
                continue
            color = COLORS[contact.side]
            left, right = self.x_of(contact.touchdown.time), self.x_of(contact.toe_off.time)
            bar = QRectF(left, _LANES[contact.side] - 4, max(1.0, right - left), 8)
            painter.fillRect(bar, QColor(color.red(), color.green(), color.blue(), 90))
        for keyframe in self.events.events:
            self._paint_marker(painter, keyframe)
        x = self.x_of(self.model.times[min(self.position, len(self.model.times) - 1)])
        painter.setPen(QPen(QColor(style.NAVY), 2))
        painter.drawLine(QPointF(x, 0), QPointF(x, _HEIGHT))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(style.NAVY))
        painter.drawPolygon(QPolygonF([QPointF(x - 5, 0), QPointF(x + 5, 0), QPointF(x, 6)]))
        if self.hasFocus():
            painter.setClipping(False)
            painter.setPen(QPen(QColor(style.NAVY), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
        painter.end()

    def _paint_marker(self, painter: QPainter, event: KeyframeEvent) -> None:
        center = self.marker_point(event)
        if event is self._dragging and self._drag_x is not None:
            center.setX(self._drag_x)
        symbol = QPolygonF([center + QPointF(x * _SIZE, y * _SIZE) for x, y in _SYMBOLS[event.kind]])
        color = COLORS[event.side] if event.side is not None else QColor(style.NAVY)  # white is for video
        uncertain = event.source is EventSource.AUTOMATIC and event.confidence < self._uncertain
        painter.setPen(QPen(color, 1.5))
        painter.setBrush(Qt.BrushStyle.NoBrush if uncertain else color)  # hollow: uncertain
        painter.drawPolygon(symbol)
        if uncertain:
            painter.setPen(QColor(style.TEXT))
            painter.drawText(center + QPointF(_SIZE, -_SIZE / 2), "?")
        if event.source is EventSource.MANUAL:  # underlined: set by hand
            painter.setPen(QPen(QColor(style.TEXT), 2))
            painter.drawLine(center + QPointF(-_SIZE, _SIZE + 3), center + QPointF(_SIZE, _SIZE + 3))
        if event == self.selection:
            painter.setPen(QPen(QColor(style.NAVY), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(center, _SIZE + 4, _SIZE + 4)

    # --- Input ------------------------------------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() is not Qt.MouseButton.LeftButton:
            return
        point = event.position()
        self._pressed = point.x()
        self._dragging = self.event_at(point)
        self._drag_x = None
        self.select(self._dragging)
        if self._dragging is None:
            self.seek_requested.emit(self._position_at(point.x()))
        else:
            self.seek_requested.emit(self._dragging.frame_index)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pressed is None:
            return
        x = event.position().x()
        if self._dragging is None:
            self.seek_requested.emit(self._position_at(x))
        elif self._drag_x is not None or abs(x - self._pressed) > _DRAG:
            self._drag_x = self.x_of(self.model.times[self._position_at(x)])  # snaps to frames
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        dragged, x = self._dragging, self._drag_x
        self._pressed = self._dragging = self._drag_x = None
        if dragged is not None and x is not None:
            self.move_requested.emit(dragged, self._position_at(x))
        self.update()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        time = self.model.time_at(event.position().x() - _LEFT_MARGIN, self._width())
        contact = next(
            (c for c in self.events.contacts() if c.touchdown.time <= time <= c.toe_off.time), None
        )
        if contact is None:
            self.model.reset()
        else:
            self.model.show(contact.touchdown.time, contact.toe_off.time)
        self.update()

    def wheelEvent(self, event: QWheelEvent) -> None:
        steps = (event.angleDelta().y() or event.angleDelta().x()) / 120
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            anchor = self.model.time_at(event.position().x() - _LEFT_MARGIN, self._width())
            self.model.zoom(1.25**steps, anchor)
        else:
            self.model.pan(-steps * (self.model.end - self.model.start) / 10)
        self.update()

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        if event.reason() is QContextMenuEvent.Reason.Keyboard:  # at the current frame
            self.menu_requested.emit(self.selection, self.position, event.globalPos())
            return
        point = QPointF(event.pos())
        found = self.event_at(point)
        self.select(found)
        self.menu_requested.emit(found, self._position_at(point.x()), event.globalPos())

    def event(self, event: QEvent) -> bool:
        if isinstance(event, QHelpEvent) and event.type() is QEvent.Type.ToolTip:
            found = self.event_at(QPointF(event.pos()))
            if found is None:
                QToolTip.hideText()
            else:
                QToolTip.showText(event.globalPos(), describe(found), self)
            return True
        return super().event(event)
