"""One angle over the frames, left and right, with the keyframes and the current position; a click seeks.

Drawn with `QPainter`, like the timeline: a plotting library would be a dependency for two polylines.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import hypot

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from sprintsplit.app.review.overlay import COLORS
from sprintsplit.app.support.formatting import MeasurementFormatting
from sprintsplit.core.language import tr
from sprintsplit.core.model import Side

_LEFT, _TOP, _BOTTOM = 40, 18, 4


class AngleChart(QWidget):
    seek_requested = Signal(int)
    """Video frame index."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.title = title
        self.setMinimumHeight(110)
        self.setAccessibleName(
            tr(
                f"{title} über die Zeit: links durchgezogen, rechts gestrichelt",
                f"{title} over time: left solid, right dashed",
            )
        )
        self._series: Mapping[Side, Sequence[float | None]] = {}
        self._first = 0
        self._keyframes: Sequence[int] = ()
        self._times: Sequence[float] = ()
        self._position: int | None = 0

    def set_data(
        self,
        series: Mapping[Side, Sequence[float | None]],
        first: int,
        times: Sequence[float],
        keyframes: Sequence[int],
    ) -> None:
        """`times`: presentation time of every value, from frame `first` on; the x axis is linear in it."""
        self._series, self._first, self._times, self._keyframes = series, first, times, keyframes
        self.update()

    def set_position(self, frame: int | None) -> None:
        """`None` draws no position."""
        self._position = frame
        self.update()

    def _x(self, frame: int) -> float:
        if not self._times:
            return _LEFT
        time = self._times[min(max(frame - self._first, 0), len(self._times) - 1)]
        span = max(self._times[-1] - self._times[0], 1e-9)
        return _LEFT + (time - self._times[0]) / span * (self.width() - _LEFT - 4)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._times and event.button() == Qt.MouseButton.LeftButton:
            x = event.position().x()
            frames = range(self._first, self._first + len(self._times))
            self.seek_requested.emit(min(frames, key=lambda frame: abs(self._x(frame) - x)))

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.drawText(
            QPointF(0, 12), tr(f"{self.title} (links —, rechts - -)", f"{self.title} (left —, right - -)")
        )
        numbers = [v for series in self._series.values() for v in series if v is not None]
        if numbers:
            low, high = min(numbers), max(numbers)
            height = self.height() - _TOP - _BOTTOM

            def y(value: float) -> float:
                return _TOP + (high - value) / max(high - low, 1e-6) * height

            painter.drawText(QPointF(0, _TOP + 10), MeasurementFormatting.angle(high))
            painter.drawText(QPointF(0, self.height() - _BOTTOM), MeasurementFormatting.angle(low))
            painter.setPen(QPen(self.palette().mid().color(), 1))
            for frame in self._keyframes:
                painter.drawLine(QPointF(self._x(frame), _TOP), QPointF(self._x(frame), _TOP + height))
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            for side, series in self._series.items():
                style = Qt.PenStyle.SolidLine if side is Side.LEFT else Qt.PenStyle.DashLine
                painter.setPen(QPen(COLORS[side], 1.5, style))
                pen = painter.pen()
                previous, length = None, 0.0
                for i, value in enumerate(series):  # gaps stay gaps
                    point = None if value is None else QPointF(self._x(self._first + i), y(value))
                    if previous is not None and point is not None:
                        # Segment by segment is much faster than one long path; the offset (in pen widths)
                        # carries the dashes over, which otherwise would start anew in every segment.
                        pen.setDashOffset(length / pen.widthF())
                        painter.setPen(pen)
                        painter.drawLine(previous, point)
                        length += hypot(point.x() - previous.x(), point.y() - previous.y())
                    previous = point
            if self._position is not None:
                painter.setPen(QPen(self.palette().text().color(), 1))
                x = self._x(self._position)
                painter.drawLine(QPointF(x, _TOP), QPointF(x, _TOP + height))
        painter.end()
