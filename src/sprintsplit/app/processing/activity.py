"""The live activity: the running analysis as a dark island in the bar, whatever page is shown."""

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QEnterEvent, QFont, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QPushButton, QSizePolicy, QWidget

from sprintsplit.app.library.model import LibraryModel
from sprintsplit.app.support import style
from sprintsplit.app.support.errors import report
from sprintsplit.app.support.formatting import MeasurementFormatting
from sprintsplit.core.language import tr
from sprintsplit.storage.errors import StorageError


class ActivityCapsule(QPushButton):
    """A ring that closes with the progress, the video and how many wait; hidden while nothing runs."""

    def __init__(self, model: LibraryModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._model = model
        self._name = ""
        self._progress = 0.0
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setToolTip(tr("Zu den Analysen", "To the analyses"))
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        model.queue.changed.connect(self.refresh)
        model.queue.progressed.connect(self.refresh)
        self.refresh()

    def sizeHint(self) -> QSize:
        return QSize(216, 46)

    def refresh(self, *_: object) -> None:
        running = next(iter(self._model.queue.progress.items()), None)
        if running is not None:
            analysis_id, self._progress = running
            try:
                self._name = self._model.library.analysis(analysis_id).video_path.name
            except StorageError as e:  # deleted while it runs
                report(e, f"Reading the running analysis {analysis_id}")
                running = None
        self.setVisible(running is not None)
        self.setAccessibleName(f"{self._name}: {self._line()}")
        self.update()

    def _line(self) -> str:
        waiting = self._model.queue.waiting
        percent = MeasurementFormatting.percent(self._progress)
        return (
            tr(f"{percent} · {waiting} in der Schlange", f"{percent} · {waiting} queued")
            if waiting
            else tr(f"{percent} berechnet", f"{percent} calculated")
        )

    def enterEvent(self, event: QEnterEvent) -> None:
        super().enterEvent(event)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(style.NAVY_LINE if self.underMouse() or self.hasFocus() else style.NAVY))
        painter.drawRoundedRect(rect, 23, 23)
        ring = QRectF(12, rect.center().y() - 12, 24, 24)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(style.NAVY_BORDER), 4))
        painter.drawEllipse(ring)
        painter.setPen(QPen(QColor(style.ACCENT_ON_DARK), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawArc(ring, 90 * 16, -round(self._progress * 360 * 16))
        left, width = 48, self.width() - 66
        for text, pixels, weight, color, top in (
            (self._name, 13, QFont.Weight.Bold, style.ON_NAVY, 6),
            (self._line(), 12, QFont.Weight.Normal, style.ON_NAVY_MUTED, 23),
        ):
            font = QFont(style.TEXT_FONT)
            font.setPixelSize(pixels)
            font.setWeight(weight)
            painter.setFont(font)
            painter.setPen(QColor(color))
            shown = painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideMiddle, width)
            painter.drawText(QRectF(left, top, width, 18), Qt.AlignmentFlag.AlignVCenter, shown)
        painter.end()
