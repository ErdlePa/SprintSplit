"""The history of one athlete: a chart per key figure and the values as a table."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from sprintsplit.app.history.model import HistoryPoint, figure_label, shown_figures
from sprintsplit.app.support.formatting import UNIT_FORMATS, day_text
from sprintsplit.app.support.texts import MODE_NAMES
from sprintsplit.core.language import tr
from sprintsplit.core.metrics import METRICS
from sprintsplit.core.modes import RunMode
from sprintsplit.storage.library import AnalysisMode

_LEFT, _TOP, _BOTTOM = 70, 18, 18


class HistoryChart(QWidget):
    """One value over the dates, with a dot per analysis; the x axis is linear in time."""

    def __init__(
        self,
        title: str,
        points: Sequence[tuple[datetime, float]],
        text: Callable[[float], str],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.title, self.points, self._text = title, points, text
        self.setMinimumHeight(130)
        values = ", ".join(f"{day_text(when.astimezone())} {text(value)}" for when, value in points)
        self.setAccessibleName(tr(f"{title} im Verlauf: {values}", f"{title} over time: {values}"))

    def paintEvent(self, event: QPaintEvent) -> None:
        if not self.points:
            return
        painter = QPainter(self)
        painter.drawText(QPointF(0, 12), self.title)
        low, high = min(v for _, v in self.points), max(v for _, v in self.points)
        first, last = self.points[0][0], self.points[-1][0]
        width, height = self.width() - _LEFT - 8, self.height() - _TOP - _BOTTOM - 8

        def at(when: datetime, value: float) -> QPointF:
            span = (last - first).total_seconds()
            x = 0.5 if span == 0 else (when - first).total_seconds() / span
            y = 0.5 if high - low < 1e-9 else (high - value) / (high - low)
            return QPointF(_LEFT + x * width, _TOP + 4 + y * height)

        painter.drawText(QPointF(0, _TOP + 12), self._text(high))
        if high - low >= 1e-9:
            painter.drawText(QPointF(0, _TOP + 4 + height), self._text(low))
        painter.drawText(QPointF(_LEFT, self.height() - 4), day_text(first.astimezone()))
        end = day_text(last.astimezone())
        painter.drawText(
            QPointF(self.width() - painter.fontMetrics().horizontalAdvance(end) - 4, self.height() - 4), end
        )
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(self.palette().text().color(), 1.5))
        painter.setBrush(self.palette().text())
        places = [at(when, value) for when, value in self.points]
        painter.drawPolyline(places)
        for place in places:
            painter.drawEllipse(place, 3, 3)
        painter.end()


class HistoryDialog(QDialog):
    def __init__(
        self,
        name: str,
        points: Sequence[HistoryPoint],
        skipped: Sequence[str],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr(f"Verlauf – {name}", f"History – {name}"))
        self.resize(720, 640)
        self._points = points
        self.mode = QComboBox()
        self.mode.setAccessibleName(tr("Modus", "Type of run"))
        for mode in RunMode:
            if any(p.mode is mode for p in points):
                self.mode.addItem(str(MODE_NAMES[AnalysisMode(mode.value)]), mode.value)
        self.charts: list[HistoryChart] = []
        self._charts = QVBoxLayout()
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.setMinimumHeight(180)
        content = QWidget()
        inner = QVBoxLayout(content)
        inner.addLayout(self._charts)
        inner.addWidget(self.table)
        inner.addStretch()
        scroll = QScrollArea()
        scroll.setWidget(content)
        scroll.setWidgetResizable(True)
        notes = [
            tr(
                "Mittelwerte je Analyse, nach dem Tag des Imports.",
                "Averages per analysis, by the day of import.",
            )
        ]
        if not points:
            notes.append(
                tr("Noch keine fertige Analyse mit Kennzahlen.", "No finished analysis with metrics yet.")
            )
        notes += skipped
        note = QLabel("\n".join(notes))
        note.setWordWrap(True)
        note.setTextFormat(Qt.TextFormat.PlainText)  # file names are shown as they are
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.mode)
        layout.addWidget(scroll, 1)
        layout.addWidget(note)
        layout.addWidget(buttons)
        self.mode.currentIndexChanged.connect(lambda _: self._show())
        self._show()

    def _show(self) -> None:
        for chart in self.charts:
            self._charts.removeWidget(chart)
            chart.deleteLater()
        self.charts = []
        data = self.mode.currentData()
        self.table.setVisible(data is not None)
        if data is None:
            return
        mode = RunMode(data)
        points = [p for p in self._points if p.mode is mode]
        figures = shown_figures(points, mode)
        for figure in figures:
            definition = METRICS[figure[0]]
            values = [(p.imported, p.values[figure]) for p in points if figure in p.values]
            chart = HistoryChart(figure_label(figure), values, UNIT_FORMATS[definition.unit])
            chart.setToolTip(str(definition.description))
            self.charts.append(chart)
            self._charts.addWidget(chart)
        header = ["Import", "Video", *map(figure_label, figures)]
        self.table.clear()
        self.table.setColumnCount(len(header))
        self.table.setRowCount(len(points))
        self.table.setHorizontalHeaderLabels(header)
        for row, point in enumerate(points):
            cells = [day_text(point.imported.astimezone()), point.video]
            cells += [
                UNIT_FORMATS[METRICS[f[0]].unit](point.values[f]) if f in point.values else "–"
                for f in figures
            ]
            for column, text in enumerate(cells):
                self.table.setItem(row, column, QTableWidgetItem(text))
        self.table.resizeColumnsToContents()
