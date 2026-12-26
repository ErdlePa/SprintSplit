"""The results beside the video: the main figures, and on request further figures, the steps and angle
curves."""

from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QKeyEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from sprintsplit.app.results.chart import AngleChart
from sprintsplit.app.results.model import (
    CHARTS,
    FigureTable,
    angle_series,
    figure_table,
    length_note,
    step_table,
)
from sprintsplit.app.review.model import ReviewModel
from sprintsplit.app.support.style import Card, section_title
from sprintsplit.core.language import tr
from sprintsplit.core.modes import RUN_NAMES, RunMode

_TABLE_KEYS = {
    Qt.Key.Key_Left,
    Qt.Key.Key_Right,
    Qt.Key.Key_Up,
    Qt.Key.Key_Down,
    Qt.Key.Key_Delete,
    Qt.Key.Key_Backspace,
    Qt.Key.Key_R,
    Qt.Key.Key_Comma,
    Qt.Key.Key_Period,
}


class _Table(QTableWidget):
    """Read-only and as tall as its rows; the selection can be copied into a spreadsheet, a click on a value
    seeks to the frame it was measured at."""

    seek_requested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(26)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.horizontalHeader().setDefaultAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self._frames: list[list[int | None]] = []
        self.cellClicked.connect(self._jump)
        shortcut = QShortcut(QKeySequence.StandardKey.Copy, self)
        shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        shortcut.activated.connect(self.copy)

    def event(self, event: QEvent) -> bool:
        # The review's keys correct joints and events; in a table they must only move around in it.
        if (
            event.type() == QEvent.Type.ShortcutOverride
            and isinstance(event, QKeyEvent)
            and event.key() in _TABLE_KEYS
            and not event.modifiers() & Qt.KeyboardModifier.ControlModifier
        ):
            event.accept()
            return True
        return super().event(event)

    def fill(self, table: FigureTable) -> None:
        self.clear()
        self.setColumnCount(len(table.header))
        self.setRowCount(len(table.rows))
        self.setHorizontalHeaderLabels(table.header)
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        for r, row in enumerate(table.rows):
            for c, text in enumerate(row):
                item = QTableWidgetItem(text)
                if c > 0 and not text[:1].isalpha():
                    item.setTextAlignment(right)
                self.setItem(r, c, item)
            if r < len(table.tips):
                self.cell(r, 0).setToolTip(table.tips[r])
        for c in range(1, len(table.header)):
            numbers = not any(row[c][:1].isalpha() for row in table.rows)
            if numbers and (header := self.horizontalHeaderItem(c)):
                header.setTextAlignment(right)
        # Names take the room that is left, numbers what they need.
        names = QHeaderView.ResizeMode.Stretch if table.tips else QHeaderView.ResizeMode.ResizeToContents
        self.horizontalHeader().setSectionResizeMode(0, names)
        self._frames = table.frames
        height = self.horizontalHeader().sizeHint().height() + 26 * len(table.rows) + 2
        self.setFixedHeight(height + (self.horizontalScrollBar().sizeHint().height() if self._wide() else 0))

    def _wide(self) -> bool:
        return self.horizontalHeader().length() > self.viewport().width()

    def _jump(self, row: int, column: int) -> None:
        if QApplication.keyboardModifiers() != Qt.KeyboardModifier.NoModifier:
            return  # selecting cells to copy
        if row < len(self._frames) and (frame := self._frames[row][column]) is not None:
            self.seek_requested.emit(frame)

    def cell(self, row: int, column: int) -> QTableWidgetItem:
        item = self.item(row, column)
        assert item is not None  # every cell is filled
        return item

    def text(self) -> str:
        """The selected cells (all if none), tab separated with the header."""
        chosen = {(i.row(), i.column()) for i in self.selectedIndexes()}
        chosen = chosen or {(r, c) for r in range(self.rowCount()) for c in range(self.columnCount())}
        columns = sorted({c for _, c in chosen})
        header = [self.horizontalHeaderItem(c) for c in columns]
        lines = ["\t".join("" if h is None else h.text() for h in header)]
        for row in sorted({r for r, _ in chosen}):
            cells = [self.cell(row, c).text() if (row, c) in chosen else "" for c in columns]
            lines.append("\t".join(cells))
        return "\n".join(lines)

    def copy(self) -> None:
        QApplication.clipboard().setText(self.text())


class Dashboard(QScrollArea):
    seek_requested = Signal(int)
    """Video frame index."""

    def __init__(self, model: ReviewModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        content = Card("", 8)
        layout = content.body
        layout.setContentsMargins(14, 12, 14, 14)
        assert content.title is not None  # a card with a title
        self.title = content.title
        self.note = QLabel()
        self.note.setObjectName("subheading")
        self.note.setWordWrap(True)
        self.figures = _Table()
        self.details_button = QPushButton(tr("Details anzeigen  ▾", "Show details  ▾"))
        self.details_button.setCheckable(True)
        self.details_button.toggled.connect(self._show_details)
        self.details = QWidget()
        more = QVBoxLayout(self.details)
        more.setContentsMargins(0, 0, 0, 0)
        more.setSpacing(6)
        self.more_figures = _Table()
        self.steps_title = section_title(tr("Schritte", "Steps"))
        self.steps = _Table()
        for part in (
            section_title(tr("Weitere Kennzahlen", "More metrics")),
            self.more_figures,
            self.steps_title,
            self.steps,
        ):
            more.addWidget(part)
        more.addWidget(section_title(tr("Winkelverläufe", "Angles over time")))
        self.charts = [AngleChart(str(title)) for title, _ in CHARTS]
        for chart in self.charts:
            chart.seek_requested.connect(self.seek_requested)
            more.addWidget(chart)
        self.details.hide()
        for widget in (self.note, self.figures):
            layout.addWidget(widget)
        layout.addWidget(self.details_button, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addSpacing(4)
        layout.addWidget(self.details)
        layout.addStretch()
        for table in self.tables():
            table.seek_requested.connect(self.seek_requested)
        self.setWidget(content)
        self.setWidgetResizable(True)
        model.corrections.changed.connect(self.refresh)

    def tables(self) -> tuple[_Table, ...]:
        return (self.figures, self.more_figures, self.steps)

    def _show_details(self, shown: bool) -> None:
        self.details.setVisible(shown)
        self.details_button.setText(
            tr("Details ausblenden  ▴", "Hide details  ▴")
            if shown
            else tr("Details anzeigen  ▾", "Show details  ▾")
        )
        self.refresh()

    def refresh(self) -> None:
        if self.isHidden():
            return  # filled when shown
        model, corrections = self.model, self.model.corrections
        mode = model.result.manifest.mode
        kind = "" if mode is None else f" · {RUN_NAMES[mode]}"
        self.title.setText(tr(f"Kennzahlen{kind}", f"Metrics{kind}"))
        note = length_note(model.result.athlete.quality, model.calibration)
        if mode is None:
            note = tr(
                "Keine Art des Laufs gewählt, daher keine Kennzahlen.",
                "No type of run chosen, so no metrics.",
            )
        self.note.setText(note)
        self.note.setVisible(bool(note))
        if mode is None:
            for table in self.tables():
                table.fill(FigureTable([]))
            return
        values, events = corrections.values, corrections.events
        self.figures.fill(figure_table(values, events, mode))
        if not self.details_button.isChecked():
            return
        self.more_figures.fill(figure_table(values, events, mode, details=True))
        steps = mode is RunMode.TOP_SPEED  # a start shows its steps above already
        self.steps_title.setVisible(steps)
        self.steps.setVisible(steps)
        if steps:
            self.steps.fill(step_table(values, events, mode))
        sequence = model.result.athlete.processed
        series = angle_series(sequence, model.direction, model.first, model.end)
        keyframes = [e.frame_index for e in events.of()]
        times = [f.time for f in sequence.frames[model.first : model.end]]
        for chart, data in zip(self.charts, series, strict=True):
            chart.set_data(data, model.first, times, keyframes)
        self.set_position(model.index)

    def set_position(self, frame: int) -> None:
        for chart in self.charts:
            chart.set_position(frame)
