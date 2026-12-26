"""The analyses of a session, of an athlete or all: big rows with their key figures and one action each."""

from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from sprintsplit.app.help.texts import explain
from sprintsplit.app.library.model import Filter, LibraryModel
from sprintsplit.app.library.rows import COLUMN_NAMES, ROW_HEIGHT, Column, Role, RowDelegate
from sprintsplit.app.library.trim import TrimDialog
from sprintsplit.app.support import style
from sprintsplit.app.support.controls import SegmentedControl
from sprintsplit.app.support.errors import UserFacingError, in_current_language, report
from sprintsplit.app.support.formatting import MeasurementFormatting, day_text
from sprintsplit.app.support.style import Card
from sprintsplit.app.support.texts import (
    CHOOSABLE_MODES,
    MODE_NAMES,
    NO_ATHLETE,
    QUALITY_NAMES,
    STATUS_NAMES,
    QualityLevel,
    contact_time_help,
)
from sprintsplit.core.language import tr
from sprintsplit.pipeline.tables import GERMAN, INTERNATIONAL
from sprintsplit.storage.library import AnalysisMode, AnalysisRecord, AnalysisStatus, Athlete
from sprintsplit.video.errors import VideoError

_STATUS_COLORS = {
    AnalysisStatus.PENDING: style.TEXT_SUBTLE,
    AnalysisStatus.PROCESSING: style.ACCENT,
    AnalysisStatus.READY: style.GREEN,
    AnalysisStatus.FAILED: style.RED,
}
_QUALITY_COLORS = {
    QualityLevel.GOOD: style.GREEN,
    QualityLevel.MEDIUM: style.AMBER,
    QualityLevel.WEAK: style.RED,
}
_WIDE, _ROOMY, _TIGHT = 1130, 950, 790
"""Pixels: below the first the columns move together, below the second a row has no button of its own, below
the third no quality and accuracy either."""


class ExportKind(StrEnum):
    """What needs an analysis opened; the tables are written from its files (`LibraryModel.export`)."""

    REPORT = "report"
    PRINT = "print"
    VIDEO = "video"


class LibraryView(QWidget):
    open_requested = Signal(str)
    compare_requested = Signal(str, str)
    export_requested = Signal(str, list)
    """An `ExportKind` value and the ids of the analyses."""

    def __init__(
        self,
        model: LibraryModel,
        filters: bool = False,
        everything: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        """`filters`: by type, status and quality. `everything`: all analyses, with a filter by athlete too,
        instead of a scope set from outside."""
        super().__init__(parent)
        self.model = model
        self._scope = Filter()
        self.count = QLabel()
        self.count.setObjectName("count")
        self.list_card = Card(tr("Analysen", "Analyses"), 0)
        self.list_card.head.insertWidget(1, self.count)
        self.mode_filter = SegmentedControl(
            ((tr("Alle", "All"), None), *((str(MODE_NAMES[m]), m.value) for m in CHOOSABLE_MODES))
        )
        self.athlete_filter: QComboBox | None = None
        self.status_filter, self.quality_filter = QComboBox(), QComboBox()
        if filters or everything:
            self._add_filters(everything)

        self.table = QTableWidget(0, len(Column))
        self.table.setObjectName("rows")
        self.table.setHorizontalHeaderLabels([str(COLUMN_NAMES[c]) for c in Column])
        self.table.setItemDelegate(RowDelegate(self.table, self._quality_help))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setCursor(Qt.CursorShape.PointingHandCursor)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(ROW_HEIGHT)
        header = self.table.horizontalHeader()
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        header.setHighlightSections(False)
        header.setSectionsClickable(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(Column.VIDEO, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._show_actions)
        self.table.itemDoubleClicked.connect(self._double_clicked)
        self.table.cellClicked.connect(self._clicked)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._context_menu)

        self.empty = QLabel()
        self.empty.setObjectName("emptyLibraryLabel")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.table)
        self.stack.addWidget(self.empty)

        self.hint = QLabel(tr("Doppelklick öffnet eine Analyse.", "Double-click to open an analysis."))
        self.hint.setObjectName("muted")
        self.open_button = self._button(tr("Öffnen", "Open"), self._open)
        self.open_button.setObjectName("accent")
        self.start_button = self._button(tr("Analyse starten", "Start analysis"), self._start)
        self.trim_button = self._button(tr("Zuschneiden …", "Trim…"), self._trim)
        self.trim_button.setToolTip(
            tr(
                "Nur einen Teil des Videos behalten; das Original bleibt unverändert",
                "Keep only a part of the video; the original stays unchanged",
            )
        )
        self.cancel_button = self._button(tr("Abbrechen", "Cancel"), self._cancel)
        self.cancel_button.setToolTip(tr("Laufende Berechnung abbrechen", "Cancel the running calculation"))
        self.compare_button = self._button(tr("Vergleichen", "Compare"), self._compare)
        self.compare_button.setToolTip(
            tr("Die zwei ausgewählten Analysen nebeneinander", "The two selected analyses side by side")
        )
        self.assign_menu = QMenu(self)
        self.assign_menu.aboutToShow.connect(lambda: self._fill_athletes(self.assign_menu))
        self.assign_button = QPushButton(tr("Athlet zuordnen", "Assign athlete"))
        self.assign_button.setMenu(self.assign_menu)
        self.export_menu = QMenu(self)
        for text, kind in (
            (tr("PDF-Bericht …", "PDF report…"), ExportKind.REPORT),
            (tr("Drucken …", "Print…"), ExportKind.PRINT),
            (tr("Video …", "Video…"), ExportKind.VIDEO),
        ):
            action = self.export_menu.addAction(text)
            action.triggered.connect(
                lambda _=False, k=kind: self.export_requested.emit(k.value, self.selected_ids())
            )
            if kind is ExportKind.PRINT:
                self.print_action = action
        self.export_menu.addAction(tr("Tabellen (CSV, JSON) …", "Tables (CSV, JSON)…"), self._export_tables)
        self.export_button = QPushButton(tr("Exportieren", "Export"))
        self.export_button.setMenu(self.export_menu)
        self.more_menu = QMenu(self)
        self.more_menu.aboutToShow.connect(self._fill_menu)
        self.more_button = QPushButton(tr("Mehr", "More"))
        self.more_button.setMenu(self.more_menu)
        self.start_all_button = self._button(tr("Alle neuen starten", "Start all new"), self._start_all)
        self.start_all_button.setObjectName("accent")
        self.start_all_button.setToolTip(
            tr(
                "Alle noch nicht gestarteten Analysen berechnen",
                "Calculate all analyses not started yet",
            )
        )
        toolbar = self.list_card.head
        if filters or everything:  # they fill the head: the buttons get a row of their own
            toolbar = QHBoxLayout()
            toolbar.setContentsMargins(18, 4, 12, 8)
            toolbar.setSpacing(8)
            self.list_card.body.addLayout(toolbar)
        toolbar.addWidget(self.hint)
        for button in (
            self.open_button,
            self.start_button,
            self.trim_button,
            self.cancel_button,
            self.compare_button,
            self.assign_button,
            self.export_button,
            self.more_button,
        ):
            toolbar.addWidget(button)
        if filters or everything:
            toolbar.addStretch()
        toolbar.addWidget(self.start_all_button)
        self.list_card.body.setContentsMargins(0, 0, 0, 14)  # above the round corners
        self.list_card.body.addWidget(self.stack, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.list_card)

        model.changed.connect(self.refresh)
        model.exported.connect(self._show_actions)
        model.queue.progressed.connect(self._update_status)
        self.refresh()

    def _button(self, text: str, action: Callable[[], object]) -> QPushButton:
        button = QPushButton(text)
        button.clicked.connect(lambda: action())
        return button

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit_columns()

    def _fit_columns(self) -> None:
        """What a small window has no room for goes; the action is among the buttons above the table too."""
        width = self.width()
        roomy = width >= _ROOMY
        status, quality, accuracy, figure, action = (
            (200, 124, 118, 118, 140)
            if width >= _WIDE
            else (178, 104, 100, 92, 132)
            if roomy
            else (158, 104, 100, 84, 0)
        )
        self.table.setColumnWidth(Column.STATUS, status)
        self.table.setColumnWidth(Column.QUALITY, quality)
        self.table.setColumnWidth(Column.ACCURACY, accuracy)
        for column in (Column.CONTACT_TIME, Column.TOP_SPEED):
            self.table.setColumnWidth(column, figure)
        self.table.setColumnWidth(Column.ACTION, action)
        self.table.setColumnHidden(Column.ACTION, not roomy)
        for column in (Column.QUALITY, Column.ACCURACY):
            self.table.setColumnHidden(column, width < _TIGHT)

    def _add_filters(self, by_athlete: bool) -> None:
        head = self.list_card.head
        self.mode_filter.changed.connect(self.refresh)
        head.addWidget(self.mode_filter)
        head.addSpacing(4)
        if by_athlete:
            self.athlete_filter = QComboBox()
            self.athlete_filter.setAccessibleName(tr("Nach Athlet filtern", "Filter by athlete"))
            self.athlete_filter.setMinimumWidth(150)
            self.athlete_filter.currentIndexChanged.connect(lambda _: self.refresh())
            head.addWidget(self.athlete_filter)
        self.status_filter.addItem(tr("Jeder Status", "Any status"), None)
        for status, name in STATUS_NAMES.items():
            self.status_filter.addItem(str(name), status.value)
        self.quality_filter.addItem(tr("Jede Qualität", "Any quality"), None)
        for level in QualityLevel:
            self.quality_filter.addItem(
                tr(f"Qualität {QUALITY_NAMES[level]}", f"Quality {QUALITY_NAMES[level]}"), level.value
            )
        for combo in (self.status_filter, self.quality_filter):
            combo.setMinimumWidth(134)
            combo.currentIndexChanged.connect(lambda _: self.refresh())
            head.addWidget(combo)

    # --- Content ----------------------------------------------------------------------------------------

    def selected_ids(self) -> list[str]:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self._id_of(row) for row in rows]

    def _id_of(self, row: int) -> str:
        item = self.table.item(row, Column.VIDEO)
        assert item is not None  # every row is filled
        return str(item.data(Role.ID))

    def set_scope(self, scope: Filter) -> None:
        """Which analyses belong here: those of a session, of one athlete, or those without session."""
        if scope == self._scope:
            return  # the model signal refreshes the data
        self._scope = scope
        self.table.clearSelection()
        self.refresh()

    def refresh(self) -> None:
        selected = set(self.selected_ids())
        athletes = self.model.athletes()
        known = {a.id: a for a in athletes}
        athlete = self._fill_athlete_filter(athletes)
        status, quality = self.status_filter.currentData(), self.quality_filter.currentData()
        mode = self.mode_filter.value()
        records = self.model.analyses(
            replace(
                self._scope,
                mode=AnalysisMode(mode) if mode else None,
                status=AnalysisStatus(status) if status else None,
                quality=QualityLevel(quality) if quality else None,
                athlete_id=athlete or self._scope.athlete_id,
            )
        )
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.setRowCount(len(records))
        for row, record in enumerate(records):
            self._fill_row(row, record, known.get(record.athlete_id or ""))
            if record.id in selected:
                for column in Column:
                    if (item := self.table.item(row, column)) is not None:
                        item.setSelected(True)
        self.table.blockSignals(False)
        self.stack.setCurrentWidget(self.empty if not records else self.table)
        self.count.setText(str(len(records)) if records else "")
        filtered = any((mode, status, quality, athlete))
        self.empty.setText(
            tr("Keine Analysen mit diesem Filter.", "No analyses match this filter.")
            if filtered
            else tr("Keine früheren Analysen.", "No earlier analyses.")
            if self._scope.without_session
            else tr(
                "Noch keine Analysen.\nUnter „Sessions“ Aufnahmen hinzufügen.",
                "No analyses yet.\nAdd recordings under “Sessions”.",
            )
            if self._scope.session_id is None
            else tr(
                "Noch keine Analysen.\nOben „Aufnahme hinzufügen“ wählen.",
                "No analyses yet.\nChoose “Add recording” above.",
            )
        )
        self._show_actions()

    def _fill_row(self, row: int, record: AnalysisRecord, athlete: Athlete | None) -> None:
        found = record.video_path.is_file()
        problem = in_current_language(record.error_message or "") or (
            "" if found else tr("Die Videodatei wurde nicht gefunden.", "The video file was not found.")
        )
        about = [] if self._scope.athlete_id is not None else [athlete.name if athlete else str(NO_ATHLETE)]
        about += [self.model.mode_text(record), self._date_text(record)]
        if record.slow_motion_factor != 1:
            about.append(
                tr(
                    f"Zeitlupe {MeasurementFormatting.compact(record.slow_motion_factor, 2)}×",
                    f"Slow motion {MeasurementFormatting.compact(record.slow_motion_factor, 2)}×",
                )
            )
        level = None if record.quality_score is None else QualityLevel.of(record.quality_score)
        height = athlete.height_meters if athlete else None
        accuracy = self.model.accuracy(record, height)
        texts = {
            Column.VIDEO: f"{record.video_path.name}\n{problem or ' · '.join(about)}",
            Column.STATUS: self.model.status_text(record),
            Column.QUALITY: "" if level is None else str(QUALITY_NAMES[level]).capitalize(),
            Column.ACCURACY: MeasurementFormatting.number(accuracy, 0, "%"),
            Column.CONTACT_TIME: MeasurementFormatting.time(record.summary.contact_time),
            Column.TOP_SPEED: MeasurementFormatting.speed(record.summary.top_speed),
            Column.ACTION: self._action_text(record, found),
        }
        for column, text in texts.items():
            item = QTableWidgetItem(text)
            item.setData(Role.ID, record.id)
            self.table.setItem(row, column, item)
            if column is Column.VIDEO:
                item.setData(Role.MODE, record.mode.value)
                item.setData(Role.COLOR, style.RED if problem else style.TEXT_MUTED)
                item.setToolTip("\n".join([str(record.video_path), " · ".join(about), problem]).strip())
            elif column is Column.STATUS:
                item.setData(Role.COLOR, self._status_color(record))
                item.setData(Role.PROGRESS, self.model.queue.progress.get(record.id))
            elif column is Column.QUALITY and level is not None:
                item.setData(Role.COLOR, _QUALITY_COLORS[level])
            elif column is Column.ACCURACY and record.status is AnalysisStatus.READY:
                item.setToolTip(self._accuracy_help(record, height))
            elif column is Column.TOP_SPEED and record.mode is AnalysisMode.TOP_SPEED:
                item.setToolTip(
                    tr(
                        "Höchstes Tempo über zwei Schritte",
                        "Highest speed over two steps",
                    )
                )

    @staticmethod
    def _accuracy_help(record: AnalysisRecord, height: float | None) -> str:
        measured = record.summary.measured_height
        if measured is None:
            return tr(
                "Ohne Hütchen oder Bahnlinien nicht prüfbar",
                "Cannot be checked without cones or lane lines",
            )
        if not height:
            return tr(
                "Athlet zuordnen und Körpergröße im Profil eintragen",
                "Assign the athlete and enter the body height in the profile",
            )
        rate = MeasurementFormatting.frame_rate(record.summary.frame_rate)
        found, true = (MeasurementFormatting.distance(h) for h in (measured, height))
        contact = contact_time_help(record.summary.frame_rate) if record.summary.frame_rate else ""
        return tr(
            f"{rate} · Athlet gemessen {found}, Profil {true}\n{contact}",
            f"{rate} · Athlete measured {found}, profile {true}\n{contact}",
        )

    def _action_text(self, record: AnalysisRecord, found: bool) -> str:
        if self.model.queue.is_active(record.id):
            return tr("Abbrechen", "Cancel")
        if record.status is AnalysisStatus.READY:
            return tr("Öffnen", "Open")
        if not found:
            return tr("Video suchen", "Find video")
        return (
            tr("Starten", "Start")
            if record.status is AnalysisStatus.PENDING
            else tr("Neu starten", "Start again")
        )

    @staticmethod
    def _date_text(record: AnalysisRecord) -> str:
        created = record.created_at.astimezone()
        this_year = created.year == datetime.now().astimezone().year
        return f"{day_text(created, year=not this_year)} {created:%H:%M}"

    def _status_color(self, record: AnalysisRecord) -> str:
        if self.model.queue.is_active(record.id):
            return style.ACCENT
        if record.status is AnalysisStatus.READY and (record.error_message or self.model.is_outdated(record)):
            return style.AMBER
        return _STATUS_COLORS[record.status]

    def _quality_help(self, analysis_id: str) -> str:
        return explain(self.model.quality_notes(analysis_id))

    def _fill_athlete_filter(self, athletes: list[Athlete]) -> str | None:
        """Refills the athlete filter, keeping the choice while the athlete exists; returns it."""
        combo = self.athlete_filter
        if combo is None:
            return None
        chosen = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        combo.addItem(tr("Alle Athleten", "All athletes"), None)
        for athlete in athletes:
            combo.addItem(athlete.name, athlete.id)
        combo.setCurrentIndex(max(combo.findData(chosen), 0))
        combo.blockSignals(False)
        data = combo.currentData()
        return None if data is None else str(data)

    def _update_status(self, *_: object) -> None:
        for row in range(self.table.rowCount()):
            analysis_id, status = self._id_of(row), self.table.item(row, Column.STATUS)
            if analysis_id in self.model.queue.progress and status is not None:
                status.setText(self.model.status_text(self.model.library.analysis(analysis_id)))
                status.setData(Role.PROGRESS, self.model.queue.progress[analysis_id])

    def _record(self) -> AnalysisRecord | None:
        ids = self.selected_ids()
        return self.model.library.analysis(ids[0]) if len(ids) == 1 else None

    def _show_actions(self) -> None:
        """Only what can be done with the chosen rows."""
        ids, record = self.selected_ids(), self._record()
        active = record is not None and self.model.queue.is_active(record.id)
        ready = record is not None and record.status is AnalysisStatus.READY
        startable, pending = self._startable(ids), self._pending()
        self.hint.setVisible(not ids and self.table.rowCount() > 0)
        self.open_button.setEnabled(ready and not active)
        self.open_button.setVisible(self.open_button.isEnabled())
        self.start_button.setVisible(bool(startable))
        self.start_button.setText(
            tr(f"{len(startable)} Analysen starten", f"Start {len(startable)} analyses")
            if len(startable) > 1
            else tr("Neu berechnen", "Recalculate")
            if ready
            else tr("Analyse starten", "Start analysis")
        )
        self.trim_button.setVisible(record is not None and self.model.can_trim(record))
        self.cancel_button.setVisible(active)
        self.compare_button.setEnabled(len(ids) == 2 and all(map(self._comparable, ids)))
        self.compare_button.setVisible(self.compare_button.isEnabled())
        self.assign_button.setVisible(
            any(self.model.library.analysis(i).athlete_id is None for i in ids)
            and bool(self.model.athletes())
        )
        self.print_action.setVisible(len(ids) == 1)
        self.export_button.setEnabled(not self.model.exporting)
        self.export_button.setVisible(
            any(self.model.library.analysis(i).status is AnalysisStatus.READY for i in ids)
        )
        self.more_button.setVisible(bool(ids))
        self.start_all_button.setVisible(bool(pending) and (not ids or self.width() >= _TIGHT))
        self.start_all_button.setText(
            tr(f"Alle neuen starten ({len(pending)})", f"Start all new ({len(pending)})")
        )

    # --- Menu -------------------------------------------------------------------------------------------

    def _context_menu(self, position: QPoint) -> None:
        if self.table.itemAt(position) is not None:  # the click has chosen the row
            self.more_menu.exec(self.table.viewport().mapToGlobal(position))

    def _fill_menu(self) -> None:
        """What is needed rarely: type, athlete, slow motion, a moved video, deleting."""
        menu = self.more_menu
        menu.clear()
        record, ids = self._record(), self.selected_ids()
        if record is not None:
            for mode in CHOOSABLE_MODES:
                entry = menu.addAction(
                    tr(f"Als {MODE_NAMES[mode]} auswerten", f"Evaluate as {MODE_NAMES[mode]}")
                )
                entry.setCheckable(True)
                entry.setChecked(record.mode is mode)
                entry.setEnabled(not self.model.queue.is_active(record.id))
                entry.triggered.connect(lambda _=False, i=record.id, m=mode: self._set_mode(i, m))
            slowed = menu.addMenu(tr("Zeitlupe", "Slow motion"))
            slowed.setEnabled(not self.model.queue.is_active(record.id) and record.video_path.is_file())
            given = record.given_factor
            for factor in (None, *sorted({1.0, 2.0, 4.0, 8.0, given or 1.0})):
                name = (
                    tr("Automatisch erkennen", "Detect automatically")
                    if factor is None
                    else tr("Keine (Echtzeit)", "None (real time)")
                    if factor == 1
                    else tr(
                        f"{MeasurementFormatting.compact(factor, 2)} × langsamer",
                        f"{MeasurementFormatting.compact(factor, 2)} × slower",
                    )
                )
                entry = slowed.addAction(name)
                entry.setCheckable(True)
                entry.setChecked(factor == given)
                entry.triggered.connect(lambda _=False, i=record.id, f=factor: self._set_slow_motion(i, f))
            if self.model.can_trim(record):
                menu.addAction(tr("Zuschneiden …", "Trim…")).triggered.connect(lambda: self._trim())
            if not record.video_path.is_file():
                menu.addAction(tr("Video suchen …", "Find video…")).triggered.connect(lambda: self._locate())
        self._fill_athletes(menu.addMenu(tr("Athlet zuordnen", "Assign athlete")))
        menu.addSeparator()
        delete = menu.addAction(
            tr("Löschen …", "Delete…")
            if len(ids) < 2
            else tr(f"{len(ids)} Analysen löschen …", f"Delete {len(ids)} analyses…")
        )
        delete.triggered.connect(lambda: self._delete())

    def _fill_athletes(self, menu: QMenu) -> None:
        """Whom the chosen analyses can belong to: those of their sessions first, then the others."""
        menu.clear()
        records = [self.model.library.analysis(i) for i in self.selected_ids()]
        members = {
            a.id
            for s in {r.session_id for r in records if r.session_id}
            for a in self.model.session_athletes(s)
        }
        athletes = self.model.athletes()
        for group in ([a for a in athletes if a.id in members], [a for a in athletes if a.id not in members]):
            for athlete in group:
                self._add_choice(menu, athlete.name, athlete.id, records)
            menu.addSeparator()
        self._add_choice(menu, str(NO_ATHLETE), None, records)

    def _add_choice(
        self, menu: QMenu, name: str, athlete_id: str | None, records: list[AnalysisRecord]
    ) -> None:
        entry = menu.addAction(name)
        entry.setCheckable(True)
        entry.setChecked(all(r.athlete_id == athlete_id for r in records))
        ids = [r.id for r in records]
        entry.triggered.connect(lambda: self._run(lambda: self.model.set_athlete(ids, athlete_id)))

    # --- Actions ----------------------------------------------------------------------------------------

    def _run(self, action: Callable[[], object]) -> None:
        try:
            action()
        except UserFacingError as e:
            QMessageBox.warning(self, "SprintSplit", e.message)
            self.refresh()  # e.g. a selector still shows the choice that was not saved

    def _clicked(self, row: int, column: int) -> None:
        """The button at the end of a row does what its row needs next."""
        if column != Column.ACTION:
            return
        self.table.selectRow(row)
        record = self._record()
        if record is None:
            return
        if self.model.queue.is_active(record.id):
            self._cancel()
        elif record.status is AnalysisStatus.READY:
            self._open()
        elif not record.video_path.is_file():
            self._locate()
        else:
            self._start()

    def _double_clicked(self, item: QTableWidgetItem) -> None:
        if item.column() != Column.ACTION:  # there the first click has acted
            self._open()

    def _set_mode(self, analysis_id: str, mode: AnalysisMode) -> None:
        self._run(lambda: self.model.set_mode(analysis_id, mode))

    def _set_slow_motion(self, analysis_id: str, factor: float | None) -> None:
        self._run(lambda: self.model.set_slow_motion(analysis_id, factor))

    def _open(self) -> None:
        record = self._record()
        if record and self.open_button.isEnabled():
            self.open_requested.emit(record.id)

    def _comparable(self, analysis_id: str) -> bool:
        record = self.model.library.analysis(analysis_id)
        return (
            record.status is AnalysisStatus.READY
            and not self.model.queue.is_active(analysis_id)
            and not self.model.is_outdated(record)  # its figures would differ by the algorithm too
        )

    def _compare(self) -> None:
        ids = self.selected_ids()
        if len(ids) == 2:  # the older one is A: the change reads from then to now
            older, newer = sorted(ids, key=lambda i: self.model.library.analysis(i).created_at)
            self.compare_requested.emit(older, newer)

    def _startable(self, ids: list[str]) -> list[str]:
        """Those not queued or running whose video is there."""
        return [
            i
            for i in ids
            if not self.model.queue.is_active(i) and self.model.library.analysis(i).video_path.is_file()
        ]

    def _pending(self) -> list[str]:
        """The analyses shown that were never started."""
        return [
            self._id_of(row)
            for row in range(self.table.rowCount())
            if self.model.library.analysis(self._id_of(row)).status is AnalysisStatus.PENDING
            and not self.model.queue.is_active(self._id_of(row))
        ]

    def _start(self) -> None:
        for analysis_id in self._startable(self.selected_ids()):
            self.model.queue.enqueue(analysis_id)

    def _start_all(self) -> None:
        for analysis_id in self._startable(self._pending()):
            self.model.queue.enqueue(analysis_id)

    def _cancel(self) -> None:
        if record := self._record():
            self.model.queue.cancel(record.id)

    def _trim(self) -> None:
        record = self._record()
        if record is None or not self.model.can_trim(record):
            return
        try:
            dialog = TrimDialog(record.video_path, record.frame_range, record.given_factor or 1, self)
        except VideoError as e:
            message = report(e, f"Trimming {record.video_path}").message
            QMessageBox.warning(self, tr("Zuschneiden", "Trim"), message)
            return
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._run(lambda: self.model.trim(record.id, dialog.frame_range()))
        dialog.deleteLater()

    def _locate(self) -> None:
        record = self._record()
        if record is None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, tr(f"„{record.video_path.name}“ suchen", f"Find “{record.video_path.name}”")
        )
        if path:
            self._run(lambda: self.model.relocate(record.id, Path(path)))

    def _export_tables(self) -> None:
        ids = self.selected_ids()
        formats = {
            tr("Deutsches Excel (Semikolon, Komma)", "German Excel (semicolon, comma)"): GERMAN,
            tr("International (Komma, Punkt)", "International (comma, point)"): INTERNATIONAL,
        }
        name, chosen = QInputDialog.getItem(
            self,
            tr("Exportieren", "Export"),
            tr("CSV-Format (JSON wird immer mitgeschrieben):", "CSV format (JSON is always written too):"),
            list(formats),
            0,
            False,
        )
        if not chosen:
            return
        folder = QFileDialog.getExistingDirectory(
            self, tr("Zielordner für den Export", "Target folder for the export")
        )
        if not folder:
            return

        self.model.export(ids, Path(folder), formats[name])

    def _delete(self) -> None:
        ids = self.selected_ids()
        answer = QMessageBox.question(
            self,
            tr("Analysen löschen", "Delete analyses"),
            tr(
                f"{'Eine Analyse' if len(ids) == 1 else f'{len(ids)} Analysen'} mit allen Ergebnissen "
                "löschen? Die Videodateien bleiben erhalten.",
                f"Delete {'one analysis' if len(ids) == 1 else f'{len(ids)} analyses'} with all results? "
                "The video files are kept.",
            ),
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._run(lambda: self.model.delete(ids))
