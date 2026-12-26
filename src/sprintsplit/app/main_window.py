"""Main window: switches between the library and the review of one analysis."""

import functools
import sys
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QLocale, QSettings, QSize, Qt
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from sprintsplit import __version__
from sprintsplit.app.help.dialog import PAGES, HelpDialog
from sprintsplit.app.history.compare import CompareWindow
from sprintsplit.app.library.airdrop import AirDropInbox
from sprintsplit.app.library.athletes import AthletesView
from sprintsplit.app.library.dialogs import ImportDialog, SettingsDialog
from sprintsplit.app.library.model import VIDEO_SUFFIXES, LibraryModel
from sprintsplit.app.library.sessions import SessionsView
from sprintsplit.app.library.view import ExportKind, LibraryView
from sprintsplit.app.processing.activity import ActivityCapsule
from sprintsplit.app.results.report import print_report_with_dialog, save_report_with_dialog
from sprintsplit.app.review.batch import export_videos, save_reports
from sprintsplit.app.review.frames import FrameLoader
from sprintsplit.app.review.model import OverlayOptions, ReviewModel
from sprintsplit.app.review.page import ReviewPage
from sprintsplit.app.review.video_dialog import export_video_with_dialogs
from sprintsplit.app.review.video_export import VideoExport
from sprintsplit.app.support import style
from sprintsplit.app.support.controls import SegmentedControl
from sprintsplit.app.support.dialogs import tell_exported
from sprintsplit.app.support.errors import UserFacingError, report
from sprintsplit.app.support.formatting import day_text
from sprintsplit.app.support.icons import set_icon
from sprintsplit.app.support.language import use_language
from sprintsplit.app.support.logs import export_diagnostics, log_dir
from sprintsplit.app.support.navigation import AnimatedStack, DrillPage
from sprintsplit.app.support.settings import AppSettings
from sprintsplit.app.support.style import page_title
from sprintsplit.app.support.texts import MODE_NAMES
from sprintsplit.core.language import language, tr
from sprintsplit.pipeline.backend import person_poses
from sprintsplit.storage.errors import StorageError
from sprintsplit.storage.library import AnalysisMode, AnalysisRecord, AnalysisStatus
from sprintsplit.video.errors import VideoError
from sprintsplit.video.metadata import VideoMetadata


def _control() -> str:
    """How the key that Qt calls Ctrl reads on the keyboard."""
    return "⌘" if sys.platform == "darwin" else tr("Strg+", "Ctrl+")


class MainWindow(QMainWindow):
    def __init__(
        self, model: LibraryModel, settings: AppSettings | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("SprintSplit")
        self.resize(1440, 900)
        self.setMinimumSize(1140, 700)
        self.model = model
        self.settings = settings or AppSettings(QSettings())
        self.review: ReviewPage | None = None
        self.help: HelpDialog | None = None
        self._build()
        model.exported.connect(self._exported)

    def _build(self, airdrop: AirDropInbox | None = None) -> None:
        """Everything in the window, in the current language. All of it belongs to the central widget, so that
        `_rebuild` replaces it as a whole."""
        model, central = self.model, QWidget()
        self.sessions_view = SessionsView(model, airdrop)
        self.sessions_view.import_requested.connect(self.import_videos)
        self.sessions_view.open_requested.connect(self.open_review)
        self.sessions_view.compare_requested.connect(self.open_comparison)
        self.sessions_view.export_requested.connect(self.export_runs)
        self._origin: QWidget = self.sessions_view
        """The page an open analysis returns to."""
        self.athletes_view = AthletesView(model)
        self.athletes_view.open_requested.connect(self.open_review)
        self.athletes_view.compare_requested.connect(self.open_comparison)
        self.athletes_view.export_requested.connect(self.export_runs)
        self.analyses_view = LibraryView(model, everything=True)
        self.analyses_view.open_requested.connect(self.open_review)
        self.analyses_view.compare_requested.connect(self.open_comparison)
        self.analyses_view.export_requested.connect(self.export_runs)
        analyses_page = QWidget()
        analyses_layout = QVBoxLayout(analyses_page)
        analyses_layout.setContentsMargins(24, 8, 24, 20)
        analyses_layout.setSpacing(12)
        analyses_layout.addWidget(page_title(tr("Alle Analysen", "All analyses")))
        analyses_layout.addWidget(self.analyses_view, 1)
        analyses_page.setFocusProxy(self.analyses_view.table)
        self.pages = AnimatedStack()
        self._tabs: tuple[QWidget, ...] = (self.sessions_view, self.athletes_view, analyses_page)
        names = ("Sessions", tr("Athleten", "Athletes"), tr("Analysen", "Analyses"))
        self.nav = SegmentedControl(
            tuple((name, None) for name in names), icons=("sessions", "athletes", "analyses")
        )
        self.nav.changed.connect(lambda: self.show_page(self._tabs[self.nav.number()]))
        for number, (name, page) in enumerate(zip(names, self._tabs, strict=True), start=1):
            page.setObjectName("page")
            self.pages.addWidget(page)
            self.nav.buttons()[number - 1].setToolTip(f"{name} ({_control()}{number})")
            shortcut = QShortcut(QKeySequence(f"Ctrl+{number}"), central)
            shortcut.activated.connect(lambda p=page: self.show_page(p))

        self.header = QWidget()
        """The only menu; hidden while an analysis is open."""
        self.header.setObjectName("header")
        self.logo = QWidget()
        picture = QLabel()
        picture.setPixmap(QApplication.windowIcon().pixmap(QSize(34, 34), self.devicePixelRatioF()))
        wordmark = QLabel(f"Sprint<span style='color:{style.ACCENT}'>Split</span>")
        wordmark.setObjectName("wordmark")
        mark = QHBoxLayout(self.logo)
        mark.setContentsMargins(0, 0, 0, 0)
        mark.setSpacing(10)
        mark.addWidget(picture)
        mark.addWidget(wordmark)
        self.back_button = QPushButton()
        self.back_button.setObjectName("back")
        self.back_button.setToolTip(tr("Zurück zur Übersicht (Esc)", "Back to the overview (Esc)"))
        set_icon(self.back_button, "back", style.ACCENT_TEXT, 22)
        self.back_button.clicked.connect(self._go_back)
        for drill in (self.sessions_view, self.athletes_view):
            drill.moved.connect(self._show_way_back)
        self.activity = ActivityCapsule(model, self.header)  # visible at once if an analysis is resumed
        self.activity.clicked.connect(lambda: self.show_page(analyses_page))
        help_button = self._round_button("help", tr("Hilfe", "Help"))
        settings_button = self._round_button(
            "settings", tr(f"Einstellungen ({_control()},)", f"Settings ({_control()},)")
        )
        settings_button.clicked.connect(self._settings)

        bar = QGridLayout(self.header)
        bar.setContentsMargins(24, 12, 24, 8)
        bar.setColumnStretch(0, 1)  # both sides alike: the tabs stay in the middle
        bar.setColumnStretch(2, 1)
        left, right = QHBoxLayout(), QHBoxLayout()
        left.addWidget(self.logo)
        left.addWidget(self.back_button)
        left.addStretch()
        right.setSpacing(10)
        right.addStretch()
        for button in (self.activity, help_button, settings_button):
            right.addWidget(button)
        bar.addLayout(left, 0, 0)
        bar.addWidget(self.nav, 0, 1)
        bar.addLayout(right, 0, 2)

        self.help_menu = QMenu(tr("Hilfe", "Help"), central)
        for page_number, (title, _) in enumerate(PAGES):
            entry = QAction(tr(f"{title} …", f"{title}…"), central)
            if page_number == 0:
                entry.setShortcut(QKeySequence.StandardKey.HelpContents)
                central.addAction(entry)  # the menu is not in the window: its shortcut would not work
            entry.triggered.connect(lambda _=False, p=page_number: self._help(p))
            self.help_menu.addAction(entry)
        self.help_menu.addSeparator()
        for text, command in (
            (tr("Diagnose exportieren …", "Export diagnostics…"), self._diagnostics),
            (tr("Über SprintSplit", "About SprintSplit"), self._about),
        ):
            entry = QAction(text, central)
            entry.triggered.connect(command)
            self.help_menu.addAction(entry)
        help_button.clicked.connect(
            lambda: self.help_menu.exec(help_button.mapToGlobal(help_button.rect().bottomLeft()))
        )
        keys: tuple[tuple[QKeySequence.StandardKey, Callable[[], object]], ...] = (
            (QKeySequence.StandardKey.Preferences, self._settings),
            (QKeySequence.StandardKey.Quit, self.close),
        )
        for key, action in keys:
            entry = QAction(central)
            entry.setShortcut(key)
            entry.triggered.connect(action)
            central.addAction(entry)

        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.header)
        layout.addWidget(self.pages, 1)
        self.setCentralWidget(central)
        self.show_page(self.sessions_view)

    def _rebuild(self) -> None:
        """Shows the window in the current language, at the same place as before."""
        tab = self._tabs.index(self.pages.currentWidget() or self.sessions_view)
        session = self.sessions_view.opened()
        athlete = self.athletes_view.opened()
        for comparison in self.findChildren(CompareWindow):
            comparison.close()
        if self.help is not None:
            self.help.close()
            self.help.deleteLater()
            self.help = None
        self._build(self.sessions_view.airdrop)
        self.show_page(self._tabs[tab])  # first: shown again, a page would go back to its overview
        if session is not None:
            self.sessions_view.open_session(session)
        if athlete is not None:
            self.athletes_view.open_athlete(athlete)

    def _use_language(self) -> None:
        """The one of the settings, unless it is in use. An open analysis keeps its unsaved changes and a
        running export its language: the change follows when it is closed or done."""
        chosen, application = self.settings.language, QApplication.instance()
        if chosen is None or chosen is language() or application is None:
            return
        if self.review is not None or self.model.exporting:
            return
        use_language(application, chosen)
        self.setLocale(QLocale())  # number fields inherit it from the window
        self._rebuild()

    def _round_button(self, icon: str, purpose: str) -> QPushButton:
        button = QPushButton()
        button.setObjectName("round")
        button.setToolTip(purpose)
        button.setAccessibleName(purpose)
        button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        set_icon(button, icon, style.ACCENT_TEXT, 20)
        return button

    def show_page(self, page: QWidget) -> None:
        """One of the tabs; the shown one again leads to its overview. Not while an analysis is open."""
        if self.review is not None:
            return
        if self.pages.currentWidget() is page and isinstance(page, DrillPage):
            page.home()
        self.pages.show_page(page, self.pages.indexOf(page) > self.pages.currentIndex())
        self.nav.choose(self._tabs.index(page))
        self._show_way_back()
        if isinstance(page, DrillPage):
            page.take_focus()
        else:
            page.setFocus()

    def _go_back(self) -> None:
        page = self.pages.currentWidget()
        if isinstance(page, DrillPage):
            page.home()

    def _show_way_back(self) -> None:
        """Takes the place of the logo while a session or an athlete is open."""
        page = self.pages.currentWidget()
        opened = isinstance(page, DrillPage) and page.is_open()
        self.back_button.setText(
            tr("Alle Athleten", "All athletes")
            if page is self.athletes_view
            else tr("Alle Sessions", "All sessions")
        )
        self.back_button.setVisible(opened)
        self.logo.setVisible(not opened)

    def import_videos(self, session_id: str, athlete_id: str, mode_value: str) -> None:
        """Asks for the videos of one athlete in one session, or with an empty `athlete_id` of nobody yet;
        `mode_value` is chosen by the button."""
        mode = AnalysisMode(mode_value)
        try:
            athlete = self.model.library.athlete(athlete_id) if athlete_id else None
        except StorageError as e:
            QMessageBox.warning(self, "Import", report(e, f"Reading athlete {athlete_id}").message)
            return
        patterns = " ".join(f"*{s} *{s.upper()}" for s in sorted(VIDEO_SUFFIXES))
        names, _ = QFileDialog.getOpenFileNames(
            self,
            tr(f"{MODE_NAMES[mode]}-Videos", f"{MODE_NAMES[mode]} videos")
            if athlete is None
            else tr(
                f"{MODE_NAMES[mode]}-Videos für {athlete.name}",
                f"{MODE_NAMES[mode]} videos for {athlete.name}",
            ),
            "",
            tr(f"Videos ({patterns});;Alle Dateien (*)", f"Videos ({patterns});;All files (*)"),
        )
        if not names:
            return
        dialog = ImportDialog([Path(n) for n in names], athlete, mode, self)
        if dialog.exec() != ImportDialog.DialogCode.Accepted:
            return
        try:
            self.model.import_videos(
                dialog.paths,
                athlete_id or None,
                mode,
                dialog.slow_motion_factor(),
                dialog.frame_ranges,
                session_id,
            )
        except UserFacingError as e:
            QMessageBox.warning(self, "Import", e.message)

    # --- Review -----------------------------------------------------------------------------------------

    def open_review(self, analysis_id: str) -> None:
        self.close_review()
        if (opened := self._open_analysis(analysis_id, self._overlay_options())) is None:
            return
        self.review = ReviewPage(*opened)
        self.review.closed.connect(self._leave_review)
        self.review.calibration_panel.lane_width_changed.connect(self._lane_width)
        self._origin = self.pages.currentWidget() or self.sessions_view
        self.pages.addWidget(self.review)
        self.pages.setCurrentWidget(self.review)
        self.header.hide()  # the video needs the room
        self.review.canvas.setFocus()

    def _overlay_options(self) -> OverlayOptions:
        """As they were last in the review."""
        return OverlayOptions(
            self.settings.flag("review/angles", True),
            self.settings.flag("review/centerOfMass", True),
            self.settings.flag("review/speed", True),
            self.settings.flag("review/speedKmh", False),
        )

    def _review_model(
        self, analysis_id: str, metadata: VideoMetadata, options: OverlayOptions
    ) -> ReviewModel:
        """Raises `UserFacingError`."""
        return ReviewModel(
            self.model.library,
            self.model.repository,
            analysis_id,
            metadata,
            self.model.queue.is_active,
            options,
            self.settings.lane_width,
            functools.partial(
                person_poses, provider=self.settings.provider, threads=self.settings.threads or None
            ),
        )

    def _open_analysis(
        self, analysis_id: str, options: OverlayOptions
    ) -> tuple[ReviewModel, FrameLoader] | None:
        """`None` after telling the user why it cannot be opened."""
        loader = None
        try:
            record = self.model.library.analysis(analysis_id)
            loader = FrameLoader(record.video_path)
            model = self._review_model(analysis_id, loader.metadata, options)
        except (UserFacingError, VideoError, StorageError) as e:
            if loader is not None:
                loader.close()
            QMessageBox.warning(
                self, tr("Analyse öffnen", "Open analysis"), report(e, f"Opening {analysis_id}").message
            )
            return None
        return model, loader

    def _open_to_export(self, record: AnalysisRecord) -> ReviewModel:
        """The analysis as the review would show it. Raises `UserFacingError`."""
        if record.status is not AnalysisStatus.READY or self.model.queue.is_active(record.id):
            raise UserFacingError(tr("Noch nicht fertig berechnet.", "Not calculated yet."))
        try:
            metadata = VideoMetadata.read(record.video_path)
        except VideoError as e:
            raise report(e, f"Reading the video of {record.id}") from e
        return self._review_model(record.id, metadata, self._overlay_options())

    def export_runs(self, kind: str, analysis_ids: list[str]) -> None:
        """What the review exports, from a list: one analysis with the same dialogs, several into a folder.
        `kind`: an `ExportKind`."""
        try:
            records = [self.model.library.analysis(i) for i in analysis_ids]
            if len(records) == 1:
                model = self._open_to_export(records[0])
        except (UserFacingError, StorageError) as e:
            QMessageBox.warning(self, "Export", report(e, "Opening an analysis to export").message)
            return
        if len(records) == 1:
            action = {
                ExportKind.REPORT: save_report_with_dialog,
                ExportKind.PRINT: print_report_with_dialog,
                ExportKind.VIDEO: export_video_with_dialogs,
            }[ExportKind(kind)]
            action(self, model)
            return
        runs = [(r.video_path.name, functools.partial(self._open_to_export, r)) for r in records]
        if kind == ExportKind.VIDEO:
            export_videos(self, runs)
        else:
            save_reports(self, runs)

    def open_comparison(self, first_id: str, second_id: str) -> CompareWindow | None:
        """In a window of its own, with the results as they are now."""
        opened: list[tuple[str, ReviewModel, FrameLoader]] = []
        for analysis_id in (first_id, second_id):
            if (found := self._open_analysis(analysis_id, OverlayOptions())) is None:
                for _, _, loader in opened:
                    loader.close()
                return None
            model, loader = found
            try:
                athlete, imported = model.subject()
            except UserFacingError:  # logged; the title does without
                athlete, imported = None, None
            date = (
                None
                if imported is None
                else tr(
                    f"importiert am {day_text(imported.astimezone())}",
                    f"imported on {day_text(imported.astimezone())}",
                )
            )
            title = " · ".join(t for t in (model.video_path.name, athlete, date) if t)
            opened.append((title, model, loader))
        window = CompareWindow(opened[0], opened[1], self)
        window.show()
        return window

    def close_review(self) -> None:
        if self.review is None:
            return
        options = self.review.model.options
        self.settings.set_flag("review/angles", options.angles)
        self.settings.set_flag("review/centerOfMass", options.center_of_mass)
        self.settings.set_flag("review/speed", options.speed)
        self.settings.set_flag("review/speedKmh", options.kilometers_per_hour)
        self.review.shut_down()
        self.pages.removeWidget(self.review)
        self.review.deleteLater()
        self.review = None
        self.header.show()
        self.pages.setCurrentWidget(self._origin)
        self.model.changed.emit()  # corrections go to the library directly: every page shows them now

    def _leave_review(self) -> None:
        self.close_review()
        self._use_language()  # chosen while the analysis was open

    # --- Menu -------------------------------------------------------------------------------------------

    def _help(self, page: int) -> None:
        self.help = self.help or HelpDialog(self)
        self.help.show_page(page)

    def _about(self) -> None:
        text = tr(
            f"SprintSplit {__version__}\nTrainingsanalyse für Blockstart und VMax.\n\n"
            "Entwickelt von Paul Erdle\nFreie Software unter der GPL, Version 3 oder neuer, ohne Gewähr",
            f"SprintSplit {__version__}\nTraining analysis for block starts and VMax.\n\n"
            "Developed by Paul Erdle\nFree software under the GPL, version 3 or later, without warranty",
        )
        QMessageBox.about(self, tr("Über SprintSplit", "About SprintSplit"), text)

    def _settings(self) -> None:
        before = self.settings.lane_width
        SettingsDialog(self.settings, self).exec()
        self._use_language()
        if self.settings.language not in (None, language()):
            reason = (
                tr(
                    "Die Sprache wechselt, sobald der laufende Export fertig ist.",
                    "The language changes as soon as the running export is done.",
                )
                if self.review is None
                else tr(
                    "Die Sprache wechselt, sobald diese Analyse geschlossen wird.",
                    "The language changes as soon as this analysis is closed.",
                )
            )
            QMessageBox.information(self, tr("Sprache", "Language"), reason)
        # The open analysis is calibrated with a new lane width too.
        if self.review is not None and self.settings.lane_width != before:
            self.review.calibration_panel.use_lane_width(self.settings.lane_width)

    def _exported(self, written: list[Path], failed: list[str]) -> None:
        """Answers here, not in the list that asked: a change of language replaces the lists."""
        tell_exported(self, written, failed)
        self._use_language()  # chosen while the export ran

    def _lane_width(self, width: float) -> None:
        self.settings.lane_width = width

    def _diagnostics(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            tr("Diagnose speichern", "Save diagnostics"),
            tr("sprintsplit-diagnose.zip", "sprintsplit-diagnostics.zip"),
            tr("Zip-Archiv (*.zip)", "Zip archive (*.zip)"),
        )
        if not path:
            return
        try:
            export_diagnostics(Path(path), log_dir())
        except StorageError as e:
            QMessageBox.warning(
                self, tr("Diagnose", "Diagnostics"), report(e, "Exporting diagnostics").message
            )

    def closeEvent(self, event: QCloseEvent) -> None:
        running = []
        if self.model.queue.busy:
            running.append(
                tr(
                    "Es laufen noch Analysen. Sie werden beim nächsten Start neu begonnen.",
                    "Analyses are still running. They will start over the next time the program runs.",
                )
            )
        if any(export.running for export in self.findChildren(VideoExport)):
            running.append(
                tr(
                    "Ein Video wird noch exportiert. Es geht dabei verloren.",
                    "A video is still being exported. It will be lost.",
                )
            )
        if running:
            question = "\n".join([*running, tr("Beenden?", "Quit?")])
            answer = QMessageBox.question(self, tr("Beenden", "Quit"), question)
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        for export in self.findChildren(VideoExport):
            export.cancel()
            export.wait()
        for comparison in self.findChildren(CompareWindow):
            comparison.close()
        self.close_review()
        self.model.queue.shutdown()
        super().closeEvent(event)
