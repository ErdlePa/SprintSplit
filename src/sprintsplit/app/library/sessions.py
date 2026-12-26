"""The sessions page: all sessions as cards; one opened with athletes, new recordings and analyses."""

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from datetime import date

from PySide6.QtCore import QDate, QLocale, QPoint, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QPainter, QPixmap, QResizeEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDateEdit,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from sprintsplit.app.library.airdrop import AIRDROP_SUPPORTED, AirDropInbox
from sprintsplit.app.library.athletes import athlete_icon, athlete_line
from sprintsplit.app.library.banner import HEIGHT, SessionBanner
from sprintsplit.app.library.cards import MARGINS, CardGrid, SessionCard
from sprintsplit.app.library.figures import figure_pixmap, logo_fill
from sprintsplit.app.library.model import Filter, LibraryModel, best_sprint
from sprintsplit.app.library.photo import avatar, avatar_icon
from sprintsplit.app.library.rows import AthleteDelegate
from sprintsplit.app.library.run_type import RunTypeDialog
from sprintsplit.app.library.view import LibraryView
from sprintsplit.app.support import style
from sprintsplit.app.support.dialogs import dialog_buttons, fill_with_form
from sprintsplit.app.support.errors import UserFacingError
from sprintsplit.app.support.formatting import MeasurementFormatting
from sprintsplit.app.support.icons import blank_pixmap, pixmap, plus_button, set_icon
from sprintsplit.app.support.language import current_locale
from sprintsplit.app.support.navigation import DrillPage
from sprintsplit.app.support.style import Card, TwoLineDelegate, page_title
from sprintsplit.core.language import tr
from sprintsplit.storage.library import AnalysisMode, AnalysisRecord

_ID = Qt.ItemDataRole.UserRole
LEGACY = "-"
"""Stands for the analyses from before there were sessions."""
_ALL = ""
"""List entry for all athletes of the session."""
_ATHLETE_ICON = 54
_CARD_AVATAR = 44


def _recordings(count: int) -> str:
    return (
        tr("1 Aufnahme", "1 recording")
        if count == 1
        else tr(f"{count} Aufnahmen", f"{count} recordings")
        if count
        else tr("Keine Aufnahmen", "No recordings")
    )


def _day_text(day: date) -> str:
    weekday = tr("'Heute'", "'Today'") if day == date.today() else "dddd"
    words = tr(f"{weekday}, d. MMMM yyyy", f"{weekday}, d MMMM yyyy")
    return current_locale().toString(QDate(day.year, day.month, day.day), words)


def _mode(records: Sequence[AnalysisRecord]) -> AnalysisMode:
    """What was run most, for the sprinter in the picture."""
    starts = sum(r.mode is AnalysisMode.BLOCK_START for r in records)
    return AnalysisMode.BLOCK_START if 2 * starts > len(records) else AnalysisMode.TOP_SPEED


def _session_card(
    title: str,
    day: str,
    sheet: tuple[str, str] | None,
    records: Sequence[AnalysisRecord],
    athletes: tuple[QPixmap, ...],
) -> SessionCard:
    speed, _ = best_sprint(records)
    shown = "" if speed is None else MeasurementFormatting.speed(speed)
    return SessionCard(title, day, sheet, _recordings(len(records)), shown, _mode(records), athletes)


def _everyone_icon() -> QIcon:
    """Two people on the colours of the logo."""
    ratio = QApplication.primaryScreen().devicePixelRatio()
    picture = blank_pixmap(_ATHLETE_ICON, ratio)
    circle = QRectF(0, 0, _ATHLETE_ICON, _ATHLETE_ICON)
    painter = QPainter(picture)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(logo_fill(circle))
    painter.drawEllipse(circle)
    people = 28
    corner = round((_ATHLETE_ICON - people) / 2)
    painter.drawPixmap(corner, corner, pixmap("people", style.ON_NAVY, people, ratio))
    painter.end()
    return avatar_icon(picture)


class SessionDialog(QDialog):
    """Name and day of a session."""

    def __init__(self, name: str, day: date, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Session")
        self.name = QLineEdit(name)
        self.name.setPlaceholderText(tr("z. B. Blockstart-Training", "e.g. block start training"))
        self.day = QDateEdit(QDate(day.year, day.month, day.day))
        self.day.setCalendarPopup(True)
        self.day.setDisplayFormat(tr("dd.MM.yyyy", "d MMM yyyy"))
        form = QFormLayout()
        form.addRow("&Name", self.name)
        form.addRow(tr("&Datum", "&Date"), self.day)
        self.setMinimumWidth(380)
        fill_with_form(self, form, tr("Speichern", "Save"))

    def choice(self) -> tuple[str, date]:
        chosen = self.day.date()
        return self.name.text(), date(chosen.year(), chosen.month(), chosen.day())


class AddAthletesDialog(QDialog):
    """Pick the athletes to add to a session, each as id, "name\nline" and picture."""

    def __init__(self, athletes: list[tuple[str, str, QIcon]], parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Athleten hinzufügen", "Add athletes"))
        self.resize(360, 420)
        self.list = QListWidget()
        self.list.setIconSize(QSize(40, 40))
        self.list.setItemDelegate(TwoLineDelegate(self.list))
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        for athlete_id, text, icon in athletes:
            item = QListWidgetItem(icon, text, self.list)
            item.setData(_ID, athlete_id)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(16)
        layout.addWidget(self.list)
        layout.addWidget(dialog_buttons(self, tr("Hinzufügen", "Add")))

    def choice(self) -> list[str]:
        return [str(item.data(_ID)) for item in self.list.selectedItems()]


class SessionsView(DrillPage):
    """All sessions as cards; one opened with its athletes, new recordings per athlete and the analyses."""

    open_requested = Signal(str)
    compare_requested = Signal(str, str)
    export_requested = Signal(str, list)
    """As of `LibraryView`."""
    import_requested = Signal(str, str, str)
    """Session id, athlete id (empty to assign one later) and `AnalysisMode` value to import videos for."""

    def __init__(
        self, model: LibraryModel, airdrop: AirDropInbox | None = None, parent: QWidget | None = None
    ) -> None:
        """`airdrop`: goes on waiting for videos when the page is built anew."""
        super().__init__(parent)
        self.model = model
        self._chosen: str | None = None
        """The session (or `LEGACY`) whose page is open or was last."""
        self._build_overview()
        self._build_detail()
        self._build_airdrop(airdrop)
        self.athletes.currentItemChanged.connect(lambda *_: self._select_athlete())
        model.changed.connect(self.refresh)
        self.refresh()

    def _build_overview(self) -> None:
        new = QPushButton(tr(" Neue Session", " New session"))
        new.setObjectName("primary")
        new.setToolTip(
            tr(
                "Neue Session mit dem heutigen Datum als Namen anlegen",
                "Create a new session named after today's date",
            )
        )
        set_icon(new, "plus", style.ON_ACCENT, 18)
        new.clicked.connect(self._new)
        self.cards = CardGrid(QSize(330, 164), first=230)
        self.cards.opened.connect(self.open_session)
        banner = SessionBanner()
        banner.title.setText(tr("Noch keine Session", "No sessions yet"))
        banner.subtitle.setText(
            tr(
                "Session anlegen, Athleten hinzufügen, Videos laden.",
                "Create a session, add athletes, load videos.",
            )
        )
        banner.set_figures([])
        banner.more_button.hide()
        banner.start_button.clicked.connect(self._new)
        self.welcome = QWidget()
        """In place of the cards while there are none."""
        around = QVBoxLayout(self.welcome)
        around.setContentsMargins(7, 0, 23, 0)
        around.addWidget(banner)
        around.addStretch()
        head = QHBoxLayout()
        head.setContentsMargins(7, 0, 23, 0)
        head.addWidget(page_title("Sessions"), 1)
        head.addWidget(new)
        layout = QVBoxLayout(self.overview)
        layout.setContentsMargins(*MARGINS)
        layout.setSpacing(12)
        layout.addLayout(head)
        layout.addWidget(self.welcome, 1)
        self.overview.setFocusProxy(self.cards)
        layout.addWidget(self.cards, 1)

    def _build_detail(self) -> None:
        self.banner = SessionBanner()
        self.banner.start_button.hide()
        self.banner.more_button.clicked.connect(self._open_menu)
        self.session_menu = QMenu(self)
        self.session_menu.addAction(tr("Bearbeiten …", "Edit…"), self._edit)
        self.remove_action = self.session_menu.addAction("", self._remove_athlete)
        self.session_menu.addAction(tr("Session löschen …", "Delete session…"), self._delete)

        self.athletes = QListWidget()
        self.athletes.setObjectName("athleteStrip")
        self.athletes.setViewMode(QListView.ViewMode.IconMode)
        self.athletes.setFlow(QListView.Flow.LeftToRight)
        self.athletes.setMovement(QListView.Movement.Static)
        self.athletes.setResizeMode(QListView.ResizeMode.Adjust)
        self.athletes.setWrapping(False)
        self.athletes.setIconSize(QSize(_ATHLETE_ICON, _ATHLETE_ICON))
        self.athletes.setItemDelegate(AthleteDelegate(self.athletes))
        self.athletes.setCursor(Qt.CursorShape.PointingHandCursor)
        self.athletes.setMouseTracking(True)
        self.athletes.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.athletes.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.athletes.customContextMenuRequested.connect(self._athlete_menu)
        self.add_button = plus_button(tr("Athleten zur Session hinzufügen", "Add athletes to the session"))
        self.add_button.clicked.connect(self._add_athletes)
        self.import_button = QPushButton(tr(" Aufnahme hinzufügen", " Add recording"))
        self.import_button.setObjectName("primary")
        set_icon(self.import_button, "plus", style.ON_ACCENT, 18)
        self.import_button.clicked.connect(self._import)
        self.airdrop_button = QPushButton(" AirDrop")
        set_icon(self.airdrop_button, "airdrop", style.ACCENT_TEXT, 18)
        self.airdrop_button.clicked.connect(self._wait_for_airdrop)
        self.athlete_panel = Card(tr("Athleten", "Athletes"))
        self.athlete_panel.setFixedHeight(HEIGHT)
        self.athlete_panel.head.insertWidget(1, self.add_button)
        for widget in (self.airdrop_button, self.import_button):
            self.athlete_panel.head.addWidget(widget)
        self.airdrop_button.setVisible(AIRDROP_SUPPORTED)  # not before it is in the panel: it would pop up
        self.athlete_panel.body.setContentsMargins(10, 0, 10, 4)
        self.athlete_panel.body.addWidget(self.athletes)

        self.library_view = LibraryView(self.model)
        self.library_view.open_requested.connect(self.open_requested)
        self.library_view.compare_requested.connect(self.compare_requested)
        self.library_view.export_requested.connect(self.export_requested)
        top = QHBoxLayout()
        top.setSpacing(12)
        top.addWidget(self.banner, 1)
        top.addWidget(self.athlete_panel, 1)
        layout = QVBoxLayout(self.detail)
        layout.setContentsMargins(24, 8, 24, 20)
        layout.setSpacing(12)
        layout.addLayout(top)
        self.detail.setFocusProxy(self.library_view.table)
        layout.addWidget(self.library_view, 1)

    def _build_airdrop(self, airdrop: AirDropInbox | None) -> None:
        """Below both pages: the videos go to the session named there, whatever is shown."""
        self.airdrop = airdrop or AirDropInbox(self.model)
        self.airdrop.setParent(self)
        self.airdrop.changed.connect(self._show_airdrop)
        self.airdrop_figure = QLabel()
        self.airdrop_title = QLabel()
        self.airdrop_title.setObjectName("value")
        self.airdrop_note = QLabel()
        self.airdrop_note.setObjectName("muted")
        for label in (self.airdrop_title, self.airdrop_note):
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(True)
        self.airdrop_stop = QPushButton()
        self.airdrop_stop.clicked.connect(lambda: self.airdrop.stop())
        panel = QFrame()
        panel.setObjectName("live")
        lines = QVBoxLayout()
        lines.setSpacing(2)
        lines.addWidget(self.airdrop_title)
        lines.addWidget(self.airdrop_note)
        row = QHBoxLayout(panel)
        row.setContentsMargins(14, 10, 16, 10)
        row.setSpacing(14)
        row.addWidget(self.airdrop_figure)
        row.addLayout(lines, 1)
        row.addWidget(self.airdrop_stop)
        self.airdrop_panel = QWidget()
        around = QVBoxLayout(self.airdrop_panel)
        around.setContentsMargins(24, 0, 24, 20)
        around.addWidget(panel)
        self.airdrop_panel.hide()
        self.outer.addWidget(self.airdrop_panel)
        self._show_airdrop()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._show_chosen_athlete()

    def _show_chosen_athlete(self) -> None:
        def scroll() -> None:
            if (chosen := self.athletes.currentItem()) is not None:
                self.athletes.scrollToItem(chosen)

        QTimer.singleShot(0, self, scroll)  # once the cards are laid out in the new width

    # --- Content ----------------------------------------------------------------------------------------

    def session_id(self) -> str | None:
        """The opened session; `None` for the analyses without session or if none was opened."""
        return None if self._chosen == LEGACY else self._chosen

    def athlete_id(self) -> str | None:
        item = self.athletes.currentItem()
        data = None if item is None else str(item.data(_ID))
        return data or None

    def opened(self) -> str | None:
        """What `open_session` shows now; `None` on the overview."""
        return self._chosen if self.is_open() else None

    def card_place(self) -> QRect | None:
        return self.cards.place_of(self._chosen or "", self.stack)

    def open_session(self, session_id: str) -> None:
        """`LEGACY` opens the analyses without session."""
        keep = self.athlete_id() if session_id == self._chosen else None
        self._chosen = session_id
        self._show_session(keep)
        self.open_detail()

    def refresh(self) -> None:
        """Rebuilds the cards and the opened page; keeps the choice."""
        records: dict[str | None, list[AnalysisRecord]] = defaultdict(list)
        for record in self.model.analyses():
            records[record.session_id].append(record)
        ratio = QApplication.primaryScreen().devicePixelRatio()
        pictures = {a.id: avatar(a.photo, a.name, _CARD_AVATAR, ratio) for a in self.model.athletes()}
        cards = []
        for session in self.model.sessions():
            members = tuple(pictures[a.id] for a in self.model.session_athletes(session.id))
            month = current_locale().monthName(session.day.month, QLocale.FormatType.ShortFormat).rstrip(".")
            sheet = (month, str(session.day.day))
            day = _day_text(session.day)
            card = _session_card(session.name, day, sheet, records[session.id], members)
            cards.append((session.id, session.name, card))
        if records[None]:
            title = tr("Frühere Analysen", "Earlier analyses")
            cards.append(
                (
                    LEGACY,
                    title,
                    _session_card(title, tr("Ohne Session", "Without session"), None, records[None], ()),
                )
            )
        self.cards.fill(cards)
        self.cards.setVisible(bool(cards))
        self.welcome.setVisible(not cards)
        if self._chosen not in {card_id for card_id, _, _ in cards}:  # none opened yet, or deleted
            self._chosen = None
        self._show_session(self.athlete_id())

    def _show_session(self, keep_athlete: str | None) -> None:
        session_id, legacy = self.session_id(), self._chosen == LEGACY
        self.banner.more_button.setVisible(session_id is not None)
        self.athlete_panel.setVisible(session_id is not None)
        records = (
            []
            if self._chosen is None
            else self.model.analyses(Filter(session_id=session_id, without_session=legacy))
        )
        self._show_figures(records)
        self.athletes.blockSignals(True)
        self.athletes.clear()
        if session_id is not None:
            counts = Counter(r.athlete_id for r in records)
            everyone = QListWidgetItem(
                _everyone_icon(),
                tr(f"Alle\n{_recordings(len(records))}", f"All\n{_recordings(len(records))}"),
                self.athletes,
            )
            everyone.setData(_ID, _ALL)
            self.athletes.setCurrentItem(everyone)
            for athlete in self.model.session_athletes(session_id):
                text = f"{athlete.name}\n{_recordings(counts[athlete.id])}"
                entry = QListWidgetItem(athlete_icon(athlete, _ATHLETE_ICON), text, self.athletes)
                entry.setData(_ID, athlete.id)
                if athlete.id == keep_athlete:
                    self.athletes.setCurrentItem(entry)
        self.athletes.blockSignals(False)
        self._show_chosen_athlete()
        if self._chosen is None:
            self.home()
        elif session_id is None:
            self.banner.title.setText(tr("Frühere Analysen", "Earlier analyses"))
            self.banner.subtitle.setText(
                tr("Analysen aus der Zeit vor den Sessions.", "Analyses from before there were sessions.")
            )
        else:
            try:
                session = self.model.session(session_id)
            except UserFacingError as e:  # gone since the list was built
                QMessageBox.warning(self, "Session", e.message)
                return
            self.banner.title.setText(session.name)
            self.banner.subtitle.setText(_day_text(session.day))
        self._select_athlete()

    def _show_figures(self, records: list[AnalysisRecord]) -> None:
        self.banner.mode = _mode(records)
        self.banner.update()
        speed, contact = best_sprint(records)
        figures = [
            (
                str(len(records)),
                tr("Aufnahme", "Recording") if len(records) == 1 else tr("Aufnahmen", "Recordings"),
            )
        ]
        if speed is not None:
            figures.append((MeasurementFormatting.speed(speed), tr("Bestes VMax", "Best VMax")))
        if contact is not None:
            figures.append(
                (MeasurementFormatting.time(contact), tr("Kürzeste Kontaktzeit", "Shortest contact time"))
            )
        self.banner.set_figures(figures if records else [])

    def _select_athlete(self) -> None:
        session_id, athlete_id = self.session_id(), self.athlete_id()
        chosen = athlete_id is not None
        self.import_button.setToolTip(
            tr("Videos für den gewählten Athleten hinzufügen", "Add videos for the chosen athlete")
            if chosen
            else tr(
                "Videos ohne Athlet hinzufügen und später zuordnen",
                "Add videos without an athlete and assign them later",
            )
        )
        self.airdrop_button.setToolTip(
            tr(
                "Per AirDrop ankommende Videos diesem Athleten zuordnen",
                "Assign videos arriving by AirDrop to this athlete",
            )
            if chosen
            else tr(
                "Per AirDrop ankommende Videos ohne Athlet hinzufügen",
                "Add videos arriving by AirDrop without an athlete",
            )
        )
        item = self.athletes.currentItem()
        self.remove_action.setVisible(chosen)
        if chosen and item is not None:
            name = item.text().partition("\n")[0]
            self.remove_action.setText(
                tr(f"{name} aus der Session entfernen", f"Remove {name} from the session")
            )
        self.library_view.set_scope(
            Filter(nothing=True)
            if self._chosen is None
            else Filter(athlete_id=athlete_id, session_id=session_id, without_session=self._chosen == LEGACY)
        )

    # --- Actions ----------------------------------------------------------------------------------------

    def _run(self, action: Callable[[], object]) -> None:
        try:
            action()
        except UserFacingError as e:
            QMessageBox.warning(self, "SprintSplit", e.message)

    def _new(self) -> None:
        """Named after today; "Bearbeiten" changes name and day."""
        try:
            session_id = self.model.new_session(date.today())
        except UserFacingError as e:
            QMessageBox.warning(self, "Session", e.message)
        else:
            self.open_session(session_id)

    def _open_menu(self) -> None:
        button = self.banner.more_button
        corner = button.mapToGlobal(button.rect().bottomRight())
        self.session_menu.exec(corner - QPoint(self.session_menu.sizeHint().width(), -6))

    def _athlete_menu(self, position: QPoint) -> None:
        if self.athletes.itemAt(position) is not None and self.remove_action.isVisible():  # the click chose
            menu = QMenu(self)
            menu.addAction(self.remove_action)
            menu.exec(self.athletes.viewport().mapToGlobal(position))

    def _edit(self) -> None:
        session_id = self.session_id()
        if session_id is None:
            return
        try:
            session = self.model.session(session_id)
        except UserFacingError as e:
            QMessageBox.warning(self, "Session", e.message)
            return
        dialog = SessionDialog(session.name, session.day, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            name, day = dialog.choice()
            self._run(lambda: self.model.save_session(session_id, name, day))
        dialog.deleteLater()

    def _delete(self) -> None:
        session_id = self.session_id()
        if session_id is None:
            return
        try:
            name = self.model.session(session_id).name
        except UserFacingError as e:
            QMessageBox.warning(self, "Session", e.message)
            return
        answer = QMessageBox.question(
            self,
            tr("Session löschen", "Delete session"),
            tr(
                f"„{name}“ löschen? Die Analysen bleiben erhalten und stehen unter „Frühere Analysen“.",
                f"Delete “{name}”? The analyses are kept and can be found under “Earlier analyses”.",
            ),
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._run(lambda: self.model.delete_session(session_id))

    def _add_athletes(self) -> None:
        session_id = self.session_id()
        if session_id is None:
            return
        members = {a.id for a in self.model.session_athletes(session_id)}
        candidates = [
            (a.id, f"{a.name}\n{athlete_line(a) or tr('Keine Angaben', 'No details')}", athlete_icon(a))
            for a in self.model.athletes()
            if a.id not in members
        ]
        if not candidates:
            QMessageBox.information(
                self,
                tr("Athleten hinzufügen", "Add athletes"),
                tr(
                    "Alle Athleten sind schon in der Session. Neue im Reiter „Athleten“ anlegen.",
                    "All athletes are in the session already. Add new ones in the “Athletes” tab.",
                ),
            )
            return
        dialog = AddAthletesDialog(candidates, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._run(lambda: self.model.add_session_athletes(session_id, dialog.choice()))
        dialog.deleteLater()

    def _remove_athlete(self) -> None:
        session_id, athlete_id = self.session_id(), self.athlete_id()
        if session_id is not None and athlete_id is not None:
            self._run(lambda: self.model.remove_session_athlete(session_id, athlete_id))

    def _ask_run_type(self, title: str) -> tuple[str, str | None, AnalysisMode] | None:
        """Session, athlete (`None` with "Alle" chosen) and the chosen type; `None` if the question was
        cancelled."""
        session_id, athlete_id, item = self.session_id(), self.athlete_id(), self.athletes.currentItem()
        if session_id is None or item is None:
            return None
        dialog = RunTypeDialog(title, None if athlete_id is None else item.text().partition("\n")[0], self)
        dialog.exec()
        dialog.deleteLater()
        return None if dialog.mode is None else (session_id, athlete_id, dialog.mode)

    def _import(self) -> None:
        if answer := self._ask_run_type(tr("Aufnahme hinzufügen", "Add recording")):
            session_id, athlete_id, mode = answer
            self.import_requested.emit(session_id, athlete_id or "", mode.value)

    def _wait_for_airdrop(self) -> None:
        if answer := self._ask_run_type(tr("Per AirDrop empfangen", "Receive by AirDrop")):
            self._run(lambda: self.airdrop.wait_for(*answer))

    def _show_airdrop(self) -> None:
        """Stays in view whichever session is chosen: the videos go to the one named here."""
        inbox = self.airdrop
        if inbox.mode is not None:
            self.airdrop_figure.setPixmap(figure_pixmap(inbox.mode, 48, self.devicePixelRatioF()))
            self.airdrop_title.setText(
                tr(f"Wartet auf AirDrop: {inbox.title}", f"Waiting for AirDrop: {inbox.title}")
            )
        self.airdrop_figure.setVisible(inbox.waiting)
        self.airdrop_title.setVisible(inbox.waiting)
        self.airdrop_note.setText(
            inbox.note
            or tr(
                "Videos jetzt per AirDrop senden. Sie werden automatisch hinzugefügt.",
                "Send videos by AirDrop now. They are added automatically.",
            )
        )
        self.airdrop_stop.setText(tr("Beenden", "Stop") if inbox.waiting else tr("Ausblenden", "Hide"))
        self.airdrop_panel.setVisible(inbox.waiting or bool(inbox.note))
