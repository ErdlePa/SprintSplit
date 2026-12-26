"""The athletes page: all as cards; one opened with best figures, history and analyses."""

from collections import defaultdict

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from sprintsplit.app.history.model import athlete_history
from sprintsplit.app.history.view import HistoryDialog
from sprintsplit.app.library.cards import MARGINS, AthleteCard, CardGrid
from sprintsplit.app.library.model import Filter, LibraryModel, best_sprint
from sprintsplit.app.library.photo import avatar, avatar_icon
from sprintsplit.app.library.profile import ProfileDialog
from sprintsplit.app.library.view import LibraryView
from sprintsplit.app.support import style
from sprintsplit.app.support.errors import UserFacingError
from sprintsplit.app.support.formatting import MeasurementFormatting
from sprintsplit.app.support.icons import set_icon
from sprintsplit.app.support.navigation import DrillPage
from sprintsplit.app.support.style import Tile, card, page_title
from sprintsplit.core.kinematics import Sex
from sprintsplit.core.language import tr
from sprintsplit.storage.library import AnalysisRecord, Athlete

_LIST_AVATAR = 40
_CARD_AVATAR = 88
_PAGE_AVATAR = 84
_CARD = QSize(232, 238)


def athlete_icon(athlete: Athlete, size: int = _LIST_AVATAR) -> QIcon:
    ratio = QApplication.primaryScreen().devicePixelRatio()
    return avatar_icon(avatar(athlete.photo, athlete.name, size, ratio))


def athlete_line(athlete: Athlete) -> str:
    """Sex and size as one line, whatever is known."""
    parts = [{Sex.MALE: tr("Männlich", "Male"), Sex.FEMALE: tr("Weiblich", "Female"), None: ""}[athlete.sex]]
    if athlete.height_meters:
        parts.append(f"{MeasurementFormatting.compact(athlete.height_meters * 100, 0)} cm")
    return " · ".join(p for p in parts if p)


class AthletesView(DrillPage):
    open_requested = Signal(str)
    compare_requested = Signal(str, str)
    export_requested = Signal(str, list)
    """As of `LibraryView`."""

    def __init__(self, model: LibraryModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._model = model
        self._athlete_id: str | None = None
        """Whose page is open or was last."""
        new = QPushButton(tr(" Neuer Athlet", " New athlete"))
        new.setObjectName("primary")
        set_icon(new, "plus", style.ON_ACCENT, 18)
        new.clicked.connect(lambda: self._edit(None))
        self.cards = CardGrid(_CARD)
        self.cards.opened.connect(self.open_athlete)
        self.empty = QLabel(
            tr(
                "Noch keine Athleten.\nMit „Neuer Athlet“ den ersten anlegen.",
                "No athletes yet.\nAdd the first one with “New athlete”.",
            )
        )
        self.empty.setObjectName("emptyLibraryLabel")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        head = QHBoxLayout()
        head.addWidget(page_title(tr("Athleten", "Athletes")), 1)
        head.addWidget(new)
        overview = QVBoxLayout(self.overview)
        overview.setContentsMargins(*MARGINS)
        overview.setSpacing(12)
        head.setContentsMargins(7, 0, 23, 0)
        overview.addLayout(head)
        overview.addWidget(self.cards, 1)
        overview.addWidget(self.empty, 1)

        self.picture = QLabel()
        self.picture.setFixedSize(_PAGE_AVATAR, _PAGE_AVATAR)
        self.title = page_title(name="heading")
        self.subtitle = QLabel()
        self.subtitle.setObjectName("subheading")
        history = QPushButton(tr("Verlauf …", "History…"))
        history.clicked.connect(self._history)
        edit = QPushButton(tr("Profil bearbeiten", "Edit profile"))
        edit.clicked.connect(lambda: self._edit(self._athlete()))
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addStretch()
        titles.addWidget(self.title)
        titles.addWidget(self.subtitle)
        titles.addStretch()
        profile, body = card()
        person = QHBoxLayout()
        person.setSpacing(16)
        person.addWidget(self.picture)
        person.addLayout(titles, 1)
        person.addWidget(history)
        person.addWidget(edit)
        body.addLayout(person)
        self.tiles = {
            "speed": Tile(tr("Bestes VMax", "Best VMax"), accent=True),
            "contact": Tile(tr("Kürzeste Kontaktzeit", "Shortest contact time")),
        }
        top = QHBoxLayout()
        top.setSpacing(12)
        top.addWidget(profile, 5)
        for tile in self.tiles.values():
            tile.setSizePolicy(tile.sizePolicy().horizontalPolicy(), profile.sizePolicy().verticalPolicy())
            top.addWidget(tile, 2)
        self.analyses = LibraryView(model, filters=True)
        self.analyses.open_requested.connect(self.open_requested)
        self.analyses.compare_requested.connect(self.compare_requested)
        self.analyses.export_requested.connect(self.export_requested)
        detail = QVBoxLayout(self.detail)
        detail.setContentsMargins(24, 8, 24, 20)
        detail.setSpacing(12)
        detail.addLayout(top)
        detail.addWidget(self.analyses, 1)

        self.overview.setFocusProxy(self.cards)
        self.detail.setFocusProxy(self.analyses.table)
        model.changed.connect(self.refresh)
        self.refresh()

    def opened(self) -> str | None:
        """What `open_athlete` shows now; `None` on the overview."""
        return self._athlete_id if self.is_open() else None

    def card_place(self) -> QRect | None:
        return self.cards.place_of(self._athlete_id or "", self.stack)

    def open_athlete(self, athlete_id: str) -> None:
        self._athlete_id = athlete_id
        self._show_athlete()
        self.open_detail()

    def refresh(self) -> None:
        athletes = self._model.athletes()
        records: dict[str | None, list[AnalysisRecord]] = defaultdict(list)
        for record in self._model.analyses():
            records[record.athlete_id].append(record)
        ratio = QApplication.primaryScreen().devicePixelRatio()
        cards = []
        for athlete in athletes:
            speed, _ = best_sprint(records[athlete.id])
            picture = avatar(athlete.photo, athlete.name, _CARD_AVATAR, ratio)
            line = athlete_line(athlete) or tr("Keine Angaben", "No details")
            shown = "" if speed is None else MeasurementFormatting.speed(speed)
            cards.append((athlete.id, athlete.name, AthleteCard(athlete.name, line, shown, picture)))
        self.cards.fill(cards)
        self.cards.setVisible(bool(athletes))
        self.empty.setVisible(not athletes)
        self._show_athlete()

    def _athlete(self) -> Athlete | None:
        return next((a for a in self._model.athletes() if a.id == self._athlete_id), None)

    def _show_athlete(self) -> None:
        athlete = self._athlete()
        if athlete is None:  # none chosen yet, or deleted
            self.analyses.set_scope(Filter(nothing=True))
            self.home()
            return
        ratio = QApplication.primaryScreen().devicePixelRatio()
        self.picture.setPixmap(avatar(athlete.photo, athlete.name, _PAGE_AVATAR, ratio))
        self.title.setText(athlete.name)
        self.subtitle.setText(athlete_line(athlete) or tr("Keine Angaben", "No details"))
        self.analyses.set_scope(Filter(athlete_id=athlete.id))
        speed, contact = best_sprint(self._model.analyses(Filter(athlete_id=athlete.id)))
        self.tiles["speed"].set_text(MeasurementFormatting.speed(speed))
        self.tiles["contact"].set_text(MeasurementFormatting.time(contact))

    def _edit(self, athlete: Athlete | None) -> None:
        """Creates one without `athlete`, whose page opens then."""
        dialog = ProfileDialog(self._model, athlete, self)
        if dialog.exec() == ProfileDialog.DialogCode.Accepted and dialog.athlete_id is not None:
            self.open_athlete(dialog.athlete_id)
        dialog.deleteLater()

    def _history(self) -> None:
        athlete = self._athlete()
        if athlete is None:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)  # every analysis is read
        failed = ""
        try:
            points, skipped = athlete_history(self._model, athlete.id)
        except UserFacingError as e:
            failed = e.message
        finally:
            QApplication.restoreOverrideCursor()
        if failed:
            QMessageBox.warning(self, tr("Verlauf", "History"), failed)
            return
        dialog = HistoryDialog(athlete.name, points, skipped, self)
        dialog.exec()
        dialog.deleteLater()
