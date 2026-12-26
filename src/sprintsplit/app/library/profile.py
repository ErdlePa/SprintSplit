"""The profile of an athlete as a sheet: picture, name, sex, size and a note."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from sprintsplit.app.library.model import LibraryModel
from sprintsplit.app.library.photo import PhotoCropDialog, avatar, load_photo
from sprintsplit.app.support.dialogs import dialog_buttons
from sprintsplit.app.support.errors import UserFacingError
from sprintsplit.app.support.formatting import MeasurementFormatting
from sprintsplit.app.support.style import card
from sprintsplit.core.kinematics import Sex
from sprintsplit.core.language import tr
from sprintsplit.storage.library import Athlete

_AVATAR = 104


class ProfileDialog(QDialog):
    """Creates (`athlete` `None`), changes or deletes an athlete; stays open while the input is refused."""

    def __init__(self, model: LibraryModel, athlete: Athlete | None, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Neuer Athlet", "New athlete") if athlete is None else tr("Profil", "Profile"))
        self.setMinimumWidth(440)
        self._model, self._athlete = model, athlete
        self.athlete_id = None if athlete is None else athlete.id
        """Who was saved; `None` after deleting."""
        self._photo = None if athlete is None else athlete.photo
        self.picture = QLabel()
        self.picture.setFixedSize(_AVATAR, _AVATAR)
        choose = QPushButton(tr("Bild wählen …", "Choose picture…"))
        choose.clicked.connect(self._choose_photo)
        self.remove_photo = QPushButton(tr("Entfernen", "Remove"))
        self.remove_photo.setObjectName("ghost")
        self.remove_photo.clicked.connect(lambda: self._set_photo(None))
        pictures = QHBoxLayout()
        pictures.addStretch()
        for button in (choose, self.remove_photo):
            button.setAutoDefault(False)
            pictures.addWidget(button)
        pictures.addStretch()

        self.name = QLineEdit("" if athlete is None else athlete.name)
        self.name.textChanged.connect(lambda: self._set_photo(self._photo))  # the initials follow
        self.sex = QComboBox()
        for label, sex in (
            (tr("Keine Angabe", "Not specified"), None),
            (tr("Männlich", "Male"), Sex.MALE),
            (tr("Weiblich", "Female"), Sex.FEMALE),
        ):
            self.sex.addItem(label, sex.value if sex else None)
        self.height_cm = QLineEdit()
        self.height_cm.setPlaceholderText(tr("z. B. 182", "e.g. 182"))
        self.notes = QLineEdit("" if athlete is None else athlete.notes)
        if athlete is not None:
            self.sex.setCurrentIndex(max(0, self.sex.findData(athlete.sex.value if athlete.sex else None)))
            if athlete.height_meters:
                self.height_cm.setText(MeasurementFormatting.compact(athlete.height_meters * 100, 1))
        form = QFormLayout()
        form.setHorizontalSpacing(20)
        form.setVerticalSpacing(12)
        form.addRow("&Name", self.name)
        form.addRow(tr("&Geschlecht", "&Sex"), self.sex)
        form.addRow(tr("&Körpergröße (cm)", "Body &height (cm)"), self.height_cm)
        form.addRow(tr("No&tiz", "No&te"), self.notes)
        frame, body = card(14)
        body.addWidget(self.picture, 0, Qt.AlignmentFlag.AlignHCenter)
        body.addLayout(pictures)
        body.addLayout(form)

        buttons = QHBoxLayout()
        if athlete is not None:
            delete = QPushButton(tr("Löschen …", "Delete…"))
            delete.setObjectName("danger")
            delete.setAutoDefault(False)
            delete.clicked.connect(self._delete)
            buttons.addWidget(delete)
        buttons.addStretch()
        buttons.addWidget(dialog_buttons(self, tr("Speichern", "Save")))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(16)
        layout.addWidget(frame)
        layout.addLayout(buttons)
        self._set_photo(self._photo)
        self.name.setFocus()

    def _set_photo(self, photo: bytes | None) -> None:
        self._photo = photo
        ratio = QApplication.primaryScreen().devicePixelRatio()
        self.picture.setPixmap(avatar(photo, self.name.text() or "?", _AVATAR, ratio))
        self.remove_photo.setVisible(photo is not None)

    def _choose_photo(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("Bild wählen", "Choose picture"),
            "",
            tr(
                "Bilder (*.jpg *.jpeg *.png *.bmp *.webp);;Alle Dateien (*)",
                "Pictures (*.jpg *.jpeg *.png *.bmp *.webp);;All files (*)",
            ),
        )
        if not path:
            return
        try:
            image = load_photo(Path(path))
        except UserFacingError as e:
            QMessageBox.warning(self, tr("Bild", "Picture"), e.message)
            return
        dialog = PhotoCropDialog(image, self)
        try:
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self._set_photo(dialog.photo())
        except UserFacingError as e:
            QMessageBox.warning(self, tr("Bild", "Picture"), e.message)
        finally:
            dialog.deleteLater()

    def accept(self) -> None:
        sex = self.sex.currentData()
        try:
            self.athlete_id = self._model.save_athlete(
                self.athlete_id,
                self.name.text(),
                Sex(sex) if sex else None,
                self.height_cm.text(),
                self.notes.text(),
                self._photo,
            )
        except UserFacingError as e:
            QMessageBox.warning(self, tr("Athlet nicht gespeichert", "Athlete not saved"), e.message)
            return
        super().accept()

    def _delete(self) -> None:
        if self._athlete is None:
            return
        answer = QMessageBox.question(
            self,
            tr("Athlet löschen", "Delete athlete"),
            tr(
                f"„{self._athlete.name}“ löschen? Die Analysen bleiben erhalten, ohne Athlet.",
                f"Delete “{self._athlete.name}”? The analyses are kept, without an athlete.",
            ),
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self._model.delete_athlete(self._athlete.id)
        except UserFacingError as e:
            QMessageBox.warning(self, tr("Athlet nicht gelöscht", "Athlete not deleted"), e.message)
            return
        self.athlete_id = None
        super().accept()
