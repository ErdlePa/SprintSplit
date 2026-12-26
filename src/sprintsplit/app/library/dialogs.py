"""Import, athletes and settings dialogs."""

from collections.abc import Sequence
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from sprintsplit.app.help.texts import explain
from sprintsplit.app.library.model import inspect_video
from sprintsplit.app.library.trim import TrimDialog
from sprintsplit.app.support.dialogs import dialog_buttons, fill_with_form, lane_width_box
from sprintsplit.app.support.errors import report
from sprintsplit.app.support.language import LANGUAGE_NAMES
from sprintsplit.app.support.settings import AppSettings
from sprintsplit.app.support.texts import MODE_NAMES, NO_ATHLETE
from sprintsplit.core.language import Language, language, tr
from sprintsplit.pipeline.backend import available_providers
from sprintsplit.storage.library import AnalysisMode, Athlete
from sprintsplit.video.errors import VideoError


class ImportDialog(QDialog):
    """Slow motion and trimming of the chosen videos for `athlete` and `mode`. Cancelling touches no file."""

    def __init__(
        self, paths: Sequence[Path], athlete: Athlete | None, mode: AnalysisMode, parent: QWidget
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{MODE_NAMES[mode]} · {NO_ATHLETE if athlete is None else athlete.name}")
        self.resize(640, 420)
        candidates = [inspect_video(p) for p in paths]
        self.paths = [c.path for c in candidates if c.usable]

        videos = QListWidget()
        self.videos = videos
        self.frame_ranges: dict[Path, tuple[int, int]] = {}
        """Videos trimmed to a part: of these a shorter copy is imported, the files stay as they are."""
        self._candidates = candidates
        for _ in candidates:
            QListWidgetItem("", videos)
        videos.setWordWrap(True)

        self.slow_motion = QDoubleSpinBox()
        self.slow_motion.setRange(1, 32)
        self.slow_motion.setSuffix(tr(" × langsamer", " × slower"))
        self.slow_motion.setSpecialValueText(tr("keine (Echtzeit)", "none (real time)"))  # at 1
        self.slow_motion.setToolTip(
            tr(
                "4 für 120 fps, gespeichert als 30-fps-Datei",
                "4 for 120 fps saved as a 30 fps file",
            )
        )
        self.slow_motion.setEnabled(False)
        self.find_slow_motion = QCheckBox(tr("automatisch erkennen", "detect automatically"))
        self.find_slow_motion.setChecked(True)
        self.find_slow_motion.setToolTip(
            tr(
                "Nur ausschalten, wenn die Analyse die Zeitlupe nicht erkennt",
                "Switch off only if the analysis does not recognise the slow motion",
            )
        )

        def describe() -> None:
            factor = self.slow_motion_factor()
            for row, c in enumerate(candidates):
                title = c.path.name + (f"  ({c.summary})" if c.summary else "")
                notes = [f"⚠ {h}" for h in c.hints(factor)]
                if frame_range := self.frame_ranges.get(c.path):
                    first, end = frame_range
                    notes.append(
                        tr(
                            f"✂ Gekürzt auf Bild {first + 1} bis {end}",
                            f"✂ Trimmed to frames {first + 1} to {end}",
                        )
                    )
                videos.item(row).setText("\n".join([title, *notes]))
                videos.item(row).setToolTip(explain(c.hints(factor)))

        describe()
        self.slow_motion.valueChanged.connect(lambda _: describe())
        self.find_slow_motion.toggled.connect(self.slow_motion.setDisabled)
        self.find_slow_motion.toggled.connect(lambda _: describe())
        self._describe = describe
        self.trim_button = QPushButton(tr("Zu&schneiden …", "&Trim…"))
        self.trim_button.setToolTip(
            tr(
                "Nur einen Teil importieren; das Original bleibt unverändert",
                "Import only a part; the original stays unchanged",
            )
        )
        self.trim_button.clicked.connect(self._trim)
        videos.currentRowChanged.connect(self._update_trim_button)
        videos.itemDoubleClicked.connect(self._trim)

        form = QFormLayout()
        slowed = QHBoxLayout()
        slowed.addWidget(self.find_slow_motion)
        slowed.addWidget(self.slow_motion, 1)
        form.addRow(tr("Zeitlupe", "Slow motion"), slowed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(12)
        layout.addWidget(videos)
        layout.addWidget(self.trim_button)
        layout.addLayout(form)
        buttons = dialog_buttons(self, tr("Hinzufügen", "Add"))
        buttons.buttons()[0].setEnabled(bool(self.paths))
        layout.addWidget(buttons)
        usable = next((row for row, c in enumerate(candidates) if c.usable), -1)
        videos.setCurrentRow(usable)
        self._update_trim_button()

    def _update_trim_button(self) -> None:
        row = self.videos.currentRow()
        self.trim_button.setEnabled(row >= 0 and self._candidates[row].usable)

    def _trim(self) -> None:
        row = self.videos.currentRow()
        if row < 0 or not self._candidates[row].usable:
            return
        path = self._candidates[row].path
        try:
            dialog = TrimDialog(path, self.frame_ranges.get(path), self.slow_motion_factor() or 1, self)
        except VideoError as e:
            QMessageBox.warning(self, tr("Zuschneiden", "Trim"), report(e, f"Trimming {path}").message)
            return
        if dialog.exec() == QDialog.DialogCode.Accepted:
            if frame_range := dialog.frame_range():
                self.frame_ranges[path] = frame_range
            else:
                self.frame_ranges.pop(path, None)
            self._describe()
        dialog.deleteLater()

    def slow_motion_factor(self) -> float | None:
        """`None` to have the analysis find it."""
        return None if self.find_slow_motion.isChecked() else self.slow_motion.value()


class SettingsDialog(QDialog):
    def __init__(self, settings: AppSettings, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Einstellungen", "Settings"))
        self.resize(560, 200)
        self._settings = settings
        self.data_dir = QLineEdit(settings.custom_data_dir)
        self.data_dir.setPlaceholderText(tr("Standardordner", "Default folder"))
        browse = QPushButton(tr("Wählen …", "Choose…"))
        browse.clicked.connect(self._browse)
        folder = QHBoxLayout()
        folder.setSpacing(8)
        folder.addWidget(self.data_dir)
        folder.addWidget(browse)
        self.provider = QComboBox()
        self.provider.addItems(available_providers())
        self.provider.setCurrentIndex(max(0, self.provider.findText(settings.provider)))
        self.threads = QSpinBox()
        self.threads.setRange(0, 256)
        self.threads.setSpecialValueText(tr("Alle", "All"))
        self.threads.setValue(settings.threads)
        self.lane_width = lane_width_box(settings.lane_width)
        self.lane_width.setToolTip(
            tr(
                "Von Linienmitte zu Linienmitte; gilt für neue Berechnungen",
                "From line centre to line centre; applies to new calculations",
            )
        )
        self.language = QComboBox()
        for offered, name in LANGUAGE_NAMES.items():
            self.language.addItem(name, offered)
        self.language.setCurrentIndex(self.language.findData(settings.language or language()))
        form = QFormLayout()
        # In both languages, for whoever cannot read the current one.
        form.addRow(tr("&Sprache / Language", "&Language / Sprache"), self.language)
        form.addRow(tr("Ablageort", "Storage folder"), folder)
        hint = QLabel(
            tr(
                "Gilt ab dem nächsten Start; Daten werden nicht verschoben.",
                "Applies from the next start; data is not moved.",
            )
        )
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        form.addRow("", hint)
        form.addRow(tr("&Rechenwerk", "&Processor"), self.provider)
        form.addRow(tr("CPU-&Threads", "CPU &threads"), self.threads)
        form.addRow(tr("&Bahnbreite", "Lane &width"), self.lane_width)
        fill_with_form(self, form, tr("Speichern", "Save"))

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("Ablageort wählen", "Choose the storage folder"))
        if folder:
            self.data_dir.setText(folder)

    def accept(self) -> None:
        folder = self.data_dir.text().strip()
        if folder and not (Path(folder).is_absolute() and Path(folder).is_dir()):
            QMessageBox.warning(
                self,
                tr("Einstellungen", "Settings"),
                tr(
                    "Bitte einen vorhandenen Ordner angeben.",
                    "Please enter an existing folder.",
                ),
            )
            return
        self._settings.language = Language(self.language.currentData())
        self._settings.custom_data_dir = folder
        self._settings.provider = self.provider.currentText()
        self._settings.threads = self.threads.value()
        self._settings.lane_width = self.lane_width.value()
        super().accept()
