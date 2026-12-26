"""Choosing the language of the app: Qt's own texts and formats follow, and the first start asks."""

import logging

from PySide6.QtCore import QCoreApplication, QLibraryInfo, QLocale, Qt, QTranslator
from PySide6.QtWidgets import QDialog, QHBoxLayout, QPushButton, QVBoxLayout

from sprintsplit.app.support.style import page_title
from sprintsplit.core.language import Language, language, set_language

logger = logging.getLogger("sprintsplit.ui")

LANGUAGE_NAMES = {Language.GERMAN: "Deutsch", Language.ENGLISH: "English"}
"""Each in its own language."""
_LOCALES = {
    Language.GERMAN: QLocale(QLocale.Language.German, QLocale.Country.Germany),
    Language.ENGLISH: QLocale(QLocale.Language.English, QLocale.Country.UnitedKingdom),
}
_TRANSLATOR = "qtTexts"


def current_locale() -> QLocale:
    """For days and months in words."""
    return _LOCALES[language()]


def use_language(app: QCoreApplication, chosen: Language) -> None:
    """For all widgets created from now on, whatever the system language is. Call after logging is set up."""
    set_language(chosen)
    QLocale.setDefault(_LOCALES[chosen])
    if (earlier := app.findChild(QTranslator, _TRANSLATOR)) is not None:
        app.removeTranslator(earlier)
        earlier.setParent(None)
    if chosen is Language.ENGLISH:
        return  # what Qt speaks by itself
    qt_texts = QTranslator(app)
    qt_texts.setObjectName(_TRANSLATOR)
    if qt_texts.load(f"qtbase_{chosen}", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
        app.installTranslator(qt_texts)
    else:
        logger.warning("Qt's texts are missing in %s", chosen)


class LanguageDialog(QDialog):
    """The first question at the first start, in both languages. Closing it leaves `chosen` `None`."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("SprintSplit")
        self.chosen: Language | None = None
        self.buttons: dict[Language, QPushButton] = {}
        row = QHBoxLayout()
        row.setSpacing(12)
        system = QLocale.system().language()
        for offered, name in LANGUAGE_NAMES.items():
            button = QPushButton(name)
            button.setObjectName("primary")
            button.setMinimumWidth(160)
            button.clicked.connect(lambda _=False, c=offered: self._choose(c))
            row.addWidget(button)
            self.buttons[offered] = button
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(20)
        layout.addWidget(page_title("Sprache / Language", "heading"), 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addLayout(row)
        german = system is QLocale.Language.German
        self.buttons[Language.GERMAN if german else Language.ENGLISH].setDefault(True)

    def _choose(self, chosen: Language) -> None:
        self.chosen = chosen
        self.accept()
