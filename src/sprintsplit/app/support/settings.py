"""The user's settings (`QSettings`)."""

import os
from pathlib import Path

from PySide6.QtCore import QSettings

from sprintsplit.core.lanes import STANDARD_LANE_WIDTH
from sprintsplit.core.language import LANGUAGE_SETTING, Language
from sprintsplit.storage.paths import DATA_DIR_VARIABLE, data_dir

DEVELOPER_VARIABLE = "SPRINTSPLIT_DEVELOPER"


def developer_mode() -> bool:
    """`$SPRINTSPLIT_DEVELOPER` is 1: also shows what only serves to check the analysis itself."""
    return os.environ.get(DEVELOPER_VARIABLE) == "1"


def stored_settings() -> QSettings:
    """The settings of this user; those from before the app was renamed are taken over once."""
    settings = QSettings("SprintSplit", "SprintSplit")
    if not settings.contains(LANGUAGE_SETTING):
        former = QSettings("TrackAnalysis", "TrackAnalysis")
        former.setFallbacksEnabled(False)  # else macOS adds the settings of the whole system
        for key in former.allKeys():
            settings.setValue(key, former.value(key))
    return settings


class AppSettings:
    """Typed access to the settings; tests pass an ini file in a temporary folder."""

    def __init__(self, settings: QSettings | None = None) -> None:
        self._settings = settings or QSettings()

    def _text(self, key: str) -> str:
        return str(self._settings.value(key, "") or "")

    def flag(self, key: str, default: bool) -> bool:
        return str(self._settings.value(key, default)).lower() == "true"

    def set_flag(self, key: str, value: bool) -> None:
        self._settings.setValue(key, value)

    @property
    def language(self) -> Language | None:
        """`None` until one was chosen."""
        text = self._text(LANGUAGE_SETTING)
        return Language(text) if text in set(Language) else None

    @language.setter
    def language(self, value: Language) -> None:
        self._settings.setValue(LANGUAGE_SETTING, value.value)

    @property
    def custom_data_dir(self) -> str:
        """The folder chosen by the user; empty for the platform's default."""
        return self._text("storage/dataDir")

    @custom_data_dir.setter
    def custom_data_dir(self, value: str) -> None:
        self._settings.setValue("storage/dataDir", value)

    def data_dir(self) -> Path:
        """`$SPRINTSPLIT_DATA_DIR`, otherwise the chosen folder, otherwise the default."""
        if self.custom_data_dir and not os.environ.get(DATA_DIR_VARIABLE):
            return Path(self.custom_data_dir)
        return data_dir()

    @property
    def lane_width(self) -> float:
        """Metres, for calibrating from the lane lines."""
        try:
            value = float(self._text("calibration/laneWidth"))
        except ValueError:
            return STANDARD_LANE_WIDTH
        return value if 0 < value < 10 else STANDARD_LANE_WIDTH

    @lane_width.setter
    def lane_width(self, value: float) -> None:
        self._settings.setValue("calibration/laneWidth", value)

    @property
    def provider(self) -> str:
        return self._text("processing/provider") or "cpu"

    @provider.setter
    def provider(self, value: str) -> None:
        self._settings.setValue("processing/provider", value)

    @property
    def threads(self) -> int:
        """CPU threads of the pose detection; 0 = all."""
        text = self._text("processing/threads")
        return int(text) if text.isdigit() else 0

    @threads.setter
    def threads(self, value: int) -> None:
        self._settings.setValue("processing/threads", value)
