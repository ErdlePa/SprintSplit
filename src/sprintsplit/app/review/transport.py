"""The buttons and the clock that play a `ReviewModel`: in the review and in the comparison."""

from collections.abc import Callable

from PySide6.QtCore import QElapsedTimer, QObject, QTimer
from PySide6.QtWidgets import QComboBox, QPushButton

from sprintsplit.app.review.model import ReviewModel
from sprintsplit.app.support import style
from sprintsplit.app.support.formatting import MeasurementFormatting
from sprintsplit.app.support.icons import set_icon
from sprintsplit.core.language import tr

SPEEDS = (1.0, 0.5, 0.25, 0.1)
_TICK_MS = 15


class Transport(QObject):
    """The widgets have no layout: each screen places them among its own."""

    def __init__(self, model: ReviewModel, parent: QObject) -> None:
        super().__init__(parent)
        self._model = model
        self.play = self._button(
            "play", tr("Wiedergabe starten oder anhalten", "Start or pause playback"), model.toggle_play
        )
        self.previous = self._button(
            "transport", tr("Ein Bild zurück", "One frame back"), lambda: model.step(-1)
        )
        set_icon(self.previous, "previous", style.TEXT)
        self.following = self._button(
            "transport", tr("Ein Bild vor", "One frame forward"), lambda: model.step(1)
        )
        set_icon(self.following, "next", style.TEXT)
        self.speed = QComboBox()
        self.speed.setAccessibleName(tr("Geschwindigkeit", "Speed"))
        for value in SPEEDS:
            self.speed.addItem(f"{MeasurementFormatting.compact(value, 2)} ×", value)
        self.speed.setCurrentIndex(self.speed.findData(model.speed))
        self.speed.currentIndexChanged.connect(lambda i: setattr(model, "speed", SPEEDS[i]))
        self._elapsed = QElapsedTimer()
        self._timer = QTimer(self)
        self._timer.timeout.connect(lambda: model.advance(self._elapsed.restart() / 1000))

    @staticmethod
    def _button(name: str, purpose: str, action: Callable[[], None]) -> QPushButton:
        button = QPushButton()
        button.setObjectName(name)
        button.setAccessibleName(purpose)
        button.clicked.connect(action)
        return button

    def refresh(self) -> None:
        """Starts or stops the clock as the model plays or not."""
        playing = self._model.playing
        if playing and not self._timer.isActive():
            self._elapsed.start()
            self._timer.start(_TICK_MS)
        elif not playing:
            self._timer.stop()
        set_icon(self.play, "pause" if playing else "play", style.ON_ACCENT)

    def stop(self) -> None:
        self._timer.stop()
        self._model.playing = False
