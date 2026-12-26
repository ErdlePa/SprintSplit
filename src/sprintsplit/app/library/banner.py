"""The head of a session: name and day on the colours of the logo, a sprinter and the best figures."""

from collections.abc import Sequence

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QPainter, QPainterPath, QPaintEvent
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from sprintsplit.app.library.figures import logo_fill, paint_figure
from sprintsplit.app.support import style
from sprintsplit.app.support.icons import set_icon
from sprintsplit.core.language import tr
from sprintsplit.storage.library import AnalysisMode

HEIGHT = 178
_FIGURES = 3
_SPRINTER = 188
_RIGHT = 44
"""Kept free right of the sprinter, for the button."""


def paint_banner(painter: QPainter, rect: QRectF, mode: AnalysisMode, sprinter: float, right: float) -> None:
    """The colours of the logo with a sprinter of this height, `right` pixels from the edge."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    outline = QPainterPath()
    outline.addRoundedRect(rect, 20, 20)
    painter.fillPath(outline, logo_fill(rect))
    painter.setClipPath(outline)
    # The ground of the picture lies just above the lower edge, the head just below the upper one.
    left, top = rect.right() - right - sprinter, rect.bottom() - 0.94 * sprinter
    paint_figure(painter, QRectF(left, top, sprinter, sprinter), mode)
    painter.restore()


class SessionBanner(QFrame):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("banner")
        self.setFixedHeight(HEIGHT)
        self.mode = AnalysisMode.TOP_SPEED
        """Which sprinter runs through the picture."""
        self.title, self.subtitle = QLabel(), QLabel()
        self.title.setObjectName("bannerTitle")
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.subtitle.setObjectName("bannerText")
        self.start_button = QPushButton(tr("Session anlegen", "Create session"))
        self.start_button.setObjectName("start")
        self.more_button = QPushButton()
        self.more_button.setObjectName("round")
        self.more_button.setAccessibleName(
            tr("Session bearbeiten oder löschen", "Edit or delete the session")
        )
        self.more_button.setToolTip(tr("Bearbeiten, löschen", "Edit, delete"))
        set_icon(self.more_button, "more", style.ON_NAVY)

        self._figures = [(QLabel(), QLabel()) for _ in range(_FIGURES)]
        figures = QHBoxLayout()
        figures.setSpacing(28)
        for value, caption in self._figures:
            value.setObjectName("figure")
            caption.setObjectName("figureCaption")
            column = QVBoxLayout()
            column.setSpacing(0)
            column.addWidget(value)
            column.addWidget(caption)
            figures.addLayout(column)
        figures.addStretch()
        text = QVBoxLayout()
        text.setSpacing(0)
        text.addStretch()
        text.addWidget(self.title)
        text.addWidget(self.subtitle)
        text.addSpacing(18)
        text.addLayout(figures)
        text.addWidget(self.start_button, 0, Qt.AlignmentFlag.AlignLeft)
        text.addStretch()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(22, 10, 14, 12)
        layout.addLayout(text, 1)
        layout.addSpacing(_SPRINTER - 60)
        layout.addWidget(self.more_button, 0, Qt.AlignmentFlag.AlignTop)

    def set_figures(self, figures: Sequence[tuple[str, str]]) -> None:
        """Formatted values, each with its caption; at most three."""
        for number, (value, caption) in enumerate(self._figures):
            text, name = figures[number] if number < len(figures) else ("", "")
            number_text, _, unit = text.partition("\N{NARROW NO-BREAK SPACE}")
            value.setText(f"{number_text}<span style='font-size: 14px'> {unit}</span>" if unit else text)
            caption.setText(name)
            for label in (value, caption):
                label.setVisible(bool(text))

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        paint_banner(painter, QRectF(self.rect()), self.mode, _SPRINTER, _RIGHT)
        painter.end()
