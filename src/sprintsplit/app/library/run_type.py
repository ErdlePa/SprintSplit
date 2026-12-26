"""The question "Blockstart or VMax?": two big fields, each with a sprinter drawn like the one of the logo."""

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPaintEvent, QPen
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from sprintsplit.app.library.figures import logo_fill, paint_figure
from sprintsplit.app.support import style
from sprintsplit.app.support.texts import CHOOSABLE_MODES, MODE_NAMES
from sprintsplit.core.language import tr
from sprintsplit.storage.library import AnalysisMode

_RADIUS = 24


class RunTypeButton(QPushButton):
    """A big field: the figure above, the name below."""

    def __init__(self, mode: AnalysisMode, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.mode = mode
        self.setAccessibleName(str(MODE_NAMES[mode]))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(QSize(300, 340))

    def paintEvent(self, event: QPaintEvent) -> None:
        active = self.underMouse() or self.hasFocus()
        rect = QRectF(self.rect()).adjusted(2, 2, -2, -2)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        outline = QPainterPath()
        outline.addRoundedRect(rect, _RADIUS, _RADIUS)
        painter.fillPath(outline, QColor(style.ACCENT_SOFT if active else style.SURFACE))
        stage = QRectF(rect.x(), rect.y(), rect.width(), 270)
        painter.setClipPath(outline)
        painter.fillRect(stage, logo_fill(stage))
        if self.isDown():
            painter.fillRect(stage, QColor(0, 0, 0, 50))
        side = 292
        paint_figure(painter, QRectF(stage.center().x() - side / 2, stage.y() - 6, side, side), self.mode)
        painter.setClipping(False)

        title = QFont(style.TEXT_FONT)
        title.setPixelSize(24)
        title.setWeight(QFont.Weight.Bold)
        painter.setFont(title)
        painter.setPen(QColor(style.TEXT))
        below = QRectF(rect.x(), stage.bottom(), rect.width(), rect.bottom() - stage.bottom())
        painter.drawText(below, Qt.AlignmentFlag.AlignCenter, str(MODE_NAMES[self.mode]))
        painter.setPen(QPen(QColor(style.ACCENT), 3) if active else Qt.PenStyle.NoPen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect, _RADIUS, _RADIUS)


class RunTypeDialog(QDialog):
    """One click on a field answers; Esc or "Abbrechen" does not."""

    def __init__(self, title: str, athlete: str | None, parent: QWidget) -> None:
        """`athlete`: whose run it is; `None` if that is said later."""
        super().__init__(parent)
        self.setWindowTitle(title)
        self.mode: AnalysisMode | None = None
        subtitle = QLabel(
            tr(f"{title}, Athlet später zuordnen", f"{title}, assign the athlete later")
            if athlete is None
            else tr(f"{title} für {athlete}", f"{title} for {athlete}")
        )
        subtitle.setTextFormat(Qt.TextFormat.PlainText)
        subtitle.setObjectName("subheading")
        fields = QHBoxLayout()
        fields.setSpacing(20)
        self.buttons = {mode: RunTypeButton(mode) for mode in CHOOSABLE_MODES}
        for mode, button in self.buttons.items():
            button.setAutoDefault(False)  # no answer is preselected
            button.clicked.connect(lambda _=False, m=mode: self._choose(m))
            fields.addWidget(button)
        cancel = QPushButton(tr("Abbrechen", "Cancel"))
        cancel.setObjectName("ghost")
        cancel.setAutoDefault(False)
        cancel.clicked.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 22, 28, 18)
        layout.setSpacing(0)
        layout.addWidget(style.page_title(tr("Was wird gelaufen?", "What kind of run is it?"), "heading"))
        layout.addWidget(subtitle)
        layout.addSpacing(18)
        layout.addLayout(fields)
        layout.addSpacing(14)
        layout.addWidget(cancel, 0, Qt.AlignmentFlag.AlignRight)
        self.setFocus()

    def _choose(self, mode: AnalysisMode) -> None:
        self.mode = mode
        self.accept()
