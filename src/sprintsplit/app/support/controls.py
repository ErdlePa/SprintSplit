"""Controls Qt has no counterpart for."""

from PySide6.QtCore import QEasingCurve, QRectF, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QResizeEvent
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QPushButton, QWidget

from sprintsplit.app.support import style
from sprintsplit.app.support.icons import set_icon

_SLIDE_MS = 180


class SegmentedControl(QWidget):
    """One of a few choices side by side; the white thumb slides to the chosen one."""

    changed = Signal()
    """Also when the chosen one is clicked again."""

    def __init__(
        self,
        choices: tuple[tuple[str, str | None], ...],
        icons: tuple[str, ...] = (),
        parent: QWidget | None = None,
    ) -> None:
        """`choices`: text and value; the first is chosen. With `icons` it is the bigger one that switches
        between the pages of the window."""
        super().__init__(parent)
        self._big = bool(icons)
        self._thumb = QRectF()
        self._slide = QVariantAnimation(self)
        self._slide.setDuration(_SLIDE_MS)
        self._slide.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._slide.valueChanged.connect(self._move_thumb)
        self._values = [value for _, value in choices]
        self._group = QButtonGroup(self)
        row = QHBoxLayout(self)
        inset = 4 if self._big else 3
        row.setContentsMargins(inset, inset, inset, inset)
        row.setSpacing(0)
        for number, (text, _) in enumerate(choices):
            button = QPushButton(f" {text}" if self._big else text)
            button.setAccessibleName(text)
            button.setObjectName("tab" if self._big else "segment")
            if self._big:
                set_icon(button, icons[number], style.TEXT_MUTED, 20, checked=style.ACCENT_TEXT)
            button.setCheckable(True)
            button.setChecked(number == 0)
            button.setAutoDefault(False)
            self._group.addButton(button, number)
            row.addWidget(button)
        self._group.idClicked.connect(self._chosen)

    def buttons(self) -> list[QPushButton]:
        return [b for b in self._group.buttons() if isinstance(b, QPushButton)]

    def number(self) -> int:
        return self._group.checkedId()

    def value(self) -> str | None:
        return self._values[self.number()]

    def choose(self, number: int) -> None:
        """Without the signal."""
        self.buttons()[number].setChecked(True)
        self._follow()

    def _chosen(self) -> None:
        self._follow()
        self.changed.emit()

    def _follow(self) -> None:
        """Slides the thumb to the chosen button."""
        if self._thumb.isNull():  # not shown yet
            return
        self._slide.stop()
        self._slide.setStartValue(self._thumb)
        self._slide.setEndValue(QRectF(self.buttons()[self.number()].geometry()))
        self._slide.start()

    def _move_thumb(self, place: QRectF) -> None:
        self._thumb = place
        self.update()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._slide.stop()
        self._thumb = QRectF()  # the layout places the buttons only now

    def paintEvent(self, event: QPaintEvent) -> None:
        if self._thumb.isNull():
            self._thumb = QRectF(self.buttons()[self.number()].geometry())
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        radius = self.height() / 2 if self._big else 10
        inner = self._thumb.height() / 2 if self._big else 8
        painter.setBrush(QColor(style.SURFACE if self._big else style.CONTROL))
        painter.drawRoundedRect(self.rect(), radius, radius)
        if not self._big:
            painter.setBrush(QColor(30, 20, 66, 22))  # the shadow of the thumb
            painter.drawRoundedRect(self._thumb.translated(0, 1), inner, inner)
        painter.setBrush(QColor(style.ACCENT_SOFT if self._big else style.SURFACE))
        painter.drawRoundedRect(self._thumb, inner, inner)
        painter.end()
