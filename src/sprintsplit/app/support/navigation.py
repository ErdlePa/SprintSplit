"""Moving between pages: one level at a time, with the page that comes growing out of what was clicked."""

from PySide6.QtCore import QEasingCurve, QRect, QRectF, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPainterPath, QPaintEvent, QPixmap, QShortcut
from PySide6.QtWidgets import QApplication, QStackedWidget, QVBoxLayout, QWidget

from sprintsplit.app.support import style

_SLIDE_MS, _ZOOM_MS = 260, 340
_SLIDE = 0.22
"""How far pages move when they slide, as a share of the width."""


class _Film(QWidget):
    """Lies over the pages while one gives way to the other. The new page below it works already, but after
    a click that opened it the film keeps the mouse for as long as a double click may take."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._before, self._after = QPixmap(), QPixmap()
        self._card: QRectF | None = None
        self._forward = True
        self._time = QVariantAnimation(self)
        self._time.setStartValue(0.0)
        self._time.setEndValue(1.0)
        self._time.valueChanged.connect(lambda _: self.update())
        self._time.finished.connect(self._played)
        self._guard = QTimer(self)
        self._guard.setSingleShot(True)
        self._guard.timeout.connect(self._played)
        self.hide()

    def run(
        self, before: QPixmap, after: QPixmap, forward: bool, card: QRectF | None, by_click: bool
    ) -> None:
        self._before, self._after, self._forward, self._card = before, after, forward, card
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, not by_click)
        if by_click:
            self._guard.start(QApplication.doubleClickInterval())
        self._time.stop()
        self._time.setDuration(_SLIDE_MS if card is None else _ZOOM_MS)
        curve = QEasingCurve.Type.OutCubic if card is None else QEasingCurve.Type.InOutCubic
        self._time.setEasingCurve(curve)
        self._time.start()
        self.show()
        self.raise_()

    def _played(self) -> None:
        """The pictures or the time for a second click are over: goes when both are."""
        if self._time.state() is QVariantAnimation.State.Running or self._guard.isActive():
            self.update()  # nothing more to paint, the page shows through
        else:
            self.stop()

    def stop(self) -> None:
        self._guard.stop()
        self._time.stop()
        self.hide()
        self._before, self._after = QPixmap(), QPixmap()

    def paintEvent(self, event: QPaintEvent) -> None:
        if self._time.state() is not QVariantAnimation.State.Running:
            return
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor(style.GROUND))
        done = float(self._time.currentValue() or 0.0)
        if self._card is None:
            self._paint_slide(painter, done)
        else:
            self._paint_zoom(painter, self._card, done if self._forward else 1 - done)
        painter.end()

    def _paint_slide(self, painter: QPainter, done: float) -> None:
        way = self.width() * _SLIDE * (1 if self._forward else -1)
        painter.setOpacity(max(0.0, 1 - 2 * done))
        painter.drawPixmap(round(-way * done), 0, self._before)
        painter.setOpacity(done)
        painter.drawPixmap(round(way * (1 - done)), 0, self._after)

    def _paint_zoom(self, painter: QPainter, card: QRectF, grown: float) -> None:
        """The opened page grows from its card (`grown` 0) to the whole area (1) over the overview."""
        overview, page = (self._before, self._after) if self._forward else (self._after, self._before)
        painter.setOpacity(1 - grown)
        painter.drawPixmap(0, 0, overview)
        full = QRectF(self.rect())
        place = QRectF(
            card.x() + (full.x() - card.x()) * grown,
            card.y() + (full.y() - card.y()) * grown,
            card.width() + (full.width() - card.width()) * grown,
            card.height() + (full.height() - card.height()) * grown,
        )
        outline = QPainterPath()
        outline.addRoundedRect(place, 18 * (1 - grown), 18 * (1 - grown))
        painter.setClipPath(outline)
        painter.setOpacity(min(1.0, 5 * grown))
        scaled = QRectF(place.topLeft(), full.size() * (place.width() / full.width()))
        painter.fillRect(place, QColor(style.GROUND))
        painter.drawPixmap(scaled, page, QRectF(page.rect()))


class AnimatedStack(QStackedWidget):
    """Switches pages at once; only the picture of the switch takes its time."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._film = _Film(self)
        self.currentChanged.connect(lambda _: self._film.stop())

    def show_page(
        self, page: QWidget, forward: bool, card: QRect | None = None, by_click: bool = False
    ) -> None:
        """Slides forward (to the left) or back; with the place of a `card` (coordinates of the stack) the
        page grows out of it or, going back, shrinks into it. `by_click`: on the page that goes, so that a
        second click there must not reach the one that comes."""
        old = self.currentWidget()
        if old is page:
            return
        animated = old is not None and self.isVisible()
        before = old.grab() if old is not None and animated else QPixmap()
        self.setCurrentWidget(page)
        if animated:  # the stack of a tab in the background must not take the focus
            page.setFocus()  # before its picture is taken: else the focus rests on its first button
            self._film.setGeometry(self.rect())
            self._film.run(before, page.grab(), forward, None if card is None else QRectF(card), by_click)


class DrillPage(QWidget):
    """An overview; what is opened takes its place, and `home` (Esc) leads back."""

    moved = Signal()
    """The overview or a detail was opened."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.stack = AnimatedStack()
        self.overview, self.detail = QWidget(), QWidget()
        for page in (self.overview, self.detail):
            self.stack.addWidget(page)
        self.outer = QVBoxLayout(self)
        self.outer.setContentsMargins(0, 0, 0, 0)
        self.outer.setSpacing(0)
        self.outer.addWidget(self.stack, 1)
        for key in (QKeySequence(Qt.Key.Key_Escape), QKeySequence(QKeySequence.StandardKey.Back)):
            shortcut = QShortcut(key, self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(self.home)

    def is_open(self) -> bool:
        return self.stack.currentWidget() is self.detail

    def card_place(self) -> QRect | None:
        """Where the card of the opened page lies in the overview, in coordinates of the stack."""
        return None

    def take_focus(self) -> None:
        """To the cards or the rows (the focus proxies of the two pages), for the arrow keys."""
        if (page := self.stack.currentWidget()) is not None:
            page.setFocus()

    def open_detail(self) -> None:
        if not self.is_open():
            self.stack.show_page(self.detail, True, self.card_place(), by_click=True)
            self.moved.emit()

    def home(self) -> None:
        if self.is_open():
            self.stack.show_page(self.overview, False, self.card_place())
            self.moved.emit()
