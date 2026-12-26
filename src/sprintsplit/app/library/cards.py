"""The overviews: sessions and athletes as cards over the whole width; a click opens one."""

from collections.abc import Sequence
from dataclasses import dataclass

from PySide6.QtCore import (
    QModelIndex,
    QPersistentModelIndex,
    QPoint,
    QRect,
    QRectF,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import QColor, QFont, QFontMetrics, QKeyEvent, QMouseEvent, QPainter, QPixmap, QResizeEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QListView,
    QListWidget,
    QListWidgetItem,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QWidget,
)

from sprintsplit.app.library.banner import paint_banner
from sprintsplit.app.support import style
from sprintsplit.app.support.icons import pixmap
from sprintsplit.storage.library import AnalysisMode

_ID, _CARD = Qt.ItemDataRole.UserRole, Qt.ItemDataRole.UserRole + 1
_GAP = 14
"""Between the cards. Half of it lies on either side of a card, inside its item."""
MARGINS = (24 - _GAP // 2, 8, 1, 0)
"""Of a page with a grid, so that the cards line up with the pages without; the scroll bar has 16 pixels."""
_SCROLL_BAR = 16
_SHOWN = 5
"""Athletes pictured on a session; the others are counted."""


@dataclass(frozen=True)
class SessionCard:
    title: str
    day: str
    """The date in words."""
    sheet: tuple[str, str] | None
    """Month and day; `None` for the analyses without session."""
    count: str
    """How many recordings, in words."""
    speed: str
    """The best top speed, formatted; empty without."""
    mode: AnalysisMode
    athletes: tuple[QPixmap, ...]


@dataclass(frozen=True)
class AthleteCard:
    name: str
    line: str
    speed: str
    picture: QPixmap


def _font(pixels: int, weight: QFont.Weight = QFont.Weight.Normal, family: str = style.TEXT_FONT) -> QFont:
    font = QFont(family)
    font.setPixelSize(pixels)
    font.setWeight(weight)
    return font


def _text(
    painter: QPainter,
    rect: QRectF,
    text: str,
    font: QFont,
    color: str,
    align: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignLeft,
) -> None:
    painter.setFont(font)
    painter.setPen(QColor(color))
    shown = QFontMetrics(font).elidedText(text, Qt.TextElideMode.ElideRight, int(rect.width()))
    painter.drawText(rect, align | Qt.AlignmentFlag.AlignVCenter, shown)


def _measurement(painter: QPainter, right: float, baseline: float, text: str, size: int, color: str) -> None:
    """The number big, its unit small, ending at `right`."""
    number, _, unit = text.partition("\N{NARROW NO-BREAK SPACE}")
    small = _font(round(size * 0.56), QFont.Weight.DemiBold)
    big = _font(size, QFont.Weight.Bold, style.TITLE_FONT)
    painter.setPen(QColor(color))
    painter.setFont(small)
    left = right - QFontMetrics(small).horizontalAdvance(unit)
    painter.drawText(round(left), round(baseline), unit)
    painter.setFont(big)
    painter.drawText(round(left - 4 - QFontMetrics(big).horizontalAdvance(number)), round(baseline), number)


def _place(item: QRect) -> QRect:
    """The card in the rectangle of its item."""
    return item.adjusted(_GAP // 2, 4, -_GAP // 2, 4 - _GAP)


class _CardDelegate(QStyledItemDelegate):
    def __init__(self, grid: "CardGrid") -> None:
        super().__init__(grid)
        self._grid = grid

    def _begin(self, painter: QPainter, option: QStyleOptionViewItem) -> QRectF:
        """The white card with its shadow, stronger under the pointer; returns its place."""
        card = QRectF(_place(option.rect))
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        focused = self._grid.by_key and bool(option.state & QStyle.StateFlag.State_HasFocus)
        if hovered:
            card.translate(0, -2)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        painter.setPen(Qt.PenStyle.NoPen)
        for spread in range(5 if hovered else 2):
            painter.setBrush(QColor(30, 20, 66, 7))
            painter.drawRoundedRect(card.adjusted(-spread, 1, spread, 1 + spread * 1.6), 20, 20)
        if focused:
            painter.setBrush(QColor(style.ACCENT_ON_DARK))
            painter.drawRoundedRect(card.adjusted(-2, -2, 2, 2), 22, 22)
        painter.setBrush(QColor(style.SURFACE))
        painter.drawRoundedRect(card, 20, 20)
        return card


class SessionCardDelegate(_CardDelegate):
    """The newest session as a wide picture, the others below it as cards."""

    def paint(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> None:
        data = index.data(_CARD)
        assert isinstance(data, SessionCard)
        painter.save()
        card = self._begin(painter, option)
        if index.row() == 0:
            self._paint_newest(painter, card, data)
        else:
            self._paint_other(painter, card, data)
        painter.restore()

    def _paint_newest(self, painter: QPainter, card: QRectF, data: SessionCard) -> None:
        paint_banner(painter, card, data.mode, 210, 40)
        inside = card.adjusted(26, 20, -270, -20)
        faint = "#d9cde9"
        _text(
            painter, QRectF(inside.x(), inside.y(), inside.width(), 38), data.title, _bold(32), style.ON_NAVY
        )
        _text(painter, QRectF(inside.x(), inside.y() + 40, inside.width(), 22), data.day, _font(16), faint)
        bottom = inside.bottom()
        left = self._paint_athletes(painter, inside.x(), bottom - 44, 44, data.athletes, style.PURPLE)
        left += 18 if data.athletes else 0
        _text(painter, QRectF(left, bottom - 42, 160, 20), data.count, _bold(15), style.ON_NAVY)
        if data.speed:
            speed = f"VMax {data.speed}"
            _text(painter, QRectF(left, bottom - 22, 160, 20), speed, _font(14), faint)

    def _paint_other(self, painter: QPainter, card: QRectF, data: SessionCard) -> None:
        sheet = QRectF(card.x() + 16, card.y() + 16, 48, 48)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(style.ACCENT_SOFT))
        painter.drawRoundedRect(sheet, 13, 13)
        if data.sheet is None:
            ratio = painter.device().devicePixelRatio()
            painter.drawPixmap(
                sheet.topLeft() + QPoint(11, 11), pixmap("analyses", style.ACCENT_TEXT, 26, ratio)
            )
        else:
            month, day = data.sheet
            centre = Qt.AlignmentFlag.AlignHCenter
            _text(painter, sheet.adjusted(0, 6, 0, -28), month, _bold(12), style.ACCENT_TEXT, centre)
            big = _font(23, QFont.Weight.Bold, style.TITLE_FONT)
            _text(painter, sheet.adjusted(0, 18, 0, -3), day, big, style.TEXT, centre)
        text = QRectF(sheet.right() + 14, card.y() + 17, card.right() - sheet.right() - 28, 24)
        _text(painter, text, data.title, _bold(17), style.TEXT)
        _text(painter, text.translated(0, 23), data.day, _font(13), style.TEXT_MUTED)
        bottom = card.bottom() - 16
        left = self._paint_athletes(painter, card.x() + 16, bottom - 34, 34, data.athletes, style.SURFACE)
        if data.speed:
            _measurement(painter, card.right() - 18, bottom - 7, data.speed, 24, style.TEXT)
        else:
            place = QRectF(left + 8, bottom - 34, card.right() - 18 - left - 8, 34)
            _text(painter, place, data.count, _font(13), style.TEXT_MUTED, Qt.AlignmentFlag.AlignRight)

    @staticmethod
    def _paint_athletes(
        painter: QPainter, left: float, top: float, side: int, pictures: tuple[QPixmap, ...], rim: str
    ) -> float:
        """Round pictures, each overlapping the one before; returns where they end."""
        step = side * 0.8
        extra = len(pictures) - _SHOWN
        for number, picture in enumerate(pictures[:_SHOWN]):
            place = QRectF(left + number * step, top, side, side)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(rim))
            painter.drawEllipse(place.adjusted(-2, -2, 2, 2))
            painter.drawPixmap(place, picture, QRectF(picture.rect()))
        end = left + (min(len(pictures), _SHOWN) - 1) * step + side if pictures else left
        if extra > 0:
            color = style.TEXT_MUTED if rim == style.SURFACE else style.ON_NAVY
            _text(painter, QRectF(end + 6, top, 30, side), f"+{extra}", _bold(13), color)
            end += 30
        return end


class AthleteCardDelegate(_CardDelegate):
    def paint(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> None:
        data = index.data(_CARD)
        assert isinstance(data, AthleteCard)
        painter.save()
        card = self._begin(painter, option)
        side = 88
        picture = QRectF(card.center().x() - side / 2, card.y() + 20, side, side)
        painter.drawPixmap(picture, data.picture, QRectF(data.picture.rect()))
        centre = Qt.AlignmentFlag.AlignHCenter
        line = QRectF(card.x() + 12, picture.bottom() + 12, card.width() - 24, 22)
        _text(painter, line, data.name, _bold(17), style.TEXT, centre)
        _text(painter, line.translated(0, 22), data.line, _font(13), style.TEXT_MUTED, centre)
        if data.speed:
            pill = QRectF(card.center().x() - 62, card.bottom() - 48, 124, 32)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(style.ACCENT_SOFT))
            painter.drawRoundedRect(pill, 16, 16)
            _text(painter, pill, f"VMax {data.speed}", _bold(14), style.ACCENT_TEXT, centre)
        painter.restore()


def _bold(pixels: int) -> QFont:
    return _font(pixels, QFont.Weight.Bold)


class CardGrid(QListWidget):
    """Cards side by side, as wide as it takes to fill the rows."""

    opened = Signal(str)

    def __init__(self, least: QSize, first: int | None = None, parent: QWidget | None = None) -> None:
        """`least`: width a card needs at least, and its height. `first`: the first card fills a row of this
        height."""
        super().__init__(parent)
        self._least, self._first = least, first
        self.by_key = False
        """The chosen card is marked while the keyboard is used, not after a click."""
        self.setObjectName("cards")
        self.setItemDelegate(AthleteCardDelegate(self) if first is None else SessionCardDelegate(self))
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setMovement(QListView.Movement.Static)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.itemClicked.connect(self._open)

    def _open(self, item: QListWidgetItem) -> None:
        self.opened.emit(str(item.data(_ID)))

    def fill(self, cards: Sequence[tuple[str, str, SessionCard | AthleteCard]]) -> None:
        """Id, name for screen readers and what is drawn. Keeps the place in the list."""
        current = self.currentItem()
        chosen = None if current is None else current.data(_ID)
        scrolled = self.verticalScrollBar().value()
        self.clear()
        for card_id, name, card in cards:
            item = QListWidgetItem(name, self)
            item.setData(_ID, card_id)
            item.setData(_CARD, card)
            if card_id == chosen:
                self.setCurrentItem(item)
        self._fit()
        self.doItemsLayout()  # now: without it there is nothing to scroll yet
        self.verticalScrollBar().setValue(scrolled)

    def _fit(self) -> None:
        width = max(self.width() - _SCROLL_BAR, self._least.width())  # the scroll bar comes and goes
        columns = max(1, width // self._least.width())
        for row in range(self.count()):
            wide = row == 0 and self._first is not None
            size = QSize(
                width // columns * columns if wide else width // columns,
                self._first if wide and self._first is not None else self._least.height(),
            )
            self.item(row).setSizeHint(size)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Return opens the chosen card; `itemActivated` would want Command+O on a Mac."""
        self.by_key = True
        item = self.currentItem()
        if item is not None and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self._open(item)
        else:
            super().keyPressEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.by_key = False
        super().mousePressEvent(event)

    def resizeEvent(self, event: QResizeEvent) -> None:
        self._fit()
        super().resizeEvent(event)

    def place_of(self, card_id: str, ancestor: QWidget) -> QRect | None:
        """Where a card lies in `ancestor`; `None` if it is not there or out of sight."""
        for row in range(self.count()):
            if self.item(row).data(_ID) == card_id:
                place = _place(self.visualItemRect(self.item(row)))
                if not self.viewport().rect().intersects(place):
                    return None
                return QRect(self.viewport().mapTo(ancestor, place.topLeft()), place.size())
        return None
