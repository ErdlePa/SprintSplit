"""How a row of the analyses looks: figure and name, state as a coloured pill, big figures, one action."""

from collections.abc import Callable
from enum import IntEnum

from PySide6.QtCore import QEvent, QModelIndex, QPersistentModelIndex, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QHelpEvent, QIcon, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QToolTip,
)

from sprintsplit.app.library.figures import figure_pixmap, logo_fill
from sprintsplit.app.support import style
from sprintsplit.core.language import Text
from sprintsplit.storage.library import AnalysisMode

ROW_HEIGHT = 64
_ATHLETE = QSize(104, 106)
_RING = 64
"""Diameter of the ring around the chosen athlete."""
_FIGURE = 44
_TEXT_LEFT = 18 + _FIGURE + 14
_INSET = 10
"""Left of pills and figures, as much as the header leaves (`QHeaderView::section`)."""


class Column(IntEnum):
    VIDEO = 0
    STATUS = 1
    QUALITY = 2
    ACCURACY = 3
    CONTACT_TIME = 4
    TOP_SPEED = 5
    ACTION = 6


COLUMN_NAMES = {
    Column.VIDEO: Text("Aufnahme", "Recording"),
    Column.STATUS: Text("Status", "Status"),
    Column.QUALITY: Text("Qualität", "Quality"),
    Column.ACCURACY: Text("Genauigkeit", "Accuracy"),
    Column.CONTACT_TIME: Text("Kontaktzeit", "Contact time"),
    Column.TOP_SPEED: Text("VMax", "VMax"),
    Column.ACTION: Text("", ""),
}


class Role(IntEnum):
    ID = Qt.ItemDataRole.UserRole
    COLOR = Qt.ItemDataRole.UserRole + 1
    """Of a pill, or of the second line of the video."""
    MODE = Qt.ItemDataRole.UserRole + 2
    PROGRESS = Qt.ItemDataRole.UserRole + 3
    """0..1 while the analysis is computed."""


def _font(family: str, pixels: int, weight: QFont.Weight) -> QFont:
    font = QFont(family)
    font.setPixelSize(pixels)
    font.setWeight(weight)
    return font


class RowDelegate(QStyledItemDelegate):
    def __init__(self, table: QTableWidget, quality_help: Callable[[str], str]) -> None:
        """`quality_help`: the warnings of an analysis, read only when the pointer rests on its quality."""
        super().__init__(table)
        self._table = table
        self._quality_help = quality_help
        self._hovered = -1
        table.setMouseTracking(True)
        table.cellEntered.connect(lambda row, _: self._hover(row))
        table.viewportEntered.connect(lambda: self._hover(-1))

    def _hover(self, row: int) -> None:
        if row != self._hovered:
            self._hovered = row
            self._table.viewport().update()

    def paint(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> None:
        rect = option.rect
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = index.row() == self._hovered and self._table.viewport().underMouse()
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        fill = style.SELECTED_ROW if selected else style.SURFACE_HOVER if hovered else style.SURFACE
        painter.fillRect(rect, QColor(fill))
        column, text = Column(index.column()), str(index.data() or "")
        inset = _TEXT_LEFT if column is Column.VIDEO else 0  # the line starts below the text
        painter.fillRect(
            QRect(rect.x() + inset, rect.bottom(), rect.width() - inset, 1), QColor(style.LINE_STRONG)
        )
        if column is Column.VIDEO:
            self._paint_video(painter, rect, index, text)
        elif column in (Column.STATUS, Column.QUALITY):
            self._paint_pill(painter, rect, index, text)
        elif column is Column.ACTION:
            self._paint_action(painter, rect, text, hovered)
        else:
            self._paint_figure(painter, rect, text)
        painter.restore()

    def _paint_video(
        self, painter: QPainter, rect: QRect, index: QModelIndex | QPersistentModelIndex, text: str
    ) -> None:
        mode = AnalysisMode(index.data(Role.MODE))
        ratio = self._table.devicePixelRatioF()
        picture = figure_pixmap(mode, _FIGURE, ratio)
        painter.drawPixmap(rect.x() + 18, rect.center().y() - _FIGURE // 2 + 1, picture)
        title, _, subtitle = text.partition("\n")
        area = rect.adjusted(_TEXT_LEFT, 0, -8, 0)
        lines = (
            (title, _font(style.TEXT_FONT, 15, QFont.Weight.Bold), style.TEXT, 11),
            (subtitle, _font(style.TEXT_FONT, 13, QFont.Weight.Normal), index.data(Role.COLOR), 32),
        )
        for line, font, color, top in lines:
            painter.setFont(font)
            painter.setPen(QColor(color))
            elided = QFontMetrics(font).elidedText(line, Qt.TextElideMode.ElideRight, area.width())
            painter.drawText(QRect(area.x(), rect.y() + top, area.width(), 20), 0, elided)

    def _paint_pill(
        self, painter: QPainter, rect: QRect, index: QModelIndex | QPersistentModelIndex, text: str
    ) -> None:
        color = index.data(Role.COLOR)
        if color is None:
            return  # no quality yet
        font = _font(style.TEXT_FONT, 13, QFont.Weight.DemiBold)
        width = min(QFontMetrics(font).horizontalAdvance(text) + 34, rect.width() - _INSET - 4)
        pill = QRectF(rect.x() + _INSET, rect.center().y() - 13, width, 27)
        tint = QColor(color)
        tint.setAlpha(34)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(tint)
        painter.drawRoundedRect(pill, 13.5, 13.5)
        progress = index.data(Role.PROGRESS)
        if progress is not None:  # the pill fills up
            tint.setAlpha(70)
            painter.setBrush(tint)
            painter.save()
            painter.setClipRect(QRectF(pill.x(), pill.y(), pill.width() * float(progress), pill.height()))
            painter.drawRoundedRect(pill, 13.5, 13.5)
            painter.restore()
        painter.setBrush(QColor(color))
        painter.drawEllipse(QRectF(pill.x() + 11, pill.center().y() - 4, 8, 8))
        painter.setFont(font)
        painter.setPen(QColor(style.TEXT_STRONG))
        inside = pill.adjusted(25, 0, -6, 0)
        elided = QFontMetrics(font).elidedText(text, Qt.TextElideMode.ElideRight, int(inside.width()))
        painter.drawText(inside, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)

    def _paint_figure(self, painter: QPainter, rect: QRect, text: str) -> None:
        """A measurement: the number big, the unit after the narrow space small beside it."""
        number, _, unit = text.partition("\N{NARROW NO-BREAK SPACE}")
        big = _font(style.TITLE_FONT, 24, QFont.Weight.Bold)
        painter.setFont(big)
        painter.setPen(QColor(style.TEXT if unit else style.TEXT_DISABLED))
        baseline = rect.center().y() + 9
        painter.drawText(rect.x() + _INSET, baseline, number)
        painter.setFont(_font(style.TEXT_FONT, 13, QFont.Weight.Normal))
        painter.setPen(QColor(style.TEXT_MUTED))
        painter.drawText(rect.x() + _INSET + QFontMetrics(big).horizontalAdvance(number) + 4, baseline, unit)

    def _paint_action(self, painter: QPainter, rect: QRect, text: str, hovered: bool) -> None:
        """A small capsule; the click counts in the whole cell."""
        if not text:
            return
        font = _font(style.TEXT_FONT, 14, QFont.Weight.Bold)
        width = max(QFontMetrics(font).horizontalAdvance(text) + 28, 84)
        button = QRectF(rect.right() - 17 - width, rect.center().y() - 15, width, 31)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(style.ACCENT if hovered else style.ACCENT_SOFT))
        painter.drawRoundedRect(button, 15.5, 15.5)
        painter.setFont(font)
        painter.setPen(QColor(style.ON_ACCENT if hovered else style.ACCENT_TEXT))
        painter.drawText(button, Qt.AlignmentFlag.AlignCenter, text)

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex) -> QSize:
        return QSize(0, ROW_HEIGHT)

    def helpEvent(
        self,
        event: QHelpEvent,
        view: QAbstractItemView,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> bool:
        if event.type() is QEvent.Type.ToolTip and index.isValid() and index.column() == Column.QUALITY:
            QToolTip.showText(event.globalPos(), self._quality_help(str(index.data(Role.ID))), view)
            return True
        return super().helpEvent(event, view, option, index)


class AthleteDelegate(QStyledItemDelegate):
    """The athletes of a session side by side: round picture, name and a line below ("name\nline"); a ring
    in the colours of the logo marks the chosen one."""

    def paint(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> None:
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        rect = QRectF(option.rect)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        ring = QRectF(rect.center().x() - _RING / 2, rect.y() + 2, _RING, _RING).adjusted(
            1.5, 1.5, -1.5, -1.5
        )
        if selected or hovered:
            painter.setPen(QPen(logo_fill(ring) if selected else QColor(style.BORDER), 3))
            painter.drawEllipse(ring)
        side = option.decorationSize.width()
        icon = index.data(Qt.ItemDataRole.DecorationRole)
        if isinstance(icon, QIcon):
            middle = ring.center().toPoint()
            icon.paint(painter, QRect(middle.x() - side // 2, middle.y() - side // 2, side, side))
        name, _, line = str(index.data() or "").partition("\n")
        weight = QFont.Weight.Bold if selected else QFont.Weight.DemiBold
        for text, font, color, y in (
            (name, _font(style.TEXT_FONT, 13, weight), style.ACCENT_TEXT if selected else style.TEXT, 70),
            (line, _font(style.TEXT_FONT, 12, QFont.Weight.Normal), style.TEXT_MUTED, 87),
        ):
            painter.setFont(font)
            painter.setPen(QColor(color))
            width = int(rect.width()) - 6
            elided = QFontMetrics(font).elidedText(text, Qt.TextElideMode.ElideRight, width)
            painter.drawText(
                QRectF(rect.x() + 3, rect.y() + y, width, 17), Qt.AlignmentFlag.AlignHCenter, elided
            )
        painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex) -> QSize:
        return _ATHLETE
