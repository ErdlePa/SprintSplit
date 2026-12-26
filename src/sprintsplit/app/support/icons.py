"""Line icons drawn for this app: one stroke width, rounded ends, coloured where they are used."""

import functools

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication, QPushButton

from sprintsplit.app.support import style

_SHAPES = {
    "sessions": '<rect x="3.5" y="5" width="17" height="15.5" rx="4"/>'
    '<path d="M3.5 10.2h17M8 2.8v4M16 2.8v4"/>',
    "athletes": '<circle cx="12" cy="7.8" r="4"/><path d="M4.3 20.6c.7-4 3.7-6.2 7.7-6.2s7 2.2 7.7 6.2"/>',
    "people": '<circle cx="9" cy="8.3" r="3.5"/><path d="M2.6 19.4c.5-3.5 3-5.3 6.4-5.3s5.9 1.8 6.4 5.3"/>'
    '<path d="M15.6 5.2a3.4 3.4 0 0 1 0 6.3M18 14.7c1.9.7 3.1 2.3 3.4 4.7"/>',
    "analyses": '<circle cx="12" cy="13.6" r="7.4"/><path d="M12 13.6l3-3.2M9.6 2.7h4.8M12 2.7v3.5"/>',
    "help": '<circle cx="12" cy="12" r="9"/><path d="M9.4 9.4a2.7 2.7 0 1 1 4 2.4c-.9.5-1.4 1-1.4 2"/>'
    '<circle cx="12" cy="16.9" r=".6" fill="{color}"/>',
    "settings": '<path d="M3.5 7.5h9M18.5 7.5h2M3.5 16.5h2M11.5 16.5h9"/><circle cx="15.5" cy="7.5" r="2.8"/>'
    '<circle cx="8.5" cy="16.5" r="2.8"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "more": '<g fill="{color}" stroke="none"><circle cx="5" cy="12" r="2"/><circle cx="12" cy="12" r="2"/>'
    '<circle cx="19" cy="12" r="2"/></g>',
    "back": '<path d="M14.8 5l-7 7 7 7"/>',
    "airdrop": '<path d="M7.8 17.7a7 7 0 1 1 8.4 0M9.9 14.6a3.5 3.5 0 1 1 4.2 0"/>'
    '<path d="M12 14.5l3.6 6h-7.2z" fill="{color}" stroke="none"/>',
    "play": '<path d="M8 5.5v13l10.5-6.5z" fill="{color}"/>',
    "pause": '<path d="M8.5 6v12M15.5 6v12" stroke-width="3.6"/>',
    "previous": '<path d="M17.5 6.5v11L9 12z" fill="{color}"/><path d="M6 6.5v11"/>',
    "next": '<path d="M6.5 6.5v11L15 12z" fill="{color}"/><path d="M18 6.5v11"/>',
}


def blank_pixmap(size: int, ratio: float) -> QPixmap:
    """Transparent, `size` logical pixels wide and high."""
    result = QPixmap(round(size * ratio), round(size * ratio))
    result.setDevicePixelRatio(ratio)
    result.fill(Qt.GlobalColor.transparent)
    return result


@functools.cache
def pixmap(name: str, color: str, size: int, ratio: float) -> QPixmap:
    """`size` in logical pixels, `ratio` of the screen."""
    shape = _SHAPES[name].replace("{color}", color)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><g fill="none" stroke="{color}"'
        f' stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">{shape}</g></svg>'
    )
    result = blank_pixmap(size, ratio)
    painter = QPainter(result)
    QSvgRenderer(QByteArray(svg.encode())).render(painter, QRectF(0, 0, size, size))
    painter.end()
    return result


def set_icon(
    button: QPushButton, name: str, color: str, size: int = 20, checked: str = "", disabled: str = ""
) -> None:
    """`checked` and `disabled`: the colours in these states, where they differ."""
    ratio = QApplication.primaryScreen().devicePixelRatio()
    icon = QIcon(pixmap(name, color, size, ratio))
    if checked:
        icon.addPixmap(pixmap(name, checked, size, ratio), QIcon.Mode.Normal, QIcon.State.On)
    if disabled:
        icon.addPixmap(pixmap(name, disabled, size, ratio), QIcon.Mode.Disabled)
    button.setIcon(icon)
    button.setIconSize(QSize(size, size))


def plus_button(purpose: str) -> QPushButton:
    """The round "+" in the head of a list; `purpose` is its tooltip and name."""
    button = QPushButton()
    button.setObjectName("round")
    button.setToolTip(purpose)
    button.setAccessibleName(purpose)
    set_icon(button, "plus", style.ACCENT_TEXT, 18, disabled=style.TEXT_DISABLED)
    return button
