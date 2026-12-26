"""One look for the whole application, after iOS: a quiet ground, white cards with round corners, filled
controls without frames, indigo ink and one violet accent.

Controls are 36 to 40 pixels high; where one looks smaller (the button of a row, a switch), the area around it
takes the click too. Text is Barlow, figures Barlow Condensed (SIL Open Font License, see fonts/).
"""

from pathlib import Path

from PySide6.QtCore import QEvent, QModelIndex, QPersistentModelIndex, QRect, QRectF, QSize, Qt
from PySide6.QtGui import (
    QColor,
    QEnterEvent,
    QFont,
    QFontDatabase,
    QFontMetrics,
    QIcon,
    QMouseEvent,
    QPainter,
    QPalette,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

# Surfaces, from back to front
GROUND = "#f3f1f8"  # window
SURFACE = "#ffffff"  # cards, lists, tables, inputs
SURFACE_HOVER = "#faf9fc"
FIELD = "#f1eef7"  # quiet fill: disabled controls, the track of a slider
CONTROL = "#ebe7f4"  # fill of buttons and inputs
CONTROL_HOVER = "#e2dcef"
CONTROL_PRESSED = "#d8d0e9"
LINE = "#efecf5"  # rows
LINE_STRONG = "#e9e5f1"
BORDER = "#d9d3e6"  # frames of controls
BORDER_STRONG = "#c5bcd8"
# Ink
TEXT = "#1e1442"
TEXT_STRONG = "#342a55"
TEXT_MUTED = "#544a70"
TEXT_SUBTLE = "#8d84a5"
TEXT_DISABLED = "#b2acc1"
# Navy: the video stage, the live activity and the reports
NAVY = "#1e1442"
NAVY_LINE = "#30215f"
NAVY_BORDER = "#4b3b85"
ON_NAVY = "#ffffff"
ON_NAVY_MUTED = "#d3cce8"
# Accent and signals
ACCENT = "#7c3aed"
PURPLE = "#4c2a9e"  # the gradients run from NAVY to PURPLE and from PURPLE to ACCENT_END
ACCENT_END = "#8b45e0"
ON_ACCENT = "#ffffff"
ACCENT_ON_DARK = "#c4a1ff"  # the accent as text on NAVY
ACCENT_TEXT = "#6328c4"  # violet that reads on white
ACCENT_SOFT = "#f1ebfd"  # selection
ACCENT_ROW = "#e6dafb"
SELECTED_ROW = "#f7f3fe"  # a chosen row with buttons in ACCENT_SOFT on it
LIVE = "#4c1d95"
YELLOW = "#ffd166"
AMBER = "#e08a00"  # yellow that reads on white
GREEN = "#2f9e44"
RED = "#d63230"

TEXT_FONT = "Barlow"
TITLE_FONT = "Barlow Condensed"


_ACCENT_FILL = f"qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {PURPLE}, stop:1 {ACCENT_END})"

_HERE = Path(__file__).parent
_CHEVRON = (_HERE / "chevron.svg").as_posix()
_SWITCH_ON = (_HERE / "switch-on.svg").as_posix()
_SWITCH_ON_DISABLED = (_HERE / "switch-on-disabled.svg").as_posix()
_SWITCH_OFF = (_HERE / "switch-off.svg").as_posix()
_CHEVRON_UP = (_HERE / "chevron-up.svg").as_posix()

_STYLE = f"""
* {{ outline: 0; }}
QMainWindow, QDialog {{ background: {GROUND}; }}
QWidget#page {{ background: {GROUND}; }}
QMenu {{ background: {SURFACE}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 10px;
    padding: 6px; }}
QMenu::item {{ padding: 9px 30px 9px 14px; border-radius: 8px; }}
QMenu::item:selected {{ background: {ACCENT_SOFT}; }}
QMenu::item:disabled {{ color: {TEXT_DISABLED}; }}
QMenu::separator {{ height: 1px; background: {LINE_STRONG}; margin: 5px 10px; }}
QToolTip {{ background: {NAVY}; color: {ON_NAVY}; border: 0; padding: 7px 10px; }}

QFrame#topbar {{ background: {SURFACE}; border: 0; border-bottom: 1px solid {LINE_STRONG}; }}
QFrame#banner QLabel {{ background: transparent; color: {ON_NAVY}; }}
QFrame#banner QLabel#bannerTitle {{ font-size: 28px; font-weight: bold; }}
QFrame#banner QLabel#bannerText {{ color: rgba(255, 255, 255, 205); font-size: 15px; }}
QFrame#banner QLabel#figure {{ font-family: "{TITLE_FONT}"; font-size: 24px; font-weight: bold; }}
QFrame#banner QLabel#figureCaption {{ color: rgba(255, 255, 255, 205); font-size: 12px; font-weight: 600; }}
QFrame#banner QPushButton {{ background: rgba(255, 255, 255, 46); color: {ON_NAVY}; }}
QFrame#banner QPushButton:hover {{ background: rgba(255, 255, 255, 76); }}
QFrame#banner QPushButton:pressed {{ background: rgba(255, 255, 255, 105); }}
QFrame#banner QPushButton:focus {{ border-color: rgba(255, 255, 255, 170); }}
QFrame#banner QPushButton#start {{ background: {SURFACE}; color: {ACCENT_TEXT}; }}

QListWidget, QTableWidget, QTableView, QTreeView, QTextBrowser {{ background: {SURFACE}; color: {TEXT};
    border: 0; border-radius: 14px; }}
QDialog QListWidget {{ padding: 6px; }}
QScrollArea {{ background: transparent; border: 0; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QListWidget#cards {{ background: transparent; border-radius: 0; }}
QListWidget::item {{ padding: 8px; color: {TEXT}; border-radius: 10px; }}
QListWidget::item:hover:!selected {{ background: {SURFACE_HOVER}; }}
QListWidget::item:selected {{ background: {ACCENT_SOFT}; color: {TEXT}; }}
QTableWidget, QTableView {{ gridline-color: {LINE}; alternate-background-color: {SURFACE_HOVER};
    selection-background-color: {ACCENT_ROW}; selection-color: {TEXT}; }}
QHeaderView {{ background: {SURFACE}; }}
QHeaderView::section {{ background: {SURFACE}; color: {TEXT_SUBTLE}; border: 0;
    border-bottom: 1px solid {LINE_STRONG}; padding: 7px 10px; font-size: 12px; font-weight: 600; }}
QTableWidget#rows QHeaderView::section:first {{ padding-left: 18px; }}
QTableView::item {{ padding: 0 8px; border-bottom: 1px solid {LINE}; }}
QTableView::item:hover {{ background: {SURFACE_HOVER}; }}
QTableView::item:selected {{ background: {ACCENT_ROW}; color: {TEXT}; }}
QTableWidget#rows {{ background: {SURFACE}; alternate-background-color: {SURFACE}; border-radius: 0; }}
QTableCornerButton::section {{ background: {SURFACE}; border: 0; }}
QTabWidget::pane {{ border: 0; }}
QTabWidget::tab-bar {{ alignment: center; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{ padding: 8px 16px; margin: 0 2px 10px; font-weight: 600; color: {TEXT_MUTED};
    background: transparent; border: 0; border-radius: 10px; }}
QTabBar::tab:selected {{ color: {ACCENT_TEXT}; background: {SURFACE}; }}
QTabBar::tab:hover:!selected {{ color: {TEXT}; background: {CONTROL}; }}

QFrame#card, QFrame#tile {{ background: {SURFACE}; border: 0; border-radius: 18px; }}
QFrame#cardHead {{ background: transparent; border: 0; }}
QFrame#live {{ background: {ACCENT_SOFT}; border: 1.5px solid {ACCENT}; border-radius: 18px; }}
QFrame#card QLabel, QFrame#cardHead QLabel, QFrame#tile QLabel {{ background: transparent; }}
QFrame#tile[accent="true"] {{ background: {ACCENT_SOFT}; }}

QLabel {{ color: {TEXT}; }}
QLabel#wordmark {{ font-size: 19px; font-weight: bold; }}
QLabel#pageTitle {{ font-size: 32px; font-weight: bold; }}
QLabel#heading {{ font-size: 24px; font-weight: bold; }}
QLabel#title {{ font-size: 18px; font-weight: bold; }}
QLabel#cardTitle {{ font-size: 17px; font-weight: bold; }}
QLabel#subheading {{ color: {TEXT_MUTED}; }}
QLabel#count {{ color: {TEXT_SUBTLE}; font-weight: 600; font-size: 17px; }}
QLabel#sectionTitle {{ font-weight: 600; font-size: 13px; color: {TEXT_MUTED}; }}
QLabel#muted {{ color: {TEXT_MUTED}; }}
QLabel#value {{ color: {TEXT}; font-weight: 600; }}
QLabel#tileCaption {{ font-size: 13px; font-weight: 600; color: {TEXT_MUTED}; }}
QFrame#tile QLabel#tileHelp {{ background: {SURFACE}; color: {ACCENT_TEXT}; border-radius: 10px;
    font-size: 12px; font-weight: bold; }}
QLabel#tileValue {{ font-family: "{TITLE_FONT}"; font-size: 32px; font-weight: bold; color: {TEXT}; }}
QLabel#tileUnit {{ font-family: "{TITLE_FONT}"; font-size: 16px; font-weight: 600; color: {TEXT_MUTED};
    padding-bottom: 5px; }}
QLabel#badge {{ background: {ACCENT_SOFT}; color: {ACCENT_TEXT}; border-radius: 11px; padding: 3px 10px;
    font-size: 13px; font-weight: bold; }}
QLabel#notice {{ background: {ACCENT_SOFT}; color: {TEXT_STRONG}; border-radius: 12px; padding: 10px 14px; }}
QLabel#emptyLibraryLabel {{ color: {TEXT_MUTED}; font-size: 15px; background: transparent; }}

QPushButton {{ background: {CONTROL}; color: {TEXT}; border: 2px solid transparent; border-radius: 11px;
    padding: 8px 14px 7px; font-weight: 600; }}
QPushButton:hover {{ background: {CONTROL_HOVER}; }}
QPushButton:pressed {{ background: {CONTROL_PRESSED}; }}
QPushButton:focus {{ border-color: {ACCENT_ON_DARK}; }}
QPushButton:disabled {{ background: {FIELD}; color: {TEXT_DISABLED}; }}
QPushButton:checked {{ background: {ACCENT}; color: {ON_ACCENT}; }}
QPushButton::menu-indicator {{ image: url({_CHEVRON}); subcontrol-position: right center;
    subcontrol-origin: padding; width: 10px; height: 6px; right: 6px; }}
QPushButton#primary, QPushButton#accent, QPushButton#play {{ background: {_ACCENT_FILL};
    color: {ON_ACCENT}; }}
QPushButton#primary {{ padding: 8px 20px; font-size: 15px; }}
QPushButton#primary:hover, QPushButton#accent:hover, QPushButton#play:hover {{ background: {ACCENT}; }}
QPushButton#primary:pressed, QPushButton#accent:pressed, QPushButton#play:pressed {{ background: {LIVE}; }}
QPushButton#primary:disabled, QPushButton#accent:disabled {{ background: {FIELD}; color: {TEXT_DISABLED}; }}
QPushButton#segment {{ background: transparent; color: {TEXT_MUTED}; border-radius: 8px; padding: 4px 14px; }}
QPushButton#segment:hover, QPushButton#segment:checked {{ color: {TEXT}; }}
QPushButton#tab {{ background: transparent; color: {TEXT_MUTED}; border-radius: 19px; padding: 9px 20px;
    font-size: 15px; }}
QPushButton#tab:hover {{ color: {TEXT}; }}
QPushButton#tab:checked {{ color: {ACCENT_TEXT}; font-weight: bold; }}
QPushButton#back {{ background: transparent; color: {ACCENT_TEXT}; font-size: 16px;
    padding: 8px 14px 8px 4px; }}
QPushButton#back:hover {{ background: {ACCENT_SOFT}; }}
QPushButton#ghost {{ background: transparent; color: {ACCENT_TEXT}; }}
QPushButton#ghost:hover {{ background: {ACCENT_SOFT}; }}
QPushButton#ghost:disabled {{ color: {TEXT_DISABLED}; }}
QPushButton#round {{ background: {ACCENT_SOFT}; border-radius: 18px; padding: 0; min-width: 32px;
    max-width: 32px; min-height: 32px; max-height: 32px; }}
QWidget#header QPushButton#round {{ background: {SURFACE}; }}
QPushButton#round:hover, QWidget#header QPushButton#round:hover {{ background: {ACCENT_ROW}; }}
QPushButton#round:disabled {{ background: {FIELD}; }}
QPushButton#danger {{ background: #fdecec; color: {RED}; }}
QPushButton#danger:hover {{ background: {RED}; color: {ON_NAVY}; }}
QPushButton#transport, QPushButton#play {{ border-radius: 18px; padding: 0; min-height: 32px;
    max-height: 32px; min-width: 40px; }}
QPushButton#play {{ min-width: 56px; }}

QLineEdit, QTextEdit, QPlainTextEdit {{ background: {CONTROL}; color: {TEXT}; border: 2px solid transparent;
    border-radius: 11px; padding: 7px 10px; font-weight: 600; selection-background-color: {ACCENT};
    selection-color: {ON_ACCENT}; }}
QTextBrowser {{ background: {SURFACE}; font-weight: normal; padding: 14px 18px; border: 0; }}
QComboBox, QSpinBox, QDoubleSpinBox, QDateEdit {{ background: {CONTROL}; color: {TEXT};
    border: 2px solid transparent; border-radius: 11px; padding: 7px 10px; font-weight: 600; }}
QComboBox:hover {{ background: {CONTROL_HOVER}; }}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus,
QDoubleSpinBox:focus, QDateEdit:focus {{ border-color: {ACCENT}; }}
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QDateEdit:disabled, QLineEdit:disabled {{
    background: {FIELD}; color: {TEXT_DISABLED}; }}
QSpinBox, QDoubleSpinBox, QDateEdit {{ padding-right: 26px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button, QDateEdit::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button, QDateEdit::down-button {{ subcontrol-origin: border;
    width: 26px; border: 0; background: transparent; }}
QSpinBox::up-button, QDoubleSpinBox::up-button, QDateEdit::up-button {{ subcontrol-position: top right; }}
QSpinBox::down-button, QDoubleSpinBox::down-button, QDateEdit::down-button {{
    subcontrol-position: bottom right; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow, QDateEdit::up-arrow {{ image: url({_CHEVRON_UP}); width: 8px;
    height: 5px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow, QDateEdit::down-arrow {{ image: url({_CHEVRON}); width: 8px;
    height: 5px; }}
QComboBox::drop-down, QDateEdit::drop-down {{ border: 0; width: 28px; }}
QComboBox::down-arrow {{ image: url({_CHEVRON}); width: 10px; height: 6px; }}
QComboBox QAbstractItemView {{ background: {SURFACE}; color: {TEXT}; border: 1px solid {BORDER};
    border-radius: 0; padding: 4px; selection-background-color: {ACCENT_SOFT}; selection-color: {TEXT}; }}
QComboBox QAbstractItemView::item {{ min-height: 32px; padding: 0 8px; }}

QCheckBox {{ color: {TEXT}; spacing: 10px; min-height: 30px; }}
QCheckBox::indicator {{ width: 40px; height: 24px; image: url({_SWITCH_OFF}); }}
QCheckBox::indicator:checked {{ image: url({_SWITCH_ON}); }}
QCheckBox::indicator:checked:disabled {{ image: url({_SWITCH_ON_DISABLED}); }}
QCheckBox:focus {{ color: {ACCENT_TEXT}; }}
QCheckBox:disabled {{ color: {TEXT_DISABLED}; }}

QProgressBar {{ background: {CONTROL}; border: 0; border-radius: 4px; text-align: center; color: {TEXT};
    font-weight: bold; min-height: 18px; }}
QProgressBar::chunk {{ background: {_ACCENT_FILL}; border-radius: 4px; }}

QSlider:horizontal {{ min-height: 24px; }}
QSlider::groove:horizontal {{ height: 4px; background: {CONTROL_PRESSED}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {SURFACE}; border: 1px solid {BORDER_STRONG}; width: 20px;
    height: 20px; margin: -9px 0; border-radius: 11px; }}
QSlider::handle:horizontal:hover {{ border-color: {ACCENT}; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle {{ background: {BORDER_STRONG}; border-radius: 3px; min-height: 24px; min-width: 24px; }}
QScrollBar::handle:hover {{ background: {TEXT_SUBTLE}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QSplitter::handle {{ background: transparent; }}
QSplitter::handle:hover {{ background: {BORDER}; }}
QDialogButtonBox QPushButton {{ min-width: 90px; }}
"""


def _load_fonts() -> None:
    for file in sorted((_HERE / "fonts").glob("*.ttf")):
        QFontDatabase.addApplicationFont(str(file))  # -1 if it cannot be read: Qt falls back to the system


def apply_style(app: QApplication) -> None:
    _load_fonts()
    app.setStyle("Fusion")
    font = QFont(TEXT_FONT)
    font.setPixelSize(14)
    app.setFont(font)
    palette = QPalette()
    for role, color in (
        (QPalette.ColorRole.Window, GROUND),
        (QPalette.ColorRole.WindowText, TEXT),
        (QPalette.ColorRole.Base, SURFACE),
        (QPalette.ColorRole.AlternateBase, SURFACE_HOVER),
        (QPalette.ColorRole.Text, TEXT),
        (QPalette.ColorRole.PlaceholderText, TEXT_SUBTLE),
        (QPalette.ColorRole.Button, SURFACE),
        (QPalette.ColorRole.ButtonText, TEXT),
        (QPalette.ColorRole.BrightText, ON_NAVY),
        (QPalette.ColorRole.Highlight, ACCENT),
        (QPalette.ColorRole.HighlightedText, ON_ACCENT),
        (QPalette.ColorRole.ToolTipBase, NAVY),
        (QPalette.ColorRole.ToolTipText, ON_NAVY),
        (QPalette.ColorRole.Link, ACCENT_TEXT),
        (QPalette.ColorRole.LinkVisited, ACCENT_TEXT),
        (QPalette.ColorRole.Light, SURFACE),
        (QPalette.ColorRole.Midlight, LINE_STRONG),
        (QPalette.ColorRole.Mid, BORDER),
        (QPalette.ColorRole.Dark, BORDER_STRONG),
        (QPalette.ColorRole.Shadow, TEXT_SUBTLE),
    ):
        palette.setColor(role, QColor(color))
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    ):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(TEXT_DISABLED))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, QColor(BORDER))
    app.setPalette(palette)
    app.setStyleSheet(_STYLE)


def section_title(text: str) -> QLabel:
    """A small caption above a group of controls."""
    label = QLabel(text)
    label.setObjectName("sectionTitle")
    return label


def page_title(text: str = "", name: str = "pageTitle") -> QLabel:
    """The big title of a page (`name` "heading" for a smaller one)."""
    label = QLabel(text)
    label.setObjectName(name)
    return label


class Card(QFrame):
    """A white panel, optionally with a head holding a title and actions."""

    def __init__(self, title: str | None = None, spacing: int = 10, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.head = QHBoxLayout()
        """Right of the title: buttons and filters of the card."""
        self.title: QLabel | None = None
        if title is not None:
            band = QFrame()
            band.setObjectName("cardHead")
            band.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            band.setLayout(self.head)
            self.head.setContentsMargins(18, 10, 12, 6)
            self.head.setSpacing(8)
            self.title = QLabel(title)
            self.title.setObjectName("cardTitle")
            self.title.setMinimumHeight(36)  # as high as a head with filters
            self.head.addWidget(self.title)
            self.head.addStretch()
            outer.addWidget(band)
        self.body = QVBoxLayout()
        self.body.setContentsMargins(18, 2 if title else 16, 18, 18)
        self.body.setSpacing(spacing)
        outer.addLayout(self.body, 1)


def card(spacing: int = 10, title: str | None = None) -> tuple[QFrame, QVBoxLayout]:
    """A white, rounded panel and the layout of its content."""
    frame = Card(title, spacing)
    return frame, frame.body


class HelpMark(QLabel):
    """A round "?" that explains something as soon as the mouse is on it, or on a click. An ordinary tooltip
    waits until the mouse rests, and does not come at all while another window is active."""

    def __init__(self, explanation: str, parent: QWidget | None = None) -> None:
        super().__init__("?", parent)
        self.setObjectName("tileHelp")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedSize(20, 20)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(explanation)

    def _explain(self) -> None:
        QToolTip.showText(self.mapToGlobal(self.rect().bottomLeft()), self.toolTip(), self)

    def enterEvent(self, event: QEnterEvent) -> None:
        self._explain()

    def leaveEvent(self, event: QEvent) -> None:
        QToolTip.hideText()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._explain()  # pressing the mouse has hidden it


class Tile(QFrame):
    """A key figure, big: caption above, number and unit below. With an `explanation` a small "?" beside the
    caption shows it."""

    def __init__(
        self, caption: str, accent: bool = False, parent: QWidget | None = None, explanation: str = ""
    ) -> None:
        super().__init__(parent)
        self.setObjectName("tile")
        self.setProperty("accent", accent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.caption = QLabel(caption)
        self.caption.setObjectName("tileCaption")
        self.caption.setMinimumHeight(20)  # "⌀" comes from a taller font: the figures stay in line
        self.value = QLabel("–")
        self.value.setObjectName("tileValue")
        self.unit = QLabel()
        self.unit.setObjectName("tileUnit")
        number = QHBoxLayout()
        number.setSpacing(4)
        number.addWidget(self.value, 0, Qt.AlignmentFlag.AlignBaseline)
        number.addWidget(self.unit, 0, Qt.AlignmentFlag.AlignBottom)
        number.addStretch()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 10)
        layout.setSpacing(0)
        layout.addStretch()  # in a row with something higher
        above = QHBoxLayout()
        above.setSpacing(6)
        above.addWidget(self.caption)
        if explanation:
            self.help = HelpMark(explanation)
            above.addWidget(self.help)
        above.addStretch()
        layout.addLayout(above)
        layout.addLayout(number)
        layout.addStretch()

    def set_text(self, text: str) -> None:
        """A formatted measurement: the unit after the narrow space goes small beside the number."""
        number, _, unit = text.partition("\N{NARROW NO-BREAK SPACE}")
        if not unit and number.endswith("°"):
            number, unit = number[:-1], "°"
        self.value.setText(number)
        self.unit.setText(unit)


def badge(text: str = "") -> QLabel:
    """A small accent label, e.g. the kind of run."""
    label = QLabel(text)
    label.setObjectName("badge")
    return label


class TwoLineDelegate(QStyledItemDelegate):
    """List entries "title\nsubtitle": the title bold, the subtitle quieter below it.

    A chosen entry is a round field inside the list.
    """

    def paint(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> None:
        title, _, subtitle = str(index.data() or "").partition("\n")
        rect = option.rect
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        if selected or hovered:
            painter.setBrush(QColor(ACCENT_SOFT if selected else SURFACE_HOVER))
            painter.drawRoundedRect(QRectF(rect).adjusted(8, 2, -8, -2), 12, 12)
        text = rect.adjusted(18, 0, -16, 0)
        icon = index.data(Qt.ItemDataRole.DecorationRole)
        if isinstance(icon, QIcon):
            side = option.decorationSize.width()
            icon.paint(painter, QRect(text.x(), rect.center().y() - side // 2, side, side))
            text.setLeft(text.left() + side + 12)
        flags = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        bold = QFont(option.font)
        bold.setBold(True)
        small = QFont(option.font)
        small.setPixelSize(12)
        lines = ((title, bold, TEXT), (subtitle, small, TEXT_MUTED))
        heights = [QFontMetrics(font).height() for _, font, _ in lines]
        y = text.y() + (text.height() - sum(heights) - 2) // 2
        for (line, font, color), height in zip(lines, heights, strict=True):
            painter.setFont(font)
            painter.setPen(QColor(color))
            elided = painter.fontMetrics().elidedText(line, Qt.TextElideMode.ElideRight, text.width())
            painter.drawText(QRect(text.x(), y, text.width(), height), flags, elided)
            y += height + 2
        painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex) -> QSize:
        return QSize(0, 64)
