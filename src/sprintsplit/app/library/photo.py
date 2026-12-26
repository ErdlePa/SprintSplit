"""Photos of athletes: a small JPEG in the library, drawn as a round avatar; chosen with a round crop."""

import math
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QIcon,
    QImage,
    QImageReader,
    QKeyEvent,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from sprintsplit.app.support import style
from sprintsplit.app.support.dialogs import dialog_buttons
from sprintsplit.app.support.errors import UserFacingError
from sprintsplit.app.support.icons import blank_pixmap
from sprintsplit.core.language import tr

PHOTO_SIZE = 256
_MAX_ZOOM = 6.0
_SLIDER_STEPS = 100


def load_photo(path: Path) -> QImage:
    """Upright and without transparency. Raises `UserFacingError`."""
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)  # phones store portrait photos sideways with an orientation flag
    image = reader.read()
    if image.isNull():
        raise UserFacingError(
            tr(
                "Das Bild ist nicht lesbar. Bitte zum Beispiel JPEG oder PNG wählen.",
                "The picture cannot be read. Please choose JPEG or PNG, for example.",
            )
        )
    flat = QImage(image.size(), QImage.Format.Format_RGB32)
    flat.fill(Qt.GlobalColor.white)  # JPEG has no transparency
    painter = QPainter(flat)
    painter.drawImage(0, 0, image)
    painter.end()
    return flat


def encode_photo(image: QImage, crop: QRectF | None = None) -> bytes:
    """The square `crop` of `image` (image pixels; the centre square without one), scaled to `PHOTO_SIZE`,
    as JPEG. Raises `UserFacingError`."""
    if crop is None:
        side = min(image.width(), image.height())
        crop = QRectF((image.width() - side) / 2, (image.height() - side) / 2, side, side)
    square = QImage(PHOTO_SIZE, PHOTO_SIZE, QImage.Format.Format_RGB32)
    square.fill(Qt.GlobalColor.white)
    painter = QPainter(square)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    painter.drawImage(QRectF(0, 0, PHOTO_SIZE, PHOTO_SIZE), image, crop)
    painter.end()
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    # The stub wants bytes for the format, Qt only accepts str.
    if not square.save(buffer, "JPEG", 90):  # type: ignore[call-overload]
        raise UserFacingError(
            tr("Das Bild konnte nicht verkleinert werden.", "The picture could not be scaled down.")
        )
    return bytes(data.data())


class PhotoCropper(QWidget):
    """The picture behind a fixed round frame: dragging moves it, the wheel zooms towards the cursor, a double
    click starts over. The frame always lies on the picture."""

    changed = Signal()

    def __init__(self, image: QImage, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.image = image
        self.zoom = 1.0
        """1: the circle just covers the shorter side."""
        self.centre = QPointF(image.width() / 2, image.height() / 2)
        """Of the circle, in image pixels."""
        self._grab: QPointF | None = None
        self.setMinimumSize(320, 320)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setAccessibleName(tr("Bildausschnitt", "Picture detail"))

    def sizeHint(self) -> QSize:
        return QSize(420, 420)

    def _diameter(self) -> float:
        return min(self.width(), self.height()) - 40.0

    def _scale(self) -> float:
        """Screen pixels per image pixel."""
        return self._diameter() / min(self.image.width(), self.image.height()) * self.zoom

    def crop(self) -> QRectF:
        """The square around the circle, in image pixels."""
        half = self._diameter() / 2 / self._scale()
        return QRectF(self.centre.x() - half, self.centre.y() - half, 2 * half, 2 * half)

    def set_zoom(self, zoom: float, anchor: QPointF | None = None) -> None:
        """Keeps the image point under `anchor` (widget pixels; the middle by default) in place."""
        zoom = min(max(zoom, 1.0), _MAX_ZOOM)
        middle = QPointF(self.width() / 2, self.height() / 2)
        anchor = anchor or middle
        before = self._to_image(anchor)
        self.zoom = zoom
        after = self._to_image(anchor)
        self.centre += before - after
        self._clamp()

    def reset(self) -> None:
        self.zoom = 1.0
        self.centre = QPointF(self.image.width() / 2, self.image.height() / 2)
        self._clamp()

    def move_by(self, dx: float, dy: float) -> None:
        """By widget pixels: the picture follows the hand."""
        scale = self._scale()
        self.centre -= QPointF(dx / scale, dy / scale)
        self._clamp()

    def _to_image(self, point: QPointF) -> QPointF:
        middle = QPointF(self.width() / 2, self.height() / 2)
        return self.centre + (point - middle) / self._scale()

    def _clamp(self) -> None:
        half = self._diameter() / 2 / self._scale()
        x = min(max(self.centre.x(), half), self.image.width() - half)
        y = min(max(self.centre.y(), half), self.image.height() - half)
        self.centre = QPointF(x, y)
        self.update()
        self.changed.emit()

    def resizeEvent(self, event: QResizeEvent) -> None:
        self._clamp()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor(style.NAVY))
        scale = self._scale()
        middle = QPointF(self.width() / 2, self.height() / 2)
        origin = middle - self.centre * scale
        painter.drawImage(
            QRectF(origin.x(), origin.y(), self.image.width() * scale, self.image.height() * scale),
            self.image,
        )
        diameter = self._diameter()
        circle = QPainterPath()
        circle.addEllipse(middle, diameter / 2, diameter / 2)
        outside = QPainterPath()
        outside.addRect(QRectF(self.rect()))
        painter.fillPath(outside.subtracted(circle), QColor(30, 20, 66, 170))
        painter.setPen(QPen(QColor("white"), 2))
        painter.drawPath(circle)
        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._grab = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._grab is not None:
            delta = event.position() - self._grab
            self._grab = event.position()
            self.move_by(delta.x(), delta.y())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._grab = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.reset()

    def wheelEvent(self, event: QWheelEvent) -> None:
        steps = event.angleDelta().y() / 120
        self.set_zoom(self.zoom * 1.15**steps, event.position())

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        moves = {
            Qt.Key.Key_Left: (10, 0),
            Qt.Key.Key_Right: (-10, 0),
            Qt.Key.Key_Up: (0, 10),
            Qt.Key.Key_Down: (0, -10),
        }
        if key in moves:
            self.move_by(*moves[Qt.Key(key)])
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.set_zoom(self.zoom * 1.15)
        elif key == Qt.Key.Key_Minus:
            self.set_zoom(self.zoom / 1.15)
        else:
            super().keyPressEvent(event)


def _zoom_to_slider(zoom: float) -> int:
    return round(math.log(zoom) / math.log(_MAX_ZOOM) * _SLIDER_STEPS)


class PhotoCropDialog(QDialog):
    """Choosing the round section of a photo: drag, zoom with the wheel or the slider, preview beside it."""

    def __init__(self, image: QImage, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Profilbild zuschneiden", "Crop the profile picture"))
        self.cropper = PhotoCropper(image)
        hint = QLabel(
            tr(
                "Ziehen verschiebt, Mausrad oder Regler zoomt, Doppelklick setzt zurück.",
                "Drag to move, mouse wheel or slider to zoom, double-click to reset.",
            )
        )
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, _SLIDER_STEPS)
        self.slider.setAccessibleName("Zoom")
        self.slider.valueChanged.connect(self._slid)
        smaller, larger = QPushButton("\N{MINUS SIGN}"), QPushButton("+")
        for button, factor in ((smaller, 1 / 1.25), (larger, 1.25)):
            button.setObjectName("round")
            button.setStyleSheet("font-size: 20px;")
            button.setAutoRepeat(True)
            button.clicked.connect(lambda _=False, f=factor: self.cropper.set_zoom(self.cropper.zoom * f))
        smaller.setToolTip(tr("Verkleinern", "Zoom out"))
        larger.setToolTip(tr("Vergrößern", "Zoom in"))
        zoom = QHBoxLayout()
        zoom.addWidget(smaller)
        zoom.addWidget(self.slider, 1)
        zoom.addWidget(larger)
        self.preview = QLabel()
        self.preview.setFixedSize(72, 72)
        self.preview.setToolTip(
            tr("So erscheint das Bild in den Listen", "This is how the picture appears in the lists")
        )
        below = QHBoxLayout()
        below.addLayout(zoom, 1)
        below.addSpacing(12)
        below.addWidget(self.preview)
        layout = QVBoxLayout(self)
        layout.addWidget(hint)
        layout.addWidget(self.cropper, 1)
        layout.addLayout(below)
        layout.addWidget(dialog_buttons(self, tr("Übernehmen", "Apply")))
        self.cropper.changed.connect(self._changed)
        self.resize(480, 600)
        self._changed()
        self.cropper.setFocus()

    def _slid(self, value: int) -> None:
        if value != _zoom_to_slider(self.cropper.zoom):
            self.cropper.set_zoom(_MAX_ZOOM ** (value / _SLIDER_STEPS))

    def _changed(self) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(_zoom_to_slider(self.cropper.zoom))
        self.slider.blockSignals(False)
        ratio = self.devicePixelRatioF()
        size = round(72 * ratio)
        picture = QImage(size, size, QImage.Format.Format_RGB32)
        painter = QPainter(picture)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(QRectF(0, 0, size, size), self.cropper.image, self.cropper.crop())
        painter.end()
        self.preview.setPixmap(_round(picture, 72, ratio))

    def photo(self) -> bytes:
        """The chosen section as JPEG. Raises `UserFacingError`."""
        return encode_photo(self.cropper.image, self.cropper.crop())


def _round_painter(picture: QPixmap, size: int) -> QPainter:
    """Draws only inside the circle that fills `picture`, `size` logical pixels wide."""
    painter = QPainter(picture)
    painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
    circle = QPainterPath()
    circle.addEllipse(0, 0, size, size)
    painter.setClipPath(circle)
    return painter


def _round(image: QImage, size: int, ratio: float) -> QPixmap:
    result = blank_pixmap(size, ratio)
    painter = _round_painter(result, size)
    painter.drawImage(QRect(0, 0, size, size), image)
    painter.end()
    return result


def avatar(photo: bytes | None, name: str, size: int, ratio: float = 1.0) -> QPixmap:
    """A round picture of `size` logical pixels: the photo, or the initials on a colour from the name."""
    result = blank_pixmap(size, ratio)
    painter = _round_painter(result, size)
    image = QImage.fromData(photo) if photo else QImage()
    if not image.isNull():
        painter.drawImage(QRect(0, 0, size, size), image)
    else:
        hue = sum(map(ord, name)) * 37 % 360
        fill = QLinearGradient(0, 0, 0, size)
        fill.setColorAt(0, QColor.fromHsv(hue, 95, 205))
        fill.setColorAt(1, QColor.fromHsv(hue, 135, 165))
        painter.fillRect(0, 0, size, size, fill)
        painter.setPen(QColor("white"))
        font = QFont()
        text = "".join(word[0] for word in name.split()[:2]).upper() or "?"
        font.setPixelSize(round(size * (0.4 if len(text) < 3 else 0.28)))
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(QRect(0, 0, size, size), Qt.AlignmentFlag.AlignCenter, text)
    painter.end()
    return result


def avatar_icon(pixmap: QPixmap) -> QIcon:
    """An icon that keeps its colours when its list entry is selected."""
    icon = QIcon(pixmap)
    icon.addPixmap(pixmap, QIcon.Mode.Selected)
    return icon
