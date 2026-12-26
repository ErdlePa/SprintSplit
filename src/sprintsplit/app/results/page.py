"""What the report is drawn with: text and boxes in points of a page A4 across, cut-outs of the athlete."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Sequence
from datetime import datetime

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QTextLayout,
    QTextOption,
)

from sprintsplit.app.results.model import recording_day
from sprintsplit.app.review.model import ReviewModel
from sprintsplit.app.support import style
from sprintsplit.app.support.formatting import MeasurementFormatting, day_text
from sprintsplit.core.autocalibration import CalibrationMethod
from sprintsplit.core.calibration import CalibrationSource
from sprintsplit.core.language import tr
from sprintsplit.video.reader import Frame, VideoReader

WIDTH, HEIGHT = 842.0, 595.0
"""A4 across, in points."""
MARGIN = 22.0
GAP = 8.0
RADIUS = 11.0
"""Of a card."""


_FINE = 8
"""Text is drawn at this many units per point: pixel sizes are whole numbers, the sizes here are not."""


def font(size: float, weight: QFont.Weight = QFont.Weight.Normal, title: bool = False) -> QFont:
    """`size` in points of the page. In pixels, not points: points would follow the resolution of the
    printer or PDF, which differ, while the painter is scaled to the page already."""
    font = QFont(style.TITLE_FONT if title else style.TEXT_FONT)
    font.setPixelSize(round(size * _FINE))
    font.setWeight(weight)
    return font


def advance(font: QFont, text: str) -> float:
    return QFontMetricsF(font).horizontalAdvance(text) / _FINE


class Painter:
    """Small helpers for text and boxes in points of the page; `page` in device units."""

    def __init__(self, painter: QPainter, page: QRectF) -> None:
        self.p = painter
        painter.translate(page.topLeft())
        painter.scale(page.width() / WIDTH, page.height() / HEIGHT)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        painter.fillRect(QRectF(0, 0, WIDTH, HEIGHT), QColor(style.GROUND))

    def box(self, rect: QRectF, fill: str, radius: float = RADIUS) -> None:
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        self.p.fillPath(path, QColor(fill))

    def line(self, left: float, right: float, y: float) -> None:
        """Between two rows."""
        self.p.setPen(QPen(QColor(style.LINE_STRONG), 0.6))
        self.p.drawLine(QPointF(left, y), QPointF(right, y))

    def text(
        self,
        rect: QRectF,
        text: str,
        font: QFont,
        color: str,
        align: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
        wrap: bool = False,
    ) -> float:
        """Draws `text` and returns the height it took. With a digit in it as outlines: PDF viewers take rows
        of figures for telephone numbers and days for appointments, and make them clickable."""
        flags = int(align) | (int(Qt.TextFlag.TextWordWrap) if wrap else 0)
        fine = QRectF(rect.left() * _FINE, rect.top() * _FINE, rect.width() * _FINE, rect.height() * _FINE)
        self.p.save()
        self.p.scale(1 / _FINE, 1 / _FINE)
        self.p.setFont(font)
        self.p.setPen(QColor(color))
        used = self.p.boundingRect(fine, flags, text)
        if any(c.isdigit() for c in text):
            self.p.fillPath(_outlines(used, text, font, wrap), QColor(color))
        else:
            self.p.drawText(fine, flags, text)
        self.p.restore()
        return used.height() / _FINE


def _outlines(area: QRectF, text: str, font: QFont, wrap: bool) -> QPainterPath:
    """`text` with its lines from the left of `area`, the room it takes."""
    layout = QTextLayout(text, font)
    option = QTextOption()
    option.setWrapMode(QTextOption.WrapMode.WordWrap if wrap else QTextOption.WrapMode.NoWrap)
    layout.setTextOption(option)
    metrics = QFontMetricsF(font)
    path = QPainterPath()
    baseline = area.top() + metrics.ascent()
    layout.beginLayout()
    while (line := layout.createLine()).isValid():
        line.setLineWidth(area.width() + 1)  # the width is rounded: the same breaks as measured
        words = text[line.textStart() : line.textStart() + line.textLength()]
        path.addText(QPointF(area.left(), baseline), font, words)
        baseline += metrics.lineSpacing()
    layout.endLayout()
    return path


def day(model: ReviewModel, imported: datetime) -> str:
    recorded = recording_day(model.metadata.creation_time)
    return (
        day_text(recorded)
        if recorded
        else tr(
            f"importiert {day_text(imported.astimezone())}", f"imported {day_text(imported.astimezone())}"
        )
    )


def calibration_text(model: ReviewModel) -> str:
    calibration, found = model.calibration, model.auto_calibration
    if calibration is None:
        return tr("keine", "none")
    width = MeasurementFormatting.compact(model.lane_width, 2)
    if found is not None and found.calibration == calibration:
        return {
            CalibrationMethod.CONES_AND_LANES: tr(
                f"Hütchen + Bahnlinien ({width} m)", f"cones + lane lines ({width} m)"
            ),
            CalibrationMethod.CONES: tr(
                f"Hütchen + Bahnlinien ({width} m)", f"cones + lane lines ({width} m)"
            ),
            CalibrationMethod.LANES: tr(f"Bahnlinien ({width} m)", f"lane lines ({width} m)"),
            CalibrationMethod.CONE_SCALE: tr("Hütchen (nur Maßstab)", "cones (scale only)"),
            CalibrationMethod.BODY_HEIGHT: tr("Körpergröße (geschätzt)", "body height (estimated)"),
            CalibrationMethod.NONE: tr("keine", "none"),
        }[found.method]
    return (
        tr("Körpergröße (geschätzt)", "body height (estimated)")
        if calibration.source is CalibrationSource.BODY_HEIGHT
        else tr("von Hand", "by hand")
    )


def calibration_footnote(model: ReviewModel) -> str:
    """How the figures were calibrated and how accurate that is."""
    if model.calibration is None:
        return tr(
            "Ohne Kalibrierung keine Strecken und Geschwindigkeiten.",
            "No distances and speeds without calibration.",
        )
    return tr(
        f"Kalibrierung {calibration_text(model)}. {model.accuracy_note()}",
        f"Calibration: {calibration_text(model)}. {model.accuracy_note()}",
    ).strip()


_HEAD = 0.07
"""How far the head reaches above the joints, as a share of their height."""


def crop(model: ReviewModel, frames: Sequence[int], aspect: float, free: float) -> list[QRectF]:
    """Per frame, the cut-out around the athlete in image pixels (first row at the top), all of one size so
    that the athlete is equally large in each, `aspect` wide per high, with the share
    `free` at the foot left for text."""
    width, height = model.metadata.upright_width, model.metadata.upright_height
    found = [None if (pose := model.pose(i)) is None else pose.bounding_box for i in frames]
    # The highest joints are the ears.
    boxes = [b and dataclasses.replace(b, max_y=b.max_y + _HEAD * (b.max_y - b.min_y)) for b in found]
    tallest = max((b.max_y - b.min_y for b in boxes if b is not None), default=height / 2)
    widest = max((b.max_x - b.min_x for b in boxes if b is not None), default=width / 4)
    cut_height = min(float(height), max(tallest * 1.12 / (1 - free), widest * 1.12 / aspect))
    cut_width = min(float(width), cut_height * aspect)
    cut_height = cut_width / aspect
    result = []
    for box in boxes:
        middle = (
            QPointF(width / 2, height / 2)
            if box is None
            else QPointF((box.min_x + box.max_x) / 2, height - (box.min_y + box.max_y) / 2)
        )
        left = min(max(middle.x() - cut_width / 2, 0.0), width - cut_width)
        top = min(max(middle.y() - cut_height * (1 - free) / 2, 0.0), height - cut_height)
        result.append(QRectF(left, top, cut_width, cut_height))
    return result


_SKIP = 60
"""Up to this far ahead it is cheaper to decode on than to seek."""


def pictures(model: ReviewModel, frames: Sequence[int], cuts: Sequence[QRectF]) -> list[QImage]:
    """The `cuts` out of the frames. Raises `VideoError`."""
    images: dict[int, QImage] = {}
    with VideoReader(model.video_path) as reader:
        # On from one picture to the next: a seek leads back to a frame that stands by itself, up to a second
        # before in phones' videos.
        frame: Frame | None = None
        decoded: Iterator[Frame] = iter(())
        for k in sorted(range(len(frames)), key=lambda k: frames[k]):
            index = frames[k]
            if frame is None or index - frame.index > _SKIP:
                decoded = reader.frames(index)
            if frame is None or frame.index != index:
                frame = next((f for f in decoded if f.index >= index), None)
            if frame is None or frame.index != index:  # the decoder left it out
                frame = reader.frame(index)
            h, w, _ = frame.image.shape
            full = QImage(frame.image.data, w, h, 3 * w, QImage.Format.Format_RGB888)
            images[k] = full.copy(cuts[k].toRect())
    return [images[k] for k in range(len(frames))]
