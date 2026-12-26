"""The report: one page A4 across. On top the run itself with its main figures, below a few pictures of the
key moments beside the figures step by step or left against right."""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QLinearGradient, QPainter, QPainterPath, QPen

from sprintsplit.app.results.model import FigureTable, figure_table
from sprintsplit.app.results.page import (
    GAP,
    HEIGHT,
    MARGIN,
    WIDTH,
    Painter,
    advance,
    calibration_footnote,
    crop,
    day,
    font,
    pictures,
)
from sprintsplit.app.results.stage import FADED, Foot, paint_stage, side_color
from sprintsplit.app.results.stage import HEIGHT as STAGE
from sprintsplit.app.review.model import ReviewModel
from sprintsplit.app.review.overlay import COLORS
from sprintsplit.app.support import style
from sprintsplit.app.support.formatting import MeasurementFormatting, day_text
from sprintsplit.app.support.texts import ISSUE_TEXTS, NO_ATHLETE, QUALITY_NAMES, QualityLevel
from sprintsplit.core.events import EventKind
from sprintsplit.core.kinogram import KinogramStep, Phase, kinogram_steps, phase_angles, time_in_front
from sprintsplit.core.language import Text, tr
from sprintsplit.core.metrics import EVENT_NAMES
from sprintsplit.core.model import SKELETON, Side
from sprintsplit.core.modes import RUN_NAMES, RunMode
from sprintsplit.core.startsteps import StartSteps, start_steps

_TOP = STAGE + 10
_BOTTOM = HEIGHT - 27
_PICTURES = 466.0
"""Width of the part with the pictures."""
_LINE = 11.0
"""Height of a line of text on a picture."""
_number, _angle = MeasurementFormatting.number, MeasurementFormatting.angle
_RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
_MIDDLE = Qt.AlignmentFlag.AlignVCenter


@dataclass(frozen=True)
class _Moment:
    """A picture."""

    frame: int
    title: str
    angles: Sequence[tuple[str, float | None]] = ()


@dataclass
class _Content:
    main: tuple[str, str] | None = None
    """Caption and value of the largest figure."""
    facts: list[tuple[str, str]] = field(default_factory=list)
    figures: list[int] = field(default_factory=list)
    """Frames of the full figures on the stage."""
    feet: list[Foot] = field(default_factory=list)
    moments: list[_Moment] = field(default_factory=list)
    rows: int = 1
    """Of pictures."""


_PHASES = {
    Phase.TOE_OFF: Text("Abdruck", "Push-off"),
    Phase.MAX_VERTICAL: Text("Flug", "Flight"),
    Phase.TOUCHDOWN: Text("Aufsatz", "Touchdown"),
    Phase.FULL_SUPPORT: Text("Stütz", "Support"),
}


def paint_sheet(model: ReviewModel, painter: QPainter, page: QRectF) -> None:
    """Fills `page` (device units). Raises `VideoError`."""
    painter.save()
    draw = Painter(painter, page)
    mode = model.result.manifest.mode
    start = _start(model) if mode is RunMode.BLOCK_START else None
    steps: list[KinogramStep] = []
    if mode is RunMode.TOP_SPEED:
        steps = kinogram_steps(
            model.corrections.events, model.result.athlete.processed, model.corrections.values, 3
        )
    if start is not None and not start.exit_after_contact:
        content = _start_content(model, start)
    else:
        content = _run_content(model, steps)
        if start is not None:  # the keyframes do not fit together: no figures from them
            content.facts, content.feet = [], []
    paint_stage(model, draw, content.figures, content.feet)
    _head(model, draw, content)
    whole = QRectF(MARGIN, _TOP, WIDTH - 2 * MARGIN, _BOTTOM - _TOP)
    _pictures(
        model, draw, content, whole if mode is None else whole.adjusted(0, 0, _PICTURES - whole.width(), 0)
    )
    area = whole.adjusted(_PICTURES + GAP, 0, 0, 0)
    if mode is None:
        pass  # no figures without the kind of run
    elif start is not None:
        _step_table(draw, start, area)
    elif steps:
        _over_foot(model, draw, QRectF(area.left(), area.top(), area.width(), 88))
        _sides(model, draw, area.adjusted(0, 88 + GAP, 0, 0))
    else:
        _figures(draw, figure_table(model.corrections.values, model.corrections.events, mode), area)
    _notes(model, draw, start)
    painter.restore()


# --- What is shown --------------------------------------------------------------------------------------


def _start(model: ReviewModel) -> StartSteps | None:
    corrections = model.corrections
    return start_steps(
        model.measured(), corrections.events, corrections.values, model.calibration,
        model.result.manifest.configuration.metrics, model.result.detections.camera,
    )  # fmt: skip


def _value(model: ReviewModel, metric: str, side: Side | None = None) -> float | None:
    """The mean over the steps; `metric` without the mode."""
    mode = model.result.manifest.mode
    if mode is None:
        return None
    name = f"{mode.value}.{metric}"
    found = [
        v.value for v in model.corrections.values if v.metric == name and (side is None or v.side is side)
    ]
    return statistics.fmean(found) if found else None


def _start_content(model: ReviewModel, start: StartSteps) -> _Content:
    block, steps = start.block, [s for s in start.steps if s.touchdown is not None]
    content = _Content(rows=2)
    speeds = [(n, v) for n, s in enumerate(steps, 1) if (v := s.values.get("velocity")) is not None]
    if speeds:
        n, speed = speeds[-1]
        content.main = (tr(f"Tempo in Schritt {n}", f"Speed in step {n}"), MeasurementFormatting.speed(speed))
    front = block.side

    def mean(name: str, factor: float, decimals: int, unit: str) -> str:
        """Over the steps, with its sign."""
        found = [step.values[name] * factor for step in steps if name in step.values]
        value = round(statistics.fmean(found), decimals) if found else None
        return ("+" if value is not None and value > 0 else "") + _number(value, decimals, unit).replace(
            "\N{NARROW NO-BREAK SPACE}°", "°"
        )

    knees = [_angle(_value(model, "setPosition.knee", side)) for side in (Side.RIGHT, Side.LEFT)]
    content.facts = [
        (tr("Set: Knie R / L", "Set: knee R / L"), " / ".join(knees)),
        (tr("Abdruck Block", "Push-off block"), _angle(block.values.get("takeoffAngle"))),
        (tr("Aufsatz vor KSP ⌀", "Touchdown ahead of CoM ⌀"), mean("touchdownDistance", 100, 0, "cm")),
        (tr("Aufrichtung pro Schritt", "Rise per step"), mean("takeoffChange", 1, 1, "°")),
    ]
    moments = []
    if block.touchdown is not None:  # the set position
        content.figures.append(block.touchdown.frame_index)
        content.feet.append(Foot(block.touchdown.frame_index, front))
        moments.append(_Moment(block.touchdown.frame_index, tr("Set-Position", "Set position")))
    if block.push_off is not None:
        content.figures.append(block.push_off.frame_index)
        angle = [(tr("Abdruckwinkel", "Push-off angle"), block.values.get("takeoffAngle"))]
        moments.append(
            _Moment(block.push_off.frame_index, tr("Block verlassen", "Leaving the blocks"), angle)
        )
    for n, step in enumerate(steps, 1):
        if step.touchdown is None or step.push_off is None:
            continue
        content.figures.append(step.push_off.frame_index)
        content.feet.append(
            Foot(
                step.touchdown.frame_index,
                step.side,
                step.values.get("contactTime"),
                step.values.get("stepLength"),
            )
        )
        shank = [(tr("Unterschenkel", "Shin"), step.values.get("shankAngle"))]
        push = [(tr("Abdruckwinkel", "Push-off angle"), step.values.get("takeoffAngle"))]
        moments.append(
            _Moment(step.touchdown.frame_index, tr(f"Schritt {n} · Aufsatz", f"Step {n} · Touchdown"), shank)
        )
        moments.append(
            _Moment(step.push_off.frame_index, tr(f"Schritt {n} · Abdruck", f"Step {n} · Push-off"), push)
        )
    content.moments = moments[:6]
    return content


def _run_content(model: ReviewModel, steps: Sequence[KinogramStep]) -> _Content:
    corrections = model.corrections
    mode = model.result.manifest.mode
    contacts = corrections.events.contacts()
    content = _Content()
    top = _value(model, "run.topSpeed")
    if top is not None:
        content.main = (tr("Top Speed", "Top speed"), MeasurementFormatting.speed(top))
    facts = (
        (tr("Schrittlänge", "Step length"), _value(model, "step.stepLength"), 1.0, 2, "m"),
        (tr("Frequenz", "Frequency"), _value(model, "step.stepFrequency"), 1.0, 2, "Hz"),
        (tr("Kontaktzeit", "Contact time"), _value(model, "step.contactTime"), 1000.0, 0, "ms"),
    )
    content.facts = [(n, _number(v * factor, d, unit)) for n, v, factor, d, unit in facts if v is not None]
    # A few contacts around the fastest steps: more would make the figures small.
    first = steps[0].step if steps else 0
    shown = contacts[first : steps[-1].landing + 1 if steps else 4]
    lengths = {
        v.step_index: v.value
        for v in corrections.values
        if mode is not None and v.metric == f"{mode.value}.step.stepLength"
    }
    for n, contact in enumerate(shown, first):
        content.figures.append(contact.toe_off.frame_index)
        length = lengths.get(n - 1) if n > first else None
        content.feet.append(Foot(contact.touchdown.frame_index, contact.side, contact.duration, length))
    if steps:
        view = model.measured()
        # The faster one of the steps shown, by its length and frequency.
        speeds = {v.step_index: v.value for v in corrections.values if v.metric == "topSpeed.step.velocity"}
        best = max(steps, key=lambda s: speeds.get(s.step, 0.0))
        landing = contacts[best.landing].side
        for phase, title in _PHASES.items():
            frame = best.frames[phase]
            if phase is Phase.MAX_VERTICAL:  # the middle: the height of the hips tells the top only roughly
                frame = (best.frames[Phase.TOE_OFF] + best.frames[Phase.TOUCHDOWN]) // 2
            angles = phase_angles(view.sequence, view.direction, phase, frame, landing)
            content.moments.append(_Moment(frame, str(title), angles))
    else:
        kinds: set[EventKind] = set()
        for event in corrections.events.of():
            if event.kind not in kinds and all(event.frame_index != m.frame for m in content.moments):
                kinds.add(event.kind)
                name = str(EVENT_NAMES[event.kind]).partition(" (")[0]
                content.moments.append(_Moment(event.frame_index, name))
        content.moments = content.moments[:5]
        if not content.moments:  # nothing marked yet: the run at equal times
            seen_at = [f for f in model.result.athlete.processed.frames if f.pose is not None]
            for k in range(4 if len(seen_at) >= 4 else 0):
                still = seen_at[(2 * k + 1) * len(seen_at) // 8]
                content.moments.append(_Moment(still.index, MeasurementFormatting.time(still.time)))
        if not content.figures:
            content.figures = [m.frame for m in content.moments]
    return content


# --- How it is drawn ------------------------------------------------------------------------------------


def _head(model: ReviewModel, draw: Painter, content: _Content) -> None:
    mode = model.result.manifest.mode
    white = style.ON_NAVY
    kind = tr("Lauf", "Run") if mode is None else str(RUN_NAMES[mode])
    small = font(8, QFont.Weight.Bold)
    pill = QRectF(MARGIN, 18, advance(small, kind) + 18, 16)
    draw.box(pill, "#38ffffff", 8)
    draw.text(pill, kind, small, white, Qt.AlignmentFlag.AlignCenter)
    right = WIDTH - MARGIN
    if content.main is not None:
        caption, value = content.main
        number, _, unit = value.partition("\N{NARROW NO-BREAK SPACE}")
        big, unit_font = font(56, QFont.Weight.ExtraBold, True), font(18, QFont.Weight.Bold, True)
        unit_width = advance(unit_font, unit)
        draw.text(QRectF(right - 80, 54, 80, 24), unit, unit_font, white, Qt.AlignmentFlag.AlignRight)
        number_width = advance(big, number)
        box = QRectF(right - unit_width - 5 - number_width, 16, number_width + 2, 70)
        draw.text(box, number, big, white, _MIDDLE)
        draw.text(QRectF(right - 160, 12, 160, 12), caption, small, FADED, Qt.AlignmentFlag.AlignRight)
        right = box.left() - 26
    value_font = font(17, QFont.Weight.Bold, True)
    for caption, value in reversed(content.facts):
        width = max(advance(value_font, value), advance(font(7), caption))
        draw.text(QRectF(right - width, 43, width + 4, 22), value, value_font, white)
        draw.text(QRectF(right - width, 65, width + 4, 10), caption, font(7), FADED)
        right -= width + 16

    name, imported = model.subject()
    name = name or str(NO_ATHLETE)
    room = min(300.0, right - MARGIN)  # what the figures leave
    title = font(30, QFont.Weight.Bold)
    if (long := advance(title, name)) > room:
        title = font(max(20.0, 30 * room / long), QFont.Weight.Bold)
    shown = QFontMetricsF(title).elidedText(name, Qt.TextElideMode.ElideRight, room * 8)
    draw.text(QRectF(MARGIN, 34, room + 10, 38), shown, title, white, _MIDDLE)
    metadata = model.metadata
    fps = metadata.mean_frame_rate * model.result.manifest.slow_motion_factor
    level = QUALITY_NAMES[QualityLevel.of(model.result.athlete.quality.score)]
    quality = tr(f"Qualität {level}", f"Quality {level}")
    line = f"{day(model, imported)} · {_number(fps, 0, 'fps')} · {quality} · {model.video_path.name}"
    line = QFontMetricsF(font(8)).elidedText(line, Qt.TextElideMode.ElideRight, room * 8)
    draw.text(QRectF(MARGIN + 1, 73, room, 12), line, font(8), FADED)


def _pictures(model: ReviewModel, draw: Painter, content: _Content, area: QRectF) -> None:
    """Raises `VideoError`."""
    if not content.moments:
        draw.box(area, style.SURFACE)
        draw.text(
            area,
            tr("Keine Keyframes", "No keyframes"),
            font(9),
            style.TEXT_MUTED,
            Qt.AlignmentFlag.AlignCenter,
        )
        return
    # Up to four side by side: lower and wider pictures would cut off the head or the feet.
    columns = -(-len(content.moments) // (content.rows if len(content.moments) > 4 else 1))
    rows = -(-len(content.moments) // columns)
    width = (area.width() - (columns - 1) * 6) / columns
    height = (area.height() - (rows - 1) * 6) / rows
    frames = [m.frame for m in content.moments]
    foot = _LINE * (1 + max(len(m.angles) for m in content.moments)) + 9
    cuts = crop(model, frames, width / height, foot / height)
    images = pictures(model, frames, cuts)
    for n, (moment, cut, image) in enumerate(zip(content.moments, cuts, images, strict=True)):
        row, column = divmod(n, columns)
        rect = QRectF(area.left() + column * (width + 6), area.top() + row * (height + 6), width, height)
        _picture(model, draw, rect, moment, cut, image)


def _picture(
    model: ReviewModel, draw: Painter, rect: QRectF, moment: _Moment, cut: QRectF, image: QImage
) -> None:
    """The picture to its edges with the bones on the athlete, title and angles on a shade at its foot."""
    p = draw.p
    path = QPainterPath()
    path.addRoundedRect(rect, 9, 9)
    p.save()
    p.setClipPath(path)
    p.drawImage(rect, _shaded(image, (_LINE * (1 + len(moment.angles)) + 9) / rect.height()))
    pose = model.pose(moment.frame)
    if pose is not None:
        scale, high = rect.width() / cut.width(), model.metadata.upright_height
        for bone in SKELETON:
            a, b = pose.position(bone.start), pose.position(bone.end)
            if a is None or b is None:
                continue
            ends = [
                QPointF(
                    rect.left() + (at.x - cut.left()) * scale, rect.top() + (high - at.y - cut.top()) * scale
                )
                for at in (a, b)
            ]
            color = QColor(COLORS[bone.side])
            color.setAlpha(230)
            p.setPen(QPen(color, 1.1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(*ends)
    p.restore()
    y = rect.bottom() - _LINE * (1 + len(moment.angles)) - 8
    inner = QRectF(rect.left() + 7, y, rect.width() - 14, 12)
    draw.text(inner, moment.title, font(8.5, QFont.Weight.Bold), style.ON_NAVY)
    for label, angle in moment.angles:
        y += _LINE
        inner.moveTop(y + 1)
        draw.text(inner, label, font(6.5), "#c8ffffff", _MIDDLE)
        draw.text(inner, MeasurementFormatting.angle(angle), font(8, QFont.Weight.Bold), style.YELLOW, _RIGHT)


def _shaded(image: QImage, foot: float) -> QImage:
    """`image` dark at its foot, over the share `foot` of its height. Into the pixels: some PDF viewers draw a
    gradient to transparent as opaque."""
    shaded = image.convertToFormat(QImage.Format.Format_RGB32)
    height = float(shaded.height())
    top = height * (1 - 1.5 * foot)
    shade = QLinearGradient(0, top, 0, height)
    for at, alpha in ((0.0, 0), (0.4, 165), (1.0, 235)):
        shade.setColorAt(at, QColor(21, 13, 51, alpha))
    painter = QPainter(shaded)
    painter.fillRect(QRectF(0, top, shaded.width(), height - top), shade)
    painter.end()
    return shaded


def _title(draw: Painter, area: QRectF, text: str) -> None:
    draw.box(area, style.SURFACE)
    draw.text(
        QRectF(area.left() + 12, area.top() + 7, 200, 14), text, font(10, QFont.Weight.Bold), style.TEXT
    )


def _over_foot(model: ReviewModel, draw: Painter, area: QRectF) -> None:
    """Of the mean ground contact of either foot, the time before and after the centre of mass passes over it:
    both bars from the line at which it does."""
    _title(draw, area, tr("Bodenkontakt", "Ground contact"))
    view = model.measured()
    parts: dict[Side, tuple[float, float]] = {}
    for side in Side:
        found = [
            (front, contact.duration - front)
            for contact in model.corrections.events.contacts(side)
            if (front := time_in_front(view.sequence, view.direction, contact, view.cut)) is not None
        ]
        if found:
            parts[side] = (statistics.fmean(f for f, _ in found), statistics.fmean(b for _, b in found))
    if not parts:
        draw.text(
            area,
            tr("Nicht messbar", "Not measurable"),
            font(9),
            style.TEXT_MUTED,
            Qt.AlignmentFlag.AlignCenter,
        )
        return
    left, right = area.left() + 26, area.right() - 12
    ahead, behind = (max(part[k] for part in parts.values()) for k in (0, 1))
    scale = (right - left) / max(ahead + behind, 1e-6)
    line = min(max(left + ahead * scale, left + 60), right - 60)  # room for the captions
    scale = min((line - left) / max(ahead, 1e-6), (right - line) / max(behind, 1e-6))
    small = font(7, QFont.Weight.Bold)
    top = area.top() + 37
    heads = QRectF(line - 150, area.top() + 24, 144, 11)
    draw.text(heads, tr("Fuß vor KSP", "Foot ahead of CoM"), font(7), style.TEXT_MUTED, _RIGHT)
    draw.text(
        heads.translated(156, 0), tr("Fuß hinter KSP", "Foot behind CoM"), font(7), style.TEXT_MUTED, _MIDDLE
    )
    for n, (side, (front, back)) in enumerate(parts.items()):
        y = top + n * 23
        letter = QRectF(area.left() + 12, y, 12, 20)
        name = "L" if side is Side.LEFT else "R"
        draw.text(letter, name, font(8, QFont.Weight.Bold), side_color(side), _MIDDLE)
        pale = QColor(COLORS[side])
        mixed = [round(c * 0.38 + 255 * 0.62) for c in (pale.red(), pale.green(), pale.blue())]
        before = QRectF(line - front * scale, y, front * scale, 20)
        after = QRectF(line, y, back * scale, 20)
        draw.box(before, side_color(side), 3)
        draw.box(after, QColor(*mixed).name(), 3)
        whole = front + back
        for rect, seconds in ((before, front), (after, back)):
            text = _number(seconds * 1000, 0, "ms")
            if whole > 0 and advance(small, f"{text} · 100 %") + 6 <= rect.width():
                text += f" · {_number(seconds / whole * 100, 0, '%')}"
            if advance(small, text) + 2 <= rect.width():
                draw.text(rect, text, small, style.TEXT, Qt.AlignmentFlag.AlignCenter)
    draw.p.setPen(QPen(QColor(style.TEXT), 1.4))
    draw.p.drawLine(QPointF(line, area.top() + 25), QPointF(line, top + len(parts) * 23))


_SIDE_ROWS = (
    (Text("Kontaktzeit (ms)", "Contact time (ms)"), "step.contactTime", 1000, 0),
    (Text("Flugzeit (ms)", "Flight time (ms)"), "step.flightTime", 1000, 0),
    (Text("Schrittlänge (m)", "Step length (m)"), "step.stepLength", 1, 2),
    (Text("Frequenz (Hz)", "Frequency (Hz)"), "step.stepFrequency", 1, 2),
    (Text("Schrittlänge / Größe", "Step length / height"), "step.stepLengthRelative", 1, 2),
    (Text("Aufsetzen vor KSP (cm)", "Touchdown ahead of CoM (cm)"), "step.touchdownDistance", 100, 0),
)


def _sides(model: ReviewModel, draw: Painter, area: QRectF) -> None:
    """Left against right over every step of the clip."""
    _title(draw, area, tr("Links / Rechts", "Left / right"))
    left, right = area.left() + 12, area.right() - 12
    columns = (right - 84, right - 42, right)
    head = QRectF(0, area.top() + 8, 40, 12)
    bold = font(8, QFont.Weight.Bold)
    names = (("L", side_color(Side.LEFT)), ("R", side_color(Side.RIGHT)), ("Diff.", style.TEXT_MUTED))
    for x, (name, color) in zip(columns, names, strict=True):
        draw.text(head.translated(x - 40, 0), name, bold, color, _RIGHT)
    top = area.top() + 24
    height = (area.bottom() - 4 - top) / len(_SIDE_ROWS)
    for n, (label, metric, factor, decimals) in enumerate(_SIDE_ROWS):
        y = top + n * height
        draw.line(left, right, y)
        draw.text(QRectF(left, y, 150, height), str(label), font(8), style.TEXT, _MIDDLE)
        a, b = _value(model, metric, Side.LEFT), _value(model, metric, Side.RIGHT)
        mean = None if a is None or b is None else (abs(a) + abs(b)) / 2
        share = None if a is None or b is None or not mean else abs(a - b) / mean * 100
        cells = [_number(None if v is None else v * factor, decimals) for v in (a, b)]
        cells.append(_number(share, 0, "%"))
        for x, cell, color in zip(columns, cells, (style.TEXT, style.TEXT, style.TEXT_MUTED), strict=True):
            draw.text(QRectF(x - 40, y, 40, height), cell, bold, color, _RIGHT)


_STEP_ROWS: tuple[tuple[Text, str, float, int, bool], ...] = (
    # label, name in `StartColumn.values`, factor, decimals, signed
    (Text("Tempo KSP (m/s)", "Speed of CoM (m/s)"), "velocity", 1, 2, False),
    (Text("Schrittlänge (m)", "Step length (m)"), "stepLength", 1, 2, False),
    (Text("Frequenz (Hz)", "Frequency (Hz)"), "stepFrequency", 1, 2, False),
    (Text("Flugzeit (ms)", "Flight time (ms)"), "flightTime", 1000, 0, False),
    (Text("Kontaktzeit (ms)", "Contact time (ms)"), "contactTime", 1000, 0, False),
    (
        Text("Fuß vor (+) / hinter KSP (cm)", "Foot ahead (+) / behind CoM (cm)"),
        "touchdownDistance",
        100,
        0,
        True,
    ),
    (Text("Fußtempo zum KSP (m/s)", "Foot speed to CoM (m/s)"), "footSpeed", 1, 2, True),
    (Text("Max. Kniestreckung (°)", "Max. knee extension (°)"), "maxKnee", 1, 0, False),
    (Text("Abdruckwinkel (°)", "Push-off angle (°)"), "takeoffAngle", 1, 0, False),
)


def _step_table(draw: Painter, start: StartSteps, area: QRectF) -> None:
    _title(draw, area, tr("Schritt für Schritt", "Step by step"))
    left, right = area.left() + 12, area.right() - 12
    columns = (start.block, *start.steps)
    bold = font(8, QFont.Weight.Bold)
    step = 40.0
    xs = [right - (len(columns) - 1 - n) * step for n in range(len(columns))]
    for n, (column, x) in enumerate(zip(columns, xs, strict=True)):
        name = "Block" if n == 0 else str(n)
        color = style.TEXT_MUTED if n == 0 or column.side is None else side_color(column.side)
        draw.text(QRectF(x - step, area.top() + 8, step, 12), name, bold, color, _RIGHT)
    top = area.top() + 24
    if start.exit_after_contact:
        text = tr(
            "Keine Schrittwerte: Blockaustritt und erste Kontakte passen nicht zusammen. Bitte die "
            "Keyframes prüfen.",
            "No step values: block exit and first contacts do not fit together. Please check the keyframes.",
        )
        draw.text(QRectF(left, top + 6, right - left, 80), text, font(9), style.TEXT_STRONG, wrap=True)
        return
    height = (area.bottom() - 4 - top) / len(_STEP_ROWS)
    for row, (label, name, factor, decimals, signed) in enumerate(_STEP_ROWS):
        y = top + row * height
        draw.line(left, right, y)
        draw.text(QRectF(left, y, 160, height), str(label), font(7.5), style.TEXT, _MIDDLE)
        for n, (column, x) in enumerate(zip(columns, xs, strict=True)):
            value = column.values.get(name)
            if n == 0 and value is None:  # the block has no flight or touchdown
                continue
            text = _number(None if value is None else value * factor, decimals)
            if signed and value is not None and round(value * factor, decimals) > 0:
                text = f"+{text}"
            draw.text(QRectF(x - step, y, step, height), text, bold, style.TEXT, _RIGHT)


def _figures(draw: Painter, table: FigureTable, area: QRectF) -> None:
    """The figures of the review where there is no whole step or no block exit."""
    _title(draw, area, tr("Kennzahlen", "Metrics"))
    left, right = area.left() + 12, area.right() - 12
    if not table.rows:
        box = QRectF(left, area.top() + 26, right - left, 40)
        text = tr("Keine Keyframes, daher keine Kennzahlen.", "No keyframes, so no metrics.")
        draw.text(box, text, font(8.5), style.TEXT_MUTED, wrap=True)
        return
    columns = len(table.header) - 1
    step = min(46.0, (right - left - 125) / columns)
    size = 8.0 if step >= 34 else 6.5
    height = min(24.0, (area.height() - 28) / len(table.rows))
    for row, cells in enumerate([table.header, *table.rows]):
        y = area.top() + (8 if row == 0 else 24 + (row - 1) * height)
        if row:
            draw.line(left, right, y)
            draw.text(QRectF(left, y, 150, height), cells[0], font(7.5), style.TEXT, _MIDDLE)
        for n, cell in enumerate(cells[1:]):
            box = QRectF(right - (columns - n) * step, y, step, height if row else 12)
            short = cell.removeprefix(tr("Schritt ", "Step ")) if row == 0 and step < 46 else cell
            draw.text(
                box, short, font(size, QFont.Weight.Bold), style.TEXT if row else style.TEXT_MUTED, _RIGHT
            )


def _notes(model: ReviewModel, draw: Painter, start: StartSteps | None) -> None:
    parts = []
    if model.measured().metric:
        parts.append(
            tr(
                "Figuren maßstäblich, Linien alle 1 m",
                "Figures to scale, lines every 1 m",
            )
        )
    else:
        parts.append(tr("Figuren ohne Maßstab nebeneinander.", "Figures side by side, not to scale."))
    parts.append(tr("KSP = Körperschwerpunkt.", "CoM = centre of mass."))
    if start is not None:
        parts.append(
            tr(
                "Schritt = Flug bis zum Aufsatz und der Kontakt danach.",
                "Step = flight up to the touchdown and the contact after it.",
            )
        )
    parts.append(calibration_footnote(model))
    if model.result.manifest.mode is None:
        parts.append(
            tr(
                "Keine Art des Laufs gewählt, daher keine Kennzahlen.",
                "No type of run chosen, so no metrics.",
            )
        )
    parts += [str(ISSUE_TEXTS[issue]) for issue in model.result.athlete.quality.issues]
    box = QRectF(MARGIN, _BOTTOM + 5, WIDTH - 2 * MARGIN - 130, 20)
    draw.text(box, " ".join(parts), font(6.2), style.TEXT_MUTED, wrap=True)
    made = QRectF(WIDTH - MARGIN - 125, _BOTTOM + 5, 125, 10)
    text = f"SprintSplit · {day_text(datetime.now())}"
    draw.text(made, text, font(6.5, QFont.Weight.Bold), style.TEXT_SUBTLE, Qt.AlignmentFlag.AlignRight)
