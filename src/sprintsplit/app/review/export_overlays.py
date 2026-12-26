"""What the video exports draw on every frame of the analysed part, as the review shows it now."""

from __future__ import annotations

from dataclasses import replace

from sprintsplit.app.review.model import ReviewModel
from sprintsplit.app.review.side_view import Stage, follow, start_line
from sprintsplit.app.review.video_export import Overlay
from sprintsplit.app.support.errors import UserFacingError
from sprintsplit.app.support.formatting import MeasurementFormatting
from sprintsplit.core.events import EventKind
from sprintsplit.core.language import tr
from sprintsplit.core.metrics import EVENT_NAMES, METRICS, SIDE_NAMES


def _captions(model: ReviewModel) -> list[tuple[str, bool]]:
    """For every frame of the analysed part, the caption of the video export and whether it is a
    keyframe: keyframes are named and each step carries its times."""
    events = model.corrections.events
    contacts = events.contacts()
    values = model.corrections.values
    steps: list[str] = []
    for i, contact in enumerate(contacts):
        side = "" if contact.side is None else f" ({SIDE_NAMES[contact.side]})"
        # The contact time is shown at the toe-off (`keyframe_figures`).
        times = [
            f"{METRICS[v.metric].name} {MeasurementFormatting.time(v.value)}"
            for v in values
            if v.step_index == i and v.metric.endswith(".step.flightTime")
        ]
        steps.append(" · ".join([tr(f"Schritt {i + 1}{side}", f"Step {i + 1}{side}"), *times]))
    captions: list[tuple[str, bool]] = []
    for index in range(model.first, model.end):
        names = [
            str(EVENT_NAMES[e.kind]) + ("" if e.side is None else f" {SIDE_NAMES[e.side]}")
            for e in events.events
            if e.frame_index == index
        ]
        started = [i for i, c in enumerate(contacts) if c.touchdown.frame_index <= index]
        caption = [steps[started[-1]]] if started else []
        caption += [", ".join(names)] if names else []
        captions.append(("\n".join(caption), bool(names)))
    return captions


def video_overlays(model: ReviewModel) -> list[Overlay]:
    """Of every frame of the analysed part, as shown now, for the video export."""
    result = []
    for index, (caption, keyframe) in zip(range(model.first, model.end), _captions(model), strict=True):
        # The rings belong to correcting; the step's figures to the exported keyframes.
        marks = replace(model.marks(index), corrected=(), figures=model.keyframe_figures(index))
        pose, center = model.pose(index), model.center_of_mass(index)
        result.append(Overlay(pose, center, marks, caption, keyframe))
    return result


def side_overlays(
    model: ReviewModel, short_side: int | None = None
) -> tuple[Stage, list[Overlay], list[float]]:
    """The analysed part as the stick figure alone, seen exactly from the side on the athlete's plane
    (by a camera running along), with the same keyframes, angles, speed and captions as `overlays`; and
    the times of the frames. Raises `UserFacingError` without a calibration that tells the camera."""
    view = model.measured()
    if not view.metric:
        raise UserFacingError(
            tr(
                "Die Seitenansicht braucht eine Kalibrierung aus Hütchen oder Bahnlinien.",
                "The side view needs a calibration from cones or lane lines.",
            )
        )
    frames = view.sequence.frames[model.first : model.end]
    if not frames:
        raise UserFacingError(
            tr(
                "Für die Seitenansicht gibt es keine Posen im analysierten Teil.",
                "There are no poses for the side view in the analysed part.",
            )
        )
    part = replace(view.sequence, frames=frames)
    # The times of the keyframes' frames: an event may lie between two.
    keyframes = [
        view.sequence.frames[e.frame_index].time
        for e in model.corrections.events.events
        if e.frame_index < len(view.sequence)
    ]
    sign = round(view.direction.sign)
    # 0 m on the start line, just ahead of the hands in the set position.
    set_position = next(
        (
            e
            for e in model.corrections.events.of(EventKind.SET_POSITION)
            if e.frame_index < len(view.sequence)
        ),
        None,
    )
    start = (
        None
        if set_position is None
        else start_line(view.sequence.frames[set_position.frame_index].pose, sign)
    )
    stage = follow(part, view.mirrored, sign, short_side, keyframes, start=start)
    result = []
    # The poses may end before the analysed part does (frames that could not be decoded).
    for position, (caption, keyframe) in enumerate(_captions(model)[: len(frames)]):
        pose = stage.poses[position]
        center = None if pose is None or not model.options.center_of_mass else model.body.center_of_mass(pose)
        marks = replace(
            model.marks(model.first + position, stage),
            corrected=(),
            figures=model.keyframe_figures(model.first + position),
        )
        result.append(
            Overlay(
                stage.pose(pose, position),
                None if center is None else stage.point(center, position),
                marks,
                caption,
                keyframe,
            )
        )
    return stage, result, [f.time for f in frames]
