"""The key figures of every finished analysis of one athlete, computed from the stored results as the
dashboard does; nothing is stored for it."""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from sprintsplit.app.library.model import LibraryModel
from sprintsplit.app.results.model import length_doubt, metric_label
from sprintsplit.app.support.errors import report
from sprintsplit.core.errors import CoreError
from sprintsplit.core.language import tr
from sprintsplit.core.metrics import METRICS
from sprintsplit.core.modes import RunMode
from sprintsplit.pipeline.result import load_calibration, load_overrides, load_result
from sprintsplit.storage.errors import StorageError
from sprintsplit.storage.library import AnalysisStatus

type Figure = tuple[str, int | None]
"""A metric and the step of the start (0 = first contact), or `None` for the mean over all values."""

_START_STEPS = 3
HISTORY_FIGURES: dict[RunMode, tuple[Figure, ...]] = {
    # The steps of a start one by one: a mean over them depends on how many the clip holds.
    RunMode.BLOCK_START: (
        ("blockStart.frontBlockExit.takeoffAngle", None),
        *(
            (f"blockStart.{name}", step)
            for name in ("toeOff.takeoffAngle", "step.takeoffChange", "step.contactTime")
            for step in range(_START_STEPS)
        ),
    ),
    RunMode.TOP_SPEED: (
        ("topSpeed.run.topSpeed", None),
        *(
            (f"topSpeed.step.{name}", None)
            for name in ("contactTime", "flightTime", "stepFrequency", "stepLength", "velocity")
        ),
    ),
}
"""What is followed over time, per mode."""


def figure_label(figure: Figure) -> str:
    metric, step = figure
    name = metric_label(METRICS[metric])
    return name if step is None else tr(f"{name} – Schritt {step + 1}", f"{name} – step {step + 1}")


@dataclass(frozen=True)
class HistoryPoint:
    analysis_id: str
    imported: datetime
    """When the video was imported; the day it was filmed is not stored."""
    video: str
    mode: RunMode
    values: dict[Figure, float]
    """Of `HISTORY_FIGURES`; lengths only with a calibration that can be trusted."""


def athlete_history(model: LibraryModel, athlete_id: str) -> tuple[list[HistoryPoint], list[str]]:
    """The points, oldest first, and why analyses are missing. Raises `UserFacingError`."""
    try:
        athlete = model.library.athlete(athlete_id)
        records = [r for r in model.library.analyses() if r.athlete_id == athlete_id]
    except StorageError as e:
        raise report(e, f"Reading the history of {athlete_id}") from e
    points, skipped = [], []
    for record in sorted(records, key=lambda r: r.created_at):
        name = record.video_path.name
        if record.status is not AnalysisStatus.READY or model.queue.is_active(record.id):
            skipped.append(tr(f"{name}: noch nicht fertig berechnet.", f"{name}: not calculated yet."))
            continue
        if model.is_outdated(record):
            skipped.append(
                tr(f"{name}: veraltet, bitte neu berechnen.", f"{name}: outdated, please recalculate.")
            )
            continue
        try:
            result = load_result(model.repository, record.id, people=False)
            calibration = load_calibration(model.repository, record.id)
            overrides = load_overrides(model.repository, record.id)
            values = result.metrics(overrides, calibration, athlete.height_meters)
        except (CoreError, StorageError) as e:
            skipped.append(f"{name}: {report(e, f'Reading analysis {record.id}').message}")
            continue
        mode = result.manifest.mode
        if mode is None:
            skipped.append(
                tr(f"{name}: Art der Aufnahme nicht erkannt.", f"{name}: type of run not recognised.")
            )
            continue
        doubt = length_doubt(result.athlete.quality, calibration)
        if doubt and mode is RunMode.TOP_SPEED and calibration is not None:
            skipped.append(
                tr(
                    f"{name}: Längen und Geschwindigkeit fehlen, {doubt}.",
                    f"{name}: lengths and speed are missing, {doubt}.",
                )
            )
        numbered = result.effective_events(overrides).start_contacts()
        means = {}
        for metric, step in HISTORY_FIGURES[mode]:
            found = [
                v.value
                for v in values
                if v.metric == metric and (step is None or (v.step_index == step and step < numbered))
            ]
            if found and not (doubt and METRICS[metric].needs_calibration):
                means[metric, step] = statistics.fmean(found)
        points.append(HistoryPoint(record.id, record.created_at, name, mode, means))
    return points, skipped


def shown_figures(points: Sequence[HistoryPoint], mode: RunMode) -> list[Figure]:
    """Those of `mode` with at least one value."""
    return [f for f in HISTORY_FIGURES[mode] if any(f in p.values for p in points if p.mode is mode)]
