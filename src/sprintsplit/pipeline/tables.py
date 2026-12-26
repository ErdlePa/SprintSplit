"""Export of one analysis for spreadsheets and scripts: two CSV tables and everything as JSON.

Values are written as computed (four decimals), not rounded for display. Times are real seconds, positions
pixels of the upright image with y up. Steps are counted from 1 in the CSV, as in the app; `stepIndex` in
the JSON counts from 0.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from sprintsplit import __version__
from sprintsplit.core.calibration import Calibration, CalibrationSource
from sprintsplit.core.events import EventSet
from sprintsplit.core.kinematics import JointAngles, RunningDirection
from sprintsplit.core.language import Text, tr
from sprintsplit.core.metrics import METRICS, SIDE_NAMES, MetricValue, Unit
from sprintsplit.core.model import Joint, PoseCandidate, Side
from sprintsplit.pipeline.result import (
    AnalysisResult,
    load_calibration,
    load_overrides,
    load_pose_overrides,
    load_result,
)
from sprintsplit.storage.errors import FileAccessError
from sprintsplit.storage.repository import AnalysisRepository

EXPORT_VERSION = 1
"""Of the JSON export; raise it when a field changes its meaning or disappears."""

_UNITS = {
    Unit.DEGREES: "°",
    Unit.SECONDS: "s",
    Unit.STEPS_PER_SECOND: "Hz",
    Unit.RATIO: Text("Anteil", "share"),
    Unit.METERS: "m",
    Unit.METERS_PER_SECOND: "m/s",
}
_ON_THE_GROUND = {j(s) for j in (Joint.ankle, Joint.heel, Joint.big_toe, Joint.small_toe) for s in Side}
"""A calibration of the ground gives metres for these only; the joints above it are not on that plane."""
_ANGLES = (
    ("elbow", JointAngles.elbow),
    ("knee", JointAngles.knee),
    ("hip", JointAngles.hip),
    ("ankle", JointAngles.ankle),
    ("shank", JointAngles.shank),
    ("thigh", JointAngles.thigh),
)


_FILES = (
    Text("kennzahlen.csv", "metrics.csv"),
    Text("zeitreihen.csv", "time-series.csv"),
    Text("analyse.json", "analysis-data.json"),
)
"""None is called like a file of the analysis folder (`analysis.json`), which may be the target too."""


@dataclass(frozen=True)
class Dialect:
    delimiter: str
    decimal: str


INTERNATIONAL = Dialect(",", ".")
GERMAN = Dialect(";", ",")
"""What a spreadsheet with German settings opens as it is."""


def export_analysis(
    analysis: Path, target: Path, dialect: Dialect = INTERNATIONAL, body_height: float | None = None
) -> None:
    """Writes the metrics, the time series and all as JSON (`_FILES`) of the analysis folder `analysis` into
    `target`, replacing an earlier export there in either language; raises `StorageError`."""
    analysis = analysis.resolve()
    repository, analysis_id = AnalysisRepository(analysis.parent), analysis.name
    result = load_result(repository, analysis_id)
    overrides = load_overrides(repository, analysis_id)
    pose_overrides = load_pose_overrides(repository, analysis_id)
    calibration = load_calibration(repository, analysis_id)
    metrics = result.metrics(overrides, calibration, body_height)
    payload = {
        "appVersion": __version__,
        "manifest": result.manifest.to_dict(),
        "detections": result.detections.to_dict(),
        "athlete": result.athlete.to_dict(),
        "events": result.events.to_dict(),
        "eventOverrides": overrides.to_dict(),
        "poseOverrides": pose_overrides.to_dict(),
        "effectiveEvents": result.effective_events(overrides).to_dict(),
        "calibration": None if calibration is None else calibration.to_dict(),
        "metrics": [m.to_dict() for m in metrics],
    }
    try:
        target.mkdir(parents=True, exist_ok=True)
        # All three are written before any is replaced, so that a failure leaves no mix of old and new.
        files = [target / str(name) for name in _FILES]
        pending = [f.with_name(f".{f.name}.pending") for f in files]
        shaky = result.athlete.quality.camera_lost(calibration)
        events = result.effective_events(overrides)
        _write_csv(pending[0], _metric_rows(metrics, calibration, shaky), dialect)
        _write_csv(pending[1], _series_rows(result, calibration, events, shaky), dialect)
        content = json.dumps({"schemaVersion": EXPORT_VERSION, "payload": payload})
        pending[2].write_text(content, encoding="utf-8")
        for written, file in zip(pending, files, strict=True):
            written.replace(file)
        for name in _FILES:
            for old in {target / name.german, target / name.english} - {*files}:
                old.unlink(missing_ok=True)
    except OSError as e:
        raise FileAccessError(f"cannot export to {target}: {e}") from e


def _write_csv(path: Path, rows: Iterable[Sequence[object]], dialect: Dialect) -> None:
    def cell(value: object) -> object:
        if isinstance(value, float):
            return f"{value:.4f}".replace(".", dialect.decimal)
        return "" if value is None else value

    # With a byte order mark Excel reads the file as UTF-8.
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f, delimiter=dialect.delimiter).writerows([cell(v) for v in row] for row in rows)


def _metric_rows(
    metrics: Sequence[MetricValue], calibration: Calibration | None, shaky: bool
) -> Iterable[Sequence[object]]:
    yield (
        tr("Kennzahl", "Metric"),
        "Name",
        tr("Seite", "Side"),
        tr("Schritt", "Step"),
        tr("Wert", "Value"),
        tr("Einheit", "Unit"),
        tr("Unsicherheit", "Uncertainty"),
        tr("Hinweis", "Note"),
    )
    for value in metrics:
        definition = METRICS[value.metric]
        calibrated = definition.needs_calibration
        notes = []
        if calibrated and calibration is not None and calibration.source is CalibrationSource.BODY_HEIGHT:
            notes.append(tr("aus der Körpergröße geschätzt", "estimated from the body height"))
        if calibrated and shaky:
            notes.append(tr("unzuverlässig, die Kamera bewegt sich", "unreliable, the camera moves"))
        yield (
            value.metric,
            definition.name,
            None if value.side is None else SIDE_NAMES[value.side],
            None if value.step_index is None else value.step_index + 1,
            float(value.value),
            _UNITS[definition.unit],
            float(value.uncertainty),
            "; ".join(notes) or None,
        )


def _series_rows(
    result: AnalysisResult, calibration: Calibration | None, events: EventSet, shaky: bool
) -> Iterable[Sequence[object]]:
    """One row per analysed video frame: every joint in pixels (and metres), then the angles.

    A calibration of the ground maps what touches the ground: feet get metres only during their contacts."""
    athlete = result.athlete
    direction = athlete.direction or RunningDirection.RIGHTWARD  # like the review screen
    mapped: set[Joint] = set()
    ground_only = False
    if calibration is not None:
        ground_only = calibration.is_plane
        mapped = _ON_THE_GROUND if ground_only else set(Joint)
    camera = result.detections.camera
    if calibration is not None and calibration.fails_panning(camera):
        calibration, mapped = None, set()
    # The calibration holds for the picture of its frame.
    back = calibration.carried(camera, calibration.frame_index) if calibration and ground_only else None
    reach = None if calibration is None else calibration.reach
    to_world = None if calibration is None else calibration.mapper()
    covers = None if calibration is None else calibration.coverage()
    contacts = events.contacts()
    metres = tr("m unsicher", "m uncertain") if shaky else "m"
    header = [tr("Bild", "Frame"), tr("Zeit s", "Time s")]
    for joint in Joint:
        header += [f"{joint.value} x px", f"{joint.value} y px"]
        if joint in mapped:
            header += [f"{joint.value} x {metres}", f"{joint.value} y {metres}"]
    header += [f"{name} {SIDE_NAMES[side]} °" for name, _ in _ANGLES for side in Side]
    header += ["trunkLean °", "thighSeparation °"]
    yield header

    def joints(pose: PoseCandidate | None, time: float, index: int) -> Iterable[float | None]:
        standing = {c.side for c in contacts if c.touchdown.time <= time < c.toe_off.time}
        for joint in Joint:
            point = None if pose is None else pose.position(joint)
            yield from (None, None) if point is None else (float(point.x), float(point.y))
            if joint not in mapped:
                continue
            assert covers is not None
            assert to_world is not None
            world = None
            if point is not None and back is not None:
                point = back(point, index)
            if reach is not None and not reach[0] <= index <= reach[1]:
                point = None
            if point is not None and covers(point) and (not ground_only or joint.side in standing):
                world = to_world(point)
            yield from (None, None) if world is None else (float(world.x), float(world.y))

    first, end = result.detections.analysed_range or (0, len(athlete.processed.frames))
    for frame in athlete.processed.frames[first:end]:
        angles: list[float | None] = [None] * (2 * len(_ANGLES) + 2)
        if frame.pose is not None:
            measured = JointAngles(frame.pose, direction)
            angles = [measure(measured, side) for _, measure in _ANGLES for side in Side]
            angles += [measured.trunk_lean(), measured.thigh_separation()]
        yield [frame.index, float(frame.time), *joints(frame.pose, frame.time, frame.index), *angles]
