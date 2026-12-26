"""The values of an analysis that the golden test compares (`expected.json`), and their comparison.

Holds what the user sees and later stages build on: the chosen athlete, the recording quality, and per frame
the processed positions of the main joints and the main angles. Values are rounded so that the file stays
readable and its diff small. See `tests/fixtures/README.md`.
"""

import json
from pathlib import Path
from typing import Any

from sprintsplit.core.calibration import Calibration
from sprintsplit.core.compute import summarize
from sprintsplit.core.configuration import AnalysisConfiguration
from sprintsplit.core.kinematics import JointAngles, RunningDirection
from sprintsplit.core.metrics import METRICS, Unit
from sprintsplit.core.model import Joint, Side
from sprintsplit.core.modes import RunMode
from sprintsplit.pipeline.pipeline import Pipeline
from sprintsplit.pipeline.result import AnalysisResult
from sprintsplit.pipeline.source import DetectionsPoseSource
from sprintsplit.storage.repository import CALIBRATION, DETECTIONS, AnalysisRepository

type Snapshot = dict[str, Any]

FIXTURES = Path(__file__).parent.parent / "fixtures"
JOINTS = (Joint.ROOT, Joint.NECK, Joint.LEFT_KNEE, Joint.RIGHT_KNEE, Joint.LEFT_ANKLE, Joint.RIGHT_ANKLE)
POSITION, ANGLE, RATIO, TIME = 0.5, 0.5, 0.001, 2e-6
EVENT_TIME, METRIC = 0.001, 0.005
"""Tolerances: pixels, degrees, share 0..1, seconds. Below them a difference is numerical noise.

Times are stored to 1 µs, so a change of the last digit alone (rounding) must still pass."""


def fixture_names() -> list[str]:
    return sorted(p.parent.name for p in FIXTURES.glob("*/detections.json"))


def run(name: str, configuration: AnalysisConfiguration | None = None) -> Snapshot:
    """The pipeline on the stored detections, with the athlete picked in `metadata.json` (if any)."""
    folder = FIXTURES / name
    detections = AnalysisRepository.decode(DETECTIONS, (folder / "detections.json").read_bytes())
    metadata_file = folder / "metadata.json"
    metadata = json.loads(metadata_file.read_text()) if metadata_file.exists() else {}
    requested = metadata.get("requestedMode")  # chosen by hand
    mode = None if requested is None else RunMode(requested)
    result = Pipeline(configuration).analyze(DetectionsPoseSource(detections), mode=mode)
    if (track_id := metadata.get("athleteTrackID")) is not None:  # picked by hand
        result = Pipeline(configuration).recompute(result, track_id=track_id)
    file = folder / CALIBRATION.file_name
    calibration = AnalysisRepository.decode(CALIBRATION, file.read_bytes()) if file.exists() else None
    return snapshot(result, calibration)


def _number(value: float, decimals: int) -> float | int:
    """Rounded to `decimals`; whole numbers as integers, as in the stored expected values."""
    rounded = round(value, decimals)
    return int(rounded) if rounded.is_integer() else rounded


def snapshot(result: AnalysisResult, calibration: Calibration | None = None) -> Snapshot:
    """The pipeline version is informational only."""
    athlete = result.athlete
    q = athlete.quality
    # Like the review screen: without a detected direction, angles are measured rightward.
    direction = athlete.direction or RunningDirection.RIGHTWARD
    frames = []
    for frame in athlete.processed:
        joints = {j.value: [_number(p.x, 2), _number(p.y, 2)] for j in JOINTS if (p := frame.position(j))}
        angles: dict[str, float | int] = {}
        if frame.pose is not None:
            a = JointAngles(frame.pose, direction)
            values = {
                "leftKnee": a.knee(Side.LEFT),
                "rightKnee": a.knee(Side.RIGHT),
                "leftHip": a.hip(Side.LEFT),
                "rightHip": a.hip(Side.RIGHT),
                "leftShank": a.shank(Side.LEFT),
                "rightShank": a.shank(Side.RIGHT),
                "trunkLean": a.trunk_lean(),
            }
            angles = {k: _number(v, 2) for k, v in values.items() if v is not None}
        frames.append(
            {"angles": angles, "index": frame.index, "joints": joints, "time": _number(frame.time, 6)}
        )
    return {
        "pipelineVersion": result.manifest.pipeline_version,
        "mode": result.manifest.mode.value if result.manifest.mode else None,
        "events": [
            [e.kind.value, e.side.value if e.side else None, _number(e.time, 4)] for e in result.events.events
        ],
        "metrics": {s.metric: _number(s.mean, 3) for s in summarize(result.metrics(calibration=calibration))},
        "trackID": athlete.track_id,
        "direction": athlete.direction.value if athlete.direction else None,
        "quality": {
            "coverage": _number(q.coverage, 4),
            "failedFrameRatio": _number(q.failed_frame_ratio, 4),
            "issues": [i.value for i in q.issues],
            "meanConfidence": _number(q.mean_confidence, 4),
            "score": _number(q.score, 4),
        },
        "frames": frames,
    }


def encode(s: Snapshot) -> str:
    """JSON with one frame per line, so that a changed frame shows up as one changed line."""

    def compact(value: object) -> str:
        return json.dumps(value, separators=(",", ":"), sort_keys=True)

    head = [
        f'  "{key}": {compact(s[key])},'
        for key in ("pipelineVersion", "trackID", "direction", "quality", "mode", "events", "metrics")
    ]
    frames = ",\n".join("    " + compact(f) for f in s["frames"])
    return "\n".join(["{", *head, '  "frames": [', frames, "  ]", "}"]) + "\n"


def differences(expected: Snapshot, actual: Snapshot) -> list[str]:
    """The values of `actual` that differ from `expected` beyond the tolerances, one message each."""
    result: list[str] = []

    def exact(path: str, e: object, a: object) -> None:
        if e != a:
            result.append(f"{path}: expected {e}, got {a}")

    def near(path: str, e: float, a: float, tolerance: float) -> None:
        if abs(e - a) > tolerance:
            result.append(f"{path}: expected {e:.3f}, got {a:.3f} (Δ {a - e:.3f}, tolerance {tolerance})")

    for key in ("trackID", "direction", "mode"):
        exact(key, expected[key], actual[key])
    ee, ae = expected["events"], actual["events"]
    exact("events", [e[:2] for e in ee], [a[:2] for a in ae])
    for i, (e, a) in enumerate(zip(ee, ae, strict=False)):
        near(f"events[{i}].time", e[2], a[2], EVENT_TIME)
    em, am = expected["metrics"], actual["metrics"]
    exact("metrics", sorted(em), sorted(am))
    for name in sorted(em.keys() & am.keys()):
        angle = METRICS[name].unit is Unit.DEGREES
        near(f"metrics.{name}", em[name], am[name], ANGLE if angle else METRIC)
    eq, aq = expected["quality"], actual["quality"]
    exact("quality.issues", eq["issues"], aq["issues"])
    for key in ("score", "coverage", "meanConfidence", "failedFrameRatio"):
        near(f"quality.{key}", eq[key], aq[key], RATIO)
    exact("frames.count", len(expected["frames"]), len(actual["frames"]))
    for ef, af in zip(expected["frames"], actual["frames"], strict=False):
        frame = f"frames[{ef['index']}]"
        exact(f"{frame}.index", ef["index"], af["index"])
        near(f"{frame}.time", ef["time"], af["time"], TIME)
        for name in sorted(ef["joints"].keys() | af["joints"].keys()):
            ep, ap = ef["joints"].get(name), af["joints"].get(name)
            if ep is None or ap is None:
                exact(f"{frame}.joints.{name}", _or_missing(ep), _or_missing(ap))
            else:
                near(f"{frame}.joints.{name}.x", ep[0], ap[0], POSITION)
                near(f"{frame}.joints.{name}.y", ep[1], ap[1], POSITION)
        for name in sorted(ef["angles"].keys() | af["angles"].keys()):
            ev, av = ef["angles"].get(name), af["angles"].get(name)
            if ev is None or av is None:
                exact(f"{frame}.angles.{name}", _or_missing(ev), _or_missing(av))
            else:
                near(f"{frame}.angles.{name}", ev, av, ANGLE)
    return result


def _or_missing(value: object) -> object:
    return "missing" if value is None else value  # 0 is a value, not a missing one


def report(found: list[str], fixture: str, limit: int = 25) -> str:
    lines = [
        f"Fixture {fixture}: {len(found)} values differ from expected.json",
        *(f"  {d}" for d in found[:limit]),
    ]
    if len(found) > limit:
        lines.append(f"  … and {len(found) - limit} more")
    lines.append(
        "If the change is intended, rewrite the expected values with "
        "`UPDATE_GOLDEN=1 uv run pytest tests/golden` and check the diff."
    )
    return "\n".join(lines)
