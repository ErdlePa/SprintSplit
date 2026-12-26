import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

import sprintsplit
from sprintsplit import cli
from sprintsplit.core.athlete import AthletePoses
from sprintsplit.core.calibration import Calibration, CalibrationSource
from sprintsplit.core.events import (
    EventCorrection,
    EventKind,
    EventOverrides,
    EventSet,
    EventSource,
    KeyframeEvent,
)
from sprintsplit.core.geometry import Rect2, Vector2
from sprintsplit.core.language import Language, set_language
from sprintsplit.core.model import PoseCandidate, Side
from sprintsplit.core.tracking import RawDetections
from sprintsplit.pipeline.result import AnalysisManifest, AnalysisResult, load_result
from sprintsplit.storage.repository import CALIBRATION, EVENT_OVERRIDES, AnalysisRepository
from tests.pipeline.test_pipeline import person
from tests.video.test_video import make_video


def test_commands_run_without_models_or_window(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    received: list[Sequence[str] | None] = []
    monkeypatch.setattr("sprintsplit.app.main.main", received.append)
    cli.main(["gui", "-style", "fusion"])
    cli.main([])
    assert received == [["sprintsplit", "-style", "fusion"], ["sprintsplit"]]
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert sprintsplit.__version__ in capsys.readouterr().out

    # The menu entry starts exactly this program, whatever its folder is called.
    entry, icon = cli.install_desktop_entry(tmp_path / "share", Path('/opt/my "apps"/50%/sprintsplit-gui'))
    assert 'Exec="/opt/my \\\\"apps\\\\"/50%%/sprintsplit-gui"' in entry.read_text("utf-8")
    assert icon.read_text("utf-8").startswith("<svg")

    class FakeEstimator:
        at_once = 2

        def __init__(self, *_: object) -> None: ...

        def persons(self, image: NDArray[np.uint8]) -> list[Rect2]:
            return [box] if (box := person(30, 40).bounding_box) else []

        def poses(self, image: NDArray[np.uint8], boxes: Sequence[Rect2]) -> list[PoseCandidate]:
            return [person(30, 40) for _ in boxes]

    monkeypatch.setattr("sprintsplit.pose.rtmpose.RtmPoseEstimator", FakeEstimator)
    video = make_video(tmp_path / "v.mp4", [i / 60 for i in range(12)])

    assert cli.main(["analyze", str(video), "--out", str(tmp_path / "out")]) == 0
    assert cli.main(["export-raw", str(tmp_path / "out"), str(tmp_path / "fixture")]) == 0
    assert {p.name for p in (tmp_path / "fixture").iterdir()} == {"detections.json", "metadata.json"}
    assert "Analyseart: VMax" in capsys.readouterr().out
    assert cli.main(["rerun", str(tmp_path / "out"), "--from", "postProcess"]) == 0
    assert "postProcess" in capsys.readouterr().out

    # CSV and JSON export; with --german a spreadsheet with German settings opens them as they are.
    out = tmp_path / "out"
    scale = Calibration.scale(Vector2(0, 0), Vector2(40, 0), 2, 0, 64, 48)
    AnalysisRepository(out.parent).save(out.name, (CALIBRATION, scale))
    assert cli.main(["export", str(out), "--out", str(tmp_path / "tables"), "--german"]) == 0
    exported = tmp_path / "tables" / "out"
    header, first = (exported / "zeitreihen.csv").read_text(encoding="utf-8-sig").splitlines()[:2]
    assert header.startswith("Bild;Zeit s;nose x px;nose y px;nose x m;nose y m;")
    values = dict(zip(header.split(";"), first.split(";"), strict=True))
    assert [values[k] for k in ("Bild", "Zeit s", "neck x px", "neck x m")] == [
        "0",
        "0,0000",
        "30,0000",
        "1,5000",
    ]
    assert (exported / "kennzahlen.csv").read_text(encoding="utf-8-sig").splitlines()[0] == (
        "Kennzahl;Name;Seite;Schritt;Wert;Einheit;Unsicherheit;Hinweis"
    )
    # The JSON holds the whole result: reading it back gives what is stored.
    content = json.loads((exported / "analyse.json").read_text(encoding="utf-8"))
    stored, payload = load_result(AnalysisRepository(out.parent), out.name), content["payload"]
    assert content["schemaVersion"] == 1
    assert stored == AnalysisResult(
        AnalysisManifest.from_dict(payload["manifest"]),
        RawDetections.from_dict(payload["detections"]),
        AthletePoses.from_dict(payload["athlete"]),
        EventSet.from_dict(payload["events"]),
    )
    assert Calibration.from_dict(payload["calibration"]) == scale
    # In English the files, their columns and the printed texts are English.
    set_language(Language.ENGLISH)
    capsys.readouterr()
    assert cli.main(["analyze", str(video), "--no-calibration"]) == 0
    assert "Type of analysis: VMax" in capsys.readouterr().out
    # They replace the German ones; the analysis folder itself as the target keeps its own files.
    assert cli.main(["export", str(out), "--out", str(tmp_path / "tables")]) == 0
    english = exported
    assert cli.main(["export", str(out), "--out", str(tmp_path)]) == 0
    assert load_result(AnalysisRepository(out.parent), out.name) == stored
    assert {p.name for p in english.iterdir()} == {"metrics.csv", "time-series.csv", "analysis-data.json"}
    assert (english / "metrics.csv").read_text(encoding="utf-8-sig").splitlines()[0] == (
        "Metric,Name,Side,Step,Value,Unit,Uncertainty,Note"
    )
    set_language(Language.GERMAN)
    corners = (Vector2(0, 0), Vector2(64, 0), Vector2(64, 48), Vector2(0, 48))
    world = (Vector2(0, 0), Vector2(4, 0), Vector2(4, 3), Vector2(0, 3))
    ground = Calibration(CalibrationSource.LANES, corners, world, 0, 64, 48)
    # The left foot on the ground in the first two images, off it in the third.
    contact = EventOverrides(
        tuple(
            EventCorrection(None, KeyframeEvent(kind, Side.LEFT, i / 60, i, source=EventSource.MANUAL))
            for kind, i in ((EventKind.TOUCHDOWN, 0), (EventKind.TOE_OFF, 2))
        )
    )
    AnalysisRepository(out.parent).save(out.name, (CALIBRATION, ground), (EVENT_OVERRIDES, contact))
    (tmp_path / "missing").mkdir()
    # One broken folder does not stop the others, and equal names get targets of their own.
    folders = [str(tmp_path / "missing"), str(out), str(out)]
    assert cli.main(["export", *folders, "--out", str(tmp_path / "ground")]) == 1
    assert {p.name for p in (tmp_path / "ground").iterdir()} == {"out", "out-2"}
    series = (tmp_path / "ground" / "out" / "zeitreihen.csv").read_text("utf-8-sig")
    header, *lines = series.splitlines()
    assert "neck x m" not in header  # above the ground
    rows = [dict(zip(header.split(","), line.split(","), strict=True)) for line in lines[:3]]
    assert all(row["leftAnkle x px"] and not row["rightAnkle x m"] for row in rows)
    assert [bool(row["leftAnkle x m"]) for row in rows] == [True, True, False]
    capsys.readouterr()
    assert cli.main(["analyze", str(video), "--json"]) == 0
    assert set(json.loads(capsys.readouterr().out)) == {"mode", "modeConfidence", "events", "metrics"}
    assert cli.main(["analyze", str(tmp_path / "missing.mp4")]) == 1
    assert "Fehler:" in capsys.readouterr().err
