"""Command line entry point.

Without a subcommand the desktop app starts. `analyze`, `rerun`, `export`, `export-raw`, `validate`,
`models download` and `install-desktop-entry` need no window; of Qt they only read the language chosen.
Their modules are imported when they run, so that the app does not depend on e.g. ONNX Runtime to start.
"""

import argparse
import json
import logging
import os
import sys
import sysconfig
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from sprintsplit import __version__
from sprintsplit.core.errors import CoreError
from sprintsplit.core.language import LANGUAGE_SETTING, Language, set_language, tr
from sprintsplit.pipeline.errors import PipelineError
from sprintsplit.pose.errors import PoseError
from sprintsplit.pose.estimator import PROVIDERS
from sprintsplit.storage.errors import StorageError
from sprintsplit.video.errors import VideoError

if TYPE_CHECKING:
    from sprintsplit.core.calibration import Calibration
    from sprintsplit.core.metrics import MetricValue
    from sprintsplit.pipeline.result import AnalysisResult

logger = logging.getLogger("sprintsplit.cli")


def _quoted(argument: str) -> str:
    """As the `Exec` key wants it: quoted, special characters escaped once for the quoting and once for the
    string value; `%` would start a field code."""
    for character in '\\"`$':
        argument = argument.replace(character, "\\" + character)
    argument = argument.replace("\\", "\\\\").replace("%", "%%")
    return f'"{argument}"'


def install_desktop_entry(data_home: Path | None = None, program: Path | None = None) -> list[Path]:
    """Linux: writes the application menu entry and its icon for this installation and returns both; raises
    `OSError`."""
    if data_home is None:
        configured = os.environ.get("XDG_DATA_HOME", "")
        data_home = Path(configured) if Path(configured).is_absolute() else Path.home() / ".local" / "share"
    program = program or Path(sysconfig.get_path("scripts")) / "sprintsplit-gui"
    entry = data_home / "applications" / "sprintsplit.desktop"
    icon = data_home / "icons" / "hicolor" / "scalable" / "apps" / "sprintsplit.svg"
    text = "\n".join(
        (
            "[Desktop Entry]",
            "Type=Application",
            "Name=SprintSplit",
            "Comment=Analyse sprint technique from videos",
            "Comment[de]=Sprint-Technik aus Videos analysieren",
            f"Exec={_quoted(program.as_posix())}",
            "Icon=sprintsplit",
            "Terminal=false",
            "Categories=Education;Sports;",
            "StartupWMClass=SprintSplit",  # Qt's class on X11 is the application name
            "",
        )
    )
    logo = (Path(__file__).parent / "app" / "support" / "logo.svg").read_text(encoding="utf-8")
    for path, content in ((entry, text), (icon, logo)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return [entry, icon]


def _use_app_language() -> None:
    """The one chosen in the app; German before its first start."""
    try:
        from sprintsplit.app.support.settings import stored_settings
    except ImportError as e:  # a server without the system libraries Qt needs
        logger.warning("Qt cannot be loaded, so the language chosen in the app is unknown: %s", e)
        return

    chosen = stored_settings().value(LANGUAGE_SETTING)
    set_language(Language.ENGLISH if chosen == Language.ENGLISH else Language.GERMAN)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sprintsplit",
        description=tr(
            "Biomechanik-Analyse von Sprint-Blockstarts und VMax-Technik.",
            "Biomechanical analysis of sprint block starts and VMax technique.",
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help=tr("Ausführliches Protokoll mit Ursachen", "Detailed log with causes"),
    )
    subcommands = parser.add_subparsers(dest="command")
    subcommands.add_parser(
        "gui", help=tr("Desktop-App starten (Standard)", "Start the desktop app (default)")
    )

    analyze = subcommands.add_parser(
        "analyze",
        help=tr("Ein Video ohne Oberfläche analysieren", "Analyse a video without the user interface"),
    )
    analyze.add_argument("video", type=Path)
    analyze.add_argument(
        "--out", type=Path, help=tr("Ordner für die Analyse-Dateien", "Folder for the analysis files")
    )
    analyze.add_argument(
        "--slow-motion",
        type=float,
        metavar="N",
        help=tr(
            "Zeitlupenfaktor, 1 für Echtzeit (Standard: automatisch)",
            "Slow-motion factor, 1 for real time (default: automatic)",
        ),
    )
    analyze.add_argument(
        "--provider", choices=sorted(PROVIDERS), default="cpu", help=tr("Rechenwerk", "Processor")
    )
    analyze.add_argument(
        "--threads", type=int, help=tr("CPU-Threads (Standard: alle)", "CPU threads (default: all)")
    )
    analyze.add_argument(
        "--json",
        action="store_true",
        help=tr("Events und Kennzahlen als JSON ausgeben", "Print events and metrics as JSON"),
    )
    analyze.add_argument(
        "--lane-width",
        type=float,
        metavar="M",
        help=tr(
            "Bahnbreite in Metern für die Kalibrierung (Standard: 1,22)",
            "Lane width in metres for the calibration (default: 1.22)",
        ),
    )
    analyze.add_argument(
        "--body-height",
        type=float,
        metavar="M",
        help=tr("Körpergröße des Athleten in Metern", "Body height of the athlete in metres"),
    )
    analyze.add_argument(
        "--no-calibration",
        action="store_true",
        help=tr("Ohne Kalibrierung (schneller)", "Without calibration (faster)"),
    )

    export = subcommands.add_parser(
        "export-raw",
        help=tr(
            "Rohdaten einer Analyse für Fixtures exportieren",
            "Export the raw data of an analysis for fixtures",
        ),
    )
    export.add_argument(
        "analysis",
        type=Path,
        help=tr("Analyse-Ordner (z. B. von analyze --out)", "Analysis folder (e.g. from analyze --out)"),
    )
    export.add_argument("target", type=Path, help=tr("Zielordner", "Target folder"))

    tables = subcommands.add_parser(
        "export",
        help=tr(
            "Analysen als CSV und JSON exportieren (ohne Körpergröße aus der Bibliothek)",
            "Export analyses as CSV and JSON (without the body height from the library)",
        ),
    )
    tables.add_argument("analyses", type=Path, nargs="+", help=tr("Analyse-Ordner", "Analysis folder"))
    tables.add_argument(
        "--out",
        type=Path,
        required=True,
        help=tr("Zielordner, je Analyse ein Unterordner", "Target folder, one subfolder per analysis"),
    )
    tables.add_argument(
        "--german",
        action="store_true",
        help=tr("Semikolon und Dezimalkomma (deutsches Excel)", "Semicolon and decimal comma (German Excel)"),
    )

    validate = subcommands.add_parser(
        "validate",
        help=tr(
            "Automatische Keyframes mit den von Hand korrigierten vergleichen",
            "Compare automatic keyframes with those corrected by hand",
        ),
    )
    validate.add_argument(
        "analyses",
        type=Path,
        nargs="+",
        help=tr("Analyse-Ordner oder Ordner mit solchen", "Analysis folders or folders containing them"),
    )
    validate.add_argument(
        "--out",
        type=Path,
        help=tr("Zielordner für bericht.md und bericht.json", "Target folder for report.md and report.json"),
    )

    rerun = subcommands.add_parser(
        "rerun",
        help=tr(
            "Gespeicherte Analysen ab einer Stufe neu berechnen, ohne Gelenkerkennung",
            "Recalculate stored analyses from one stage on, without joint detection",
        ),
    )
    rerun.add_argument("analyses", type=Path, nargs="+", help=tr("Analyse-Ordner", "Analysis folder"))
    rerun.add_argument(
        "--from",
        dest="first",
        choices=["selectAthlete", "postProcess", "detectEvents"],
        help=tr(
            "Ab dieser Stufe (Standard: ab der ersten veralteten)",
            "From this stage on (default: from the first outdated one)",
        ),
    )
    rerun.add_argument(
        "--video",
        type=Path,
        help=tr("Video der Analyse: dann wird auch kalibriert", "Video of the analysis: calibrates as well"),
    )
    rerun.add_argument(
        "--lane-width",
        type=float,
        metavar="M",
        help=tr("Bahnbreite in Metern (Standard: 1,22)", "Lane width in metres (default: 1.22)"),
    )
    rerun.add_argument(
        "--body-height",
        type=float,
        metavar="M",
        help=tr("Körpergröße des Athleten in Metern", "Body height of the athlete in metres"),
    )

    subcommands.add_parser(
        "install-desktop-entry",
        help=tr("Linux: ins Anwendungsmenü eintragen", "Linux: add to the applications menu"),
    )

    models = subcommands.add_parser("models", help=tr("Posemodelle verwalten", "Manage the pose models"))
    models.add_argument(
        "action",
        choices=["download"],
        help=tr("download: Modelle einmalig herunterladen", "download: download the models once"),
    )
    return parser


def _analyze(args: argparse.Namespace) -> None:
    from sprintsplit.core.configuration import AnalysisConfiguration
    from sprintsplit.core.lanes import STANDARD_LANE_WIDTH
    from sprintsplit.pipeline.autocalibration import read_scene, save_auto_calibration
    from sprintsplit.pipeline.pipeline import Pipeline
    from sprintsplit.pipeline.progress import PipelineProgress, PipelineStage
    from sprintsplit.pipeline.result import save_result
    from sprintsplit.pipeline.source import VideoPoseSource
    from sprintsplit.pose.rtmpose import RtmPoseEstimator
    from sprintsplit.storage.repository import AnalysisRepository

    if args.out is not None:
        # Fails before the expensive analysis, not after it.
        try:
            args.out.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise StorageError(f"cannot create {args.out}: {e}") from e
    configuration = AnalysisConfiguration()
    estimator = RtmPoseEstimator(configuration.detection, args.provider, args.threads)
    source = VideoPoseSource(args.video, estimator, args.slow_motion)

    shown: tuple[str, bool] | None = None

    def show(progress: PipelineProgress) -> None:
        nonlocal shown
        if progress.stage is not PipelineStage.EXTRACT_POSES or not sys.stderr.isatty():
            return
        line = (f"{progress.fraction:4.0%}", progress.fraction >= 1)
        if line != shown:  # the last frame and the end of the stage both report 100 %
            shown = line
            print(
                tr(f"\rGelenkerkennung {line[0]}", f"\rJoint detection {line[0]}"),
                end="\n" if line[1] else "",
                file=sys.stderr,
                flush=True,
            )

    start = time.perf_counter()
    pipeline = Pipeline(configuration)
    result = pipeline.analyze(source, progress=show)
    seconds = time.perf_counter() - start
    if args.out is not None:
        out = args.out.resolve()
        save_result(AnalysisRepository(out.parent), out.name, result)
    calibration, calibrated = None, time.perf_counter()
    if not args.no_calibration:
        lane_width = args.lane_width or STANDARD_LANE_WIDTH
        try:
            found = pipeline.calibrate(result, read_scene(args.video, result, lane_width, args.body_height))
        except (CoreError, PipelineError, VideoError) as e:  # the analysis is of use without one
            logger.warning("Automatic calibration failed: %s", e)
        else:
            calibration = found.calibration
            if args.out is not None:
                save_auto_calibration(AnalysisRepository(out.parent), out.name, found)
    calibrated = time.perf_counter() - calibrated
    metrics = result.metrics(None, calibration, args.body_height)

    if args.json:
        output = {
            "mode": result.manifest.mode.value if result.manifest.mode else None,
            "modeConfidence": result.manifest.mode_confidence,
            "events": [e.to_dict() for e in result.events.events],
            "metrics": [m.to_dict() for m in metrics],
        }
        print(json.dumps(output, indent=2))
        return
    frames = len(result.detections.times)
    athlete = result.athlete
    issues = ", ".join(i.value for i in athlete.quality.issues) or tr("keine", "none")
    print(
        tr(
            f"{frames} Bilder in {seconds:.1f} s ({1000 * seconds / frames:.0f} ms pro Bild)",
            f"{frames} frames in {seconds:.1f} s ({1000 * seconds / frames:.0f} ms per frame)",
        )
    )
    print(
        tr(
            f"Athlet: Spur {athlete.track_id} von {len(result.tracks())}",
            f"Athlete: track {athlete.track_id} of {len(result.tracks())}",
        )
    )
    print(
        tr(
            f"Laufrichtung: {athlete.direction.value if athlete.direction else 'unbekannt'}",
            f"Running direction: {athlete.direction.value if athlete.direction else 'unknown'}",
        )
    )
    print(
        tr(
            f"Aufnahmequalität: {athlete.quality.score:.2f}, Hinweise: {issues}",
            f"Recording quality: {athlete.quality.score:.2f}, notes: {issues}",
        )
    )
    print(
        tr(
            f"Kalibrierung: {_calibration_text(calibration)} ({calibrated:.1f} s)",
            f"Calibration: {_calibration_text(calibration)} ({calibrated:.1f} s)",
        )
    )
    _print_results(result, metrics)
    if args.out is not None:
        print(tr(f"Gespeichert in {args.out}", f"Saved in {args.out}"))


def _rerun(args: argparse.Namespace) -> None:
    """Recomputes stored analyses with today's code, saves them and prints how long each stage took."""
    from sprintsplit.core.lanes import STANDARD_LANE_WIDTH
    from sprintsplit.pipeline.autocalibration import (
        load_auto_calibration,
        read_scene,
        save_auto_calibration,
    )
    from sprintsplit.pipeline.pipeline import Pipeline
    from sprintsplit.pipeline.progress import PipelineProgress, PipelineStage
    from sprintsplit.pipeline.result import load_pose_overrides, load_result, save_result
    from sprintsplit.storage.repository import AnalysisRepository

    if args.video is not None and len(args.analyses) > 1:
        raise PipelineError("--video belongs to one analysis")
    first = PipelineStage(args.first) if args.first else None
    started: dict[PipelineStage, float] = {}
    took: dict[PipelineStage, float] = {}

    def timed(progress: PipelineProgress) -> None:
        if progress.fraction < 1:
            started.setdefault(progress.stage, time.perf_counter())
        else:
            took[progress.stage] = time.perf_counter() - started.pop(progress.stage)

    for folder in args.analyses:
        folder = folder.resolve()
        repository = AnalysisRepository(folder.parent)
        previous = load_result(repository, folder.name)
        pipeline = Pipeline()
        took.clear()
        placed = load_pose_overrides(repository, folder.name)
        result = pipeline.recompute(previous, first, progress=timed, pose_overrides=placed)
        if result is not previous:
            save_result(repository, folder.name, result, PipelineStage.SELECT_ATHLETE)
        if args.video is not None:
            # Points removed by hand stay removed.
            earlier = load_auto_calibration(repository, folder.name)
            lane_width = args.lane_width or STANDARD_LANE_WIDTH
            scene = read_scene(args.video, result, lane_width, args.body_height, earlier, timed)
            found = pipeline.calibrate(result, scene, timed)
            save_auto_calibration(repository, folder.name, found, replace_any=earlier is not None)
        stages = ", ".join(f"{s.value} {seconds:.2f} s" for s, seconds in took.items()) or tr(
            "schon aktuell", "already up to date"
        )
        print(f"{folder.name}: {stages}")


def _validate(args: argparse.Namespace) -> None:
    from sprintsplit.pipeline.validate import markdown, validate

    report = validate(args.analyses)
    text = markdown(report)
    print(text, end="")
    if args.out is not None:
        try:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / tr("bericht.md", "report.md")).write_text(text, encoding="utf-8", newline="\n")
            (args.out / tr("bericht.json", "report.json")).write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
        except OSError as e:
            raise StorageError(f"cannot write the report to {args.out}: {e}") from e


def _calibration_text(calibration: "Calibration | None") -> str:
    if calibration is None:
        return tr("keine (ohne Strecken und Geschwindigkeiten)", "none (no distances and speeds)")
    return (
        tr("mit Kamera", "with camera")
        if calibration.camera() is not None
        else tr("nur Maßstab", "scale only")
    )


def _print_results(result: "AnalysisResult", metrics: "tuple[MetricValue, ...]") -> None:
    """The events and, per metric, the mean over all steps."""
    from sprintsplit.app.support.formatting import UNIT_FORMATS
    from sprintsplit.app.support.formatting import MeasurementFormatting as Format
    from sprintsplit.core.compute import summarize
    from sprintsplit.core.metrics import EVENT_NAMES, METRICS, SIDE_NAMES
    from sprintsplit.core.modes import RUN_NAMES

    mode = result.manifest.mode
    name = "–" if mode is None else RUN_NAMES[mode]
    print(
        tr(
            f"Analyseart: {name} (Sicherheit {Format.percent(result.manifest.mode_confidence)})",
            f"Type of analysis: {name} (confidence {Format.percent(result.manifest.mode_confidence)})",
        )
    )
    for event in result.events.events:
        side = SIDE_NAMES[event.side] if event.side else ""
        print(f"  {Format.time(event.time):>10}  {EVENT_NAMES[event.kind]:<22} {side}")
    for summary in summarize(metrics):
        definition = METRICS[summary.metric]
        show = UNIT_FORMATS[definition.unit]
        where = EVENT_NAMES[definition.event] if definition.event else tr("Schritt/Start", "step/start")
        left, right = (show(v) if v is not None else "–" for v in (summary.left, summary.right))
        print(
            tr(
                f"  {definition.name} ({where}): {show(summary.mean)}, links {left}, rechts {right}",
                f"  {definition.name} ({where}): {show(summary.mean)}, left {left}, right {right}",
            )
        )


def _run(args: argparse.Namespace) -> None:
    if args.command == "analyze":
        _analyze(args)
    elif args.command == "rerun":
        _rerun(args)
    elif args.command == "export-raw":
        from sprintsplit.pipeline.export import export_raw_data

        export_raw_data(args.analysis, args.target)
        print(tr(f"Exportiert nach {args.target}", f"Exported to {args.target}"))
    elif args.command == "export":
        from sprintsplit.pipeline.tables import GERMAN, INTERNATIONAL, export_analysis

        taken: set[str] = set()
        failed = []
        for analysis in args.analyses:
            # Folders of the same name from different places must not share a target.
            name, number = analysis.resolve().name, 2
            while name in taken:
                name, number = f"{analysis.resolve().name}-{number}", number + 1
            taken.add(name)
            target = args.out / name
            try:
                export_analysis(analysis, target, GERMAN if args.german else INTERNATIONAL)
            except (CoreError, StorageError) as e:
                failed.append(f"{analysis}: {e}")
                continue
            print(tr(f"Exportiert nach {target}", f"Exported to {target}"))
        if failed:
            raise StorageError("; ".join(failed))
    elif args.command == "validate":
        _validate(args)
    elif args.command == "install-desktop-entry":
        if sys.platform == "linux":
            try:
                for path in install_desktop_entry():
                    print(tr(f"Geschrieben: {path}", f"Written: {path}"))
            except OSError as e:
                raise StorageError(f"cannot write the menu entry: {e}") from e
        else:
            sys.exit(
                tr(
                    "Fehler: Menüeinträge gibt es nur unter Linux.",
                    "Error: menu entries exist only on Linux.",
                )
            )
    else:
        from sprintsplit.pose.models import MODELS, download

        for model in MODELS:
            print(f"{model.name}: {download(model)}")


def main(argv: Sequence[str] | None = None) -> int:
    _use_app_language()
    parser = build_parser()
    raw = sys.argv[1:] if argv is None else list(argv)
    # Unknown options are passed on to Qt for the GUI (e.g. `-style fusion`), rejected otherwise.
    args, extra = parser.parse_known_args(raw)
    if args.command in (None, "gui"):
        # Imported lazily so that headless subcommands don't load Qt.
        from sprintsplit.app.main import main as run_app

        return run_app([parser.prog, *extra])
    if extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(name)s: %(message)s")
    try:
        _run(args)
    except KeyboardInterrupt:
        print(tr("Abgebrochen.", "Cancelled."), file=sys.stderr)
        return 130
    except (CoreError, VideoError, PoseError, StorageError, PipelineError) as e:
        logger.debug("Command %s failed", args.command, exc_info=True)
        print(tr(f"Fehler: {e}", f"Error: {e}"), file=sys.stderr)
        return 1
    return 0
