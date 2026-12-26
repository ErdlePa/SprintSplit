# Architecture

How SprintSplit is built and which rules apply: the basis for deciding where new code belongs. Why something is the way
it is can be found under [Why like this?](#why-like-this), what the analysis does step by step in
[`ANALYSIS.md`](ANALYSIS.md).

If the structure changes (new module, new dependency, new convention), this document and the contracts in
`pyproject.toml` are updated with it.

## Where does new code belong?

The first matching row applies.

| The code …                                                                                       | belongs in                          |
|--------------------------------------------------------------------------------------------------|-------------------------------------|
| calculates with poses, times, angles, distances or events and needs neither file nor video nor model | `sprintsplit.core`            |
| reads or writes files of an analysis or the library (format, version, location, migration)       | `sprintsplit.storage`             |
| decodes videos, reads video metadata or writes videos                                            | `sprintsplit.video`               |
| detects people or poses in pictures, manages models                                              | `sprintsplit.pose`                |
| orders analysis stages, reports progress, decides on recalculation                               | `sprintsplit.pipeline`            |
| shows something, reacts to the user, produces texts for the user                                 | `sprintsplit.app`                 |
| is a command on the command line                                                                 | `sprintsplit.cli`                 |

**Thresholds and other numbers:**

| The number …                                                                               | belongs in                                   |
|--------------------------------------------------------------------------------------------|----------------------------------------------|
| controls a stored stage and is varied in tests or comparisons                               | `AnalysisConfiguration` in `core`            |
| is a fixed value of a method and only needed there                                          | private constant in the module, with a docstring: what it means and what it was measured on |

The program notices a changed default in `AnalysisConfiguration`: it is in every result, and `stages_to_rerun` compares
it. It does not notice a changed constant. If one changes results, `PIPELINE_VERSION` and the version of the stage in
`STAGE_VERSIONS` must rise. No value stands in two places.

Rules of thumb:

- **Domain logic as deep as possible.** What can be tested without a video and without a screen belongs in `core`, even
  if only the app needs it at first (e.g. joint angles, centre of mass).
- **A new analysis stage** consists of a pure function in `core`, a value in `PipelineStage`, the call in `Pipeline`,
  its version in `STAGE_VERSIONS` and its settings in `AnalysisConfiguration`.
- **In the app**, logic belongs in model classes without widgets (testable without a window), presentation in widgets.
  One subpackage per feature (`app/library`, `app/review`, …); what several features use lies in `app/support`.
- **A new module** (a package beside `core`, `storage`, …) is needed if code requires a dependency that no existing
  module may bring along. It gets an entry here and a contract in `pyproject.toml`.
- Names follow the Python conventions (`snake_case` for functions and modules, `PascalCase` for classes).

## Modules and allowed dependencies

```mermaid
flowchart TD
    cli --> app
    app --> pipeline
    app -- frames for the player --> video
    pipeline --> storage
    pipeline --> pose
    pose --> video
    storage --> core
    video --> core
```

An arrow means “may import”, also over several levels downwards (e.g. `app` → `core`). What is not in the diagram is
forbidden.

| Module     | Task                                                                           | may import (own modules)              | important external packages  |
|------------|--------------------------------------------------------------------------------|---------------------------------------|------------------------------|
| `core`     | the whole domain logic of the analysis (next section)                          | –                                     | NumPy, SciPy                 |
| `storage`  | SQLite library, versioned analysis files (`AnalysisRepository`)                | `core`                                | `sqlite3`, platformdirs      |
| `video`    | metadata, decoder with exact timestamps, trimming, writing                     | `core`                                | PyAV                         |
| `pose`     | `PoseEstimator` protocol, RTMPose backend, managing the models                 | `core`, `video`                       | ONNX Runtime                 |
| `pipeline` | stages, versions, progress, cancelling, partial recalculation, export as tables | `core`, `storage`, `video`, `pose`   | –                            |
| `app`      | user interface, texts for the user, settings                                   | `core`, `storage`, `video`, `pipeline` | PySide6                     |
| `cli`      | command line                                                                   | all                                   | `argparse`                   |

Binding rules:

1. **`core` imports neither Qt nor PyAV nor ONNX Runtime nor other `sprintsplit` modules**, and it does not read or
   write files. Only this keeps the domain logic fast and testable without a video.
2. **`storage` and `video` do not know each other** and depend only on `core`.
3. **The app does not import `pose`.** Analyses always run through `pipeline`; it gets error classes and the source with
   the pose model from `pipeline.backend` (which is why the contract allows the indirect import). For playback the app
   may use `video` directly.
4. **Only `app` (and `cli` to start it and to read the language chosen) import PySide6.** `pipeline` reports progress by
   callback; the app turns it into Qt signals.
5. **Dependencies only point downwards.**

import-linter checks rules 1 to 5 (contracts in `pyproject.toml`). If the graph changes, contracts, diagram and table
are adapted together. If a heavy external dependency is added, it is forbidden in the contracts of the modules that must
not use it. Tests are exempt from the check.

## The modules in `core`

| Topic | Modules |
|---|---|
| Basics | `model` (joints, poses), `geometry`, `homography`, `kinematics` (angles, centre of mass, running direction), `signals` (time series), `serialization`, `configuration`, `identity` (remembering the last result), `errors`, `language` (German or English) |
| Finding the athlete | `prospects` (who gets a pose), `tracking` (tracks, raw detections), `following` (following the athlete through the tracks), `camera` (camera movement) |
| Cleaning poses | `athlete` (stage `postProcess`), `processing` (chain, joint corrections), `leftright` (swapped sides), `outliers`, `gait` (comparison with the stride before and after), `smoothing`, `quality` (recording quality), `slowmotion` |
| Events | `events` (keyframes and corrections), `contacts` (touchdown, toe-off), `modes` (block start or VMax), `blockstart`, `topspeed` |
| Calibration: searching | `features` (course of the search), `cones`, `lines` (finding lines), `linetrace` (tracing lines), `posecues` (what the people reveal about picture and track), `focal` (focal length) |
| Calibration: fitting | `autocalibration` (decision), `conefit`, `lanes`, `conepath` (panning camera), `lens` (distortion), `calibration` (picture → metres) |
| Measuring | `perspective` and `placement` (the athlete's plane), `heightcheck` (accuracy by body height and frame rate), `distances`, `metrics` (catalogue), `compute` |
| Report and display | `kinogram`, `startsteps`, `edges` (athlete at the edge of the picture, display only) |
| Checking | `validation` (automatic results against corrections by hand) |

## From the video to the result

Import (`Library.create_analysis`, status `pending`) → “Start analysis” (`ProcessingQueue`, one worker thread) →
`Pipeline.analyze` → `save_result` → `Pipeline.calibrate` → `Library.finish_processing` → review (`ReviewModel`). The
stages are in [`ANALYSIS.md`](ANALYSIS.md). The following applies:

- **Every stage is a pure function in `core`.** `Pipeline` only orders them, reports progress and checks for cancelling
  between the stages (and within `extract_poses` per frame) (`CancelToken`). The same input and the same
  `AnalysisConfiguration` give the same result.
- **Raw data is kept.** `RawDetections` and `AthletePoses.raw` are never overwritten. Another athlete or other settings
  recalculate, through `Pipeline.recompute`, only the stages that depend on the first one affected
  (`PipelineStage.inputs`).
- **Versions** (`pipeline/versions.py`): `PIPELINE_VERSION` rises if a change alters stored results or the calibration;
  older analyses then offer “Recalculate”. In addition the version of the changed stage in `STAGE_VERSIONS` rises: only
  it and the stages depending on it are recalculated, pose detection only if `extractPoses` has changed
  (`Pipeline.detections_current`). `calibrate` has no stage version, because every run of the queue calibrates anew. The
  golden tests show whether results change ([`tests/fixtures`](../tests/fixtures/README.md)).
- **Metrics** (`compute.compute_metrics`) are not a stage: they are not stored but calculated when needed from poses,
  events, corrections and calibration; only the columns of the library hold a copy. If the calibration knows the camera,
  all points lie in metres on the athlete's plane (`placement`). With a mere scale, metres per pixel apply at the stance
  foot (`distances`).
- **Trimming** creates a lossless, shorter copy in the analysis folder (`video.trim`); the original stays unchanged.
  Copying is only possible from one codec keyframe to the next, so the library also stores the frame range within the
  copy (`first_frame`, `end_frame` exclusive). Only these frames are analysed, shown and exported. All lists keep **one
  entry per video frame** (empty outside); `RawDetections.analysed_range` records the range.
- **Camera movement** (`core.camera`): every 0.1 s the background is compared; the path is in `RawDetections.camera` and
  carries the calibration from one frame into every other. If the camera pans and there are two rows of cones,
  `Calibration.path` replaces this path (`core.conepath`): the camera per frame from the cones; `Calibration.reach`
  names the frames in which measurements are taken.

## Stored data

Where: `~/Library/Application Support/SprintSplit` (macOS), `%LOCALAPPDATA%\SprintSplit` (Windows),
`~/.local/share/SprintSplit` (Linux), or the folder chosen in the settings. A library from the time the program was called
TrackAnalysis stays in use in its old folder. `SPRINTSPLIT_DATA_DIR` and `SPRINTSPLIT_MODEL_DIR` redirect data and pose
models for tests and experiments.

**Library** (`library.sqlite`, `storage/library.py`): athletes, sessions and analyses with status, video path and
fingerprint, slow-motion factor, quality score, pipeline version, chosen track and the metrics of the table
(`AnalysisSummary`; speed only with a reliable calibration; frame rate and measured body height, from which the lists
work out the accuracy with the height in the profile).

- Schema version in `PRAGMA user_version`; changes only as a new, numbered migration step. Shipped steps are never
  changed. Before a migration `Library` copies the database to `library.v<old version>.sqlite`.
- Status transitions only through methods. `processing` also means “in the queue” (survives a restart); a cancelled or
  failed new run leaves an analysis with older results at `ready`.
- Only one instance runs per storage folder (`app.lock`). The connection belongs to the main thread.
- Texts that were stored, such as the error message of an analysis, are shown in the current language
  (`errors.in_current_language`).

**Analysis folder** (`analyses/<id>/`, `storage/repository.py`): every file as an envelope `{ "schemaVersion": n,
"payload": … }`, field names in camelCase, written only through `AnalysisRepository`, atomically.

| File | Content | written by |
|---|---|---|
| `detections.json` | all people in all frames | `extractPoses` |
| `athlete.json` | raw and cleaned poses, direction, quality | `selectAthlete`, `postProcess` |
| `events.json` | automatic keyframes | `detectEvents` |
| `analysis.json` | pipeline and stage versions, settings, video, slow motion, type | every analysis |
| `autocalibration.json`, `calibration.json` | cones and lines found; calibration | `calibrate`, “Recalibrate” |
| `overrides.json`, `pose_overrides.json` | corrections to keyframes and joints | the user |
| `annotation.json` | checked keyframes (tick “Keyframes fully checked”, only with `SPRINTSPLIT_DEVELOPER=1`) | the developer |
| `<video>.mov` | shorter copy of a trimmed video | the import, or trimming before the first analysis |

- New fields are read with a default; unknown newer versions are refused with a clear error. `set_aside` puts unreadable
  corrections and calibrations aside as `<file>.damaged`.
- Deleting first puts a mark beside the folder (`<id>.deleted`); `finish_deletions` completes it at the start. Folders
  the library does not know are otherwise left alone and logged.

**The user's corrections** lie as files of their own beside the automatic result; a recalculation never overwrites them.

- The effective result arises when they are merged: `EventOverrides.apply` assigns a correction to the automatic event
  of the same kind and side with the closest time. Every event carries its origin (`automatic`/`manual`).
- Post-processing applies placed joints (`PoseOverrides`) after the left/right correction and again after the smoothing,
  so they stay exact. Every call that recalculates poses must pass them along (`Pipeline.recompute(pose_overrides=…)`).
- Cones and lines by hand: `CalibrationFeatures.edited` makes sure that a new analysis keeps them.
- If the slow-motion factor changes, `save_result` converts the times of the corrections along.
- Corrections belong to the athlete: if another person is chosen or the athlete is not found again, they are discarded,
  and with them a scale from the body height. Any other calibration belongs to the camera and stays. Changing the type
  of analysis keeps the corrections; events that do not exist in the type then simply have no effect.
- The chosen person (`track_id`) is in the library and in the `AnalysisResult`. If a recalculation numbers the tracks
  differently, `AthleteSelection.find_again` finds them again by the previous poses.

**Export:** per analysis the metrics and time series as CSV and everything as JSON with a `schemaVersion` of its own
(`pipeline/tables.py`). File names and columns are in the current language (`metrics.csv`, `time-series.csv`,
`analysis-data.json` or `kennzahlen.csv`, `zeitreihen.csv`, `analyse.json`); an export replaces an earlier one in either
language; metric ids, joint names and the JSON are the same in both. With a calibration of the ground only foot points
get metres.

## User interface

| Part | Files | important to know |
|---|---|---|
| Navigation | `main_window.py`, `support/navigation.py` | There is only one level at a time: tabs “Sessions”, “Athletes”, “Analyses”; an opened card replaces the overview. Button, Esc and a click on the open tab lead back. Do not put a second list beside it. |
| Library | `library/`: `sessions`, `athletes`, `profile`, `cards`, `banner`; `view` and `rows` (analyses); `dialogs` (import) and `trim`; `photo`, `figures` (pictures and drawn sprinters); `model` | `LibraryView` shows analyses everywhere; rare things are under “More” and in the context menu. A recording may have no athlete yet; assigning one (`LibraryModel.set_athlete`) adds them to the session and calibrates anew where the body height counts. The type is always asked for when adding (`run_type`). Those without a session are under “Earlier analyses”. |
| AirDrop | `library/airdrop.py` | macOS only. There is no interface, so “Downloads” is read once per second; files that another program downloaded according to the quarantine attribute are left alone. |
| Queue | `processing/queue`, `activity` | The worker calculates and writes analysis files; only the main thread changes the library. |
| Review | `review/`: `page`, `model`, `canvas`, `overlay`, `transport` (player), `frames` (decoder thread), `timeline`, `timeline_widget`, `corrections`, `calibration_panel` | `ReviewModel` calculates without widgets. Corrections go through a `QUndoStack` and are saved at once. |
| Video export | `review/`: `video_dialog`, `video_export`, `export_overlays`, `side_view`; `batch` (reports and videos of several analyses) | Draws with the same `OverlayRenderer` as the review, with the timestamps of the source, in a thread of its own. |
| Results | `results/`: `view`, `model`, `chart` | Only numbers, no rating. |
| PDF report | `results/`: `report`, `sheet`, `stage`, `page` | Always one page A4 landscape, drawn in points of the page. Texts with digits are in it as outlines: otherwise PDF viewers take rows of figures for telephone numbers. |
| History, comparison | `history/` | Metrics are calculated from the stored results when opened. The comparison shows the frame that lies equally long after the chosen keyframe in real time (`matching_frame`). |
| Help | `help/` | Texts on filming, calibration, metrics, review and warnings; `explain` supplies the tooltips. |
| Shared | `support/`: `style`, `icons`, `controls`, `dialogs`, `texts`, `formatting`, `errors`, `settings`, `language`, `logs`, `models` | Calm background, white cards, controls 36–40 px high; if a button looks smaller, a click beside it counts too. |

## Coordinates

**All positions in `core` and in stored files are pixels of the upright picture, origin at the bottom left, y upwards.**

- *Upright* means: as the video is shown, that is after applying the rotation from the display matrix
  (`VideoMetadata.upright_width`, `upright_height`; stored in `PoseSequence.image_width`, `image_height`).
- *Origin at the bottom left, y upwards* is as in mathematics; angles counterclockwise are positive. Image libraries
  (NumPy, Qt, ONNX models) use an origin at the top left; conversion happens only at the boundaries:
  - Model output → pixels bottom left: in the respective `PoseEstimator` in `pose`. New backends deliver the same
    system.
  - Pixels → widget (aspect ratio, zoom): `ImageSpace` in `app/review`; clicks go back there (`to_image`).
- **From the calibration on:** metres, y upwards. `core/calibration.py` converts picture → ground; that is right for the
  feet, not for the hips or centre of mass above it. `core/perspective.py` and `core/placement.py` convert picture → the
  athlete's plane. Only the metrics apply the running direction.

## Units

| Quantity         | Unit internally                                   | Notes                                                       |
|------------------|---------------------------------------------------|-------------------------------------------------------------|
| Time             | seconds of **real time**, after the slow-motion correction | `PoseFrame.time`. File time = real time × slow-motion factor |
| Frame rate       | frames per second of real time                    | `PoseSequence.frame_rate`; `VideoInfo.nominal_frame_rate` is the rate of the file |
| Position         | pixels (see coordinates), metres from the calibration on |                                                      |
| Angle            | degrees                                           | radians only within a calculation                           |
| Distance         | metres                                            | from the calibration on                                     |
| Speed            | m/s                                               | from the calibration on                                     |
| Frequency        | Hz                                                | e.g. cut-off frequency of the smoothing                     |
| Confidence, shares | 0…1                                             | never percent internally                                    |

- **Timestamps:** times come from the presentation timestamps of the frames, never from index ÷ frame rate. Clips with a
  variable frame rate thus stay correct; `frame_rate` is then an average and only for information.
- **Slow motion:** a 240 fps video played at 30 fps has the slow-motion factor 8. The analysis works only in real time.
  File time exists only at the boundary to the video: when decoding and during playback (`PlaybackClock`). The docstring
  names values in file time (“file seconds”), e.g. `VideoMetadata.frame_times` and `VideoInfo.duration`.
- **Display:** measured values are formatted only through `MeasurementFormatting` (app). Nothing is rounded internally.
  Words for user interface, report and export are in [`GLOSSARY.md`](GLOSSARY.md).

## Angles

Definitions in `JointAngles` (sagittal plane, side view):

| Angle                  | Definition                                     | Range, meaning                                                    |
|------------------------|------------------------------------------------|-------------------------------------------------------------------|
| Knee                   | inner angle hip–knee–ankle                     | 0…180°, 180° = straight                                           |
| Hip                    | inner angle shoulder–hip–knee                  | 0…180°, 180° = straight body line                                 |
| Ankle                  | inner angle knee–ankle–big toe                 | 0…180°, needs foot points                                         |
| Elbow                  | inner angle shoulder–elbow–wrist               | 0…180°                                                            |
| Trunk lean             | hip→neck against the vertical                  | positive = leaning forwards                                       |
| Shin                   | ankle→knee against the horizontal forwards     | 90° = vertical, > 90° = knee behind the ankle                     |
| Thigh                  | hip→knee against the horizontal forwards       | 0° = horizontally forwards, −90° = vertically downwards           |
| Thigh separation       | smallest angle between the two thighs          | 0…180°, independent of the direction                              |
| Push-off               | big toe→centre of mass against the ground      | at toe-off and at the front block exit (`compute`)                |

**Sign:** segment angles (`kinematics.segment_angle`) are measured against the horizontal **in running direction**,
counterclockwise positive, in the range −180…180°: 0° points forwards, 90° upwards, ±180° backwards.

**Mirroring when running to the left:** if the athlete runs from right to left in the picture
(`RunningDirection.LEFTWARD`), the x component of the segment is mirrored before the angle is calculated. An angle thus
always means the same, whichever side was filmed from. The positions themselves are never mirrored. If the direction is
unknown (the athlete hardly moves), `RIGHTWARD` applies.

New angles get their definition, their range and their sign in the docstring and in this table.

## Cross-cutting topics

- **Languages:** everything the program shows, prints or exports exists in German and English, side by side where it is
  used: `tr("Abbrechen", "Cancel")` (`core/language.py`). A text fixed before the language is known (a constant) is a
  `Text`, which becomes the current language only when shown; mypy refuses it where a `str` is wanted. The setting is
  asked for at the first start (`support/language.py`). A change rebuilds the main window (`MainWindow._rebuild`), so
  all its parts belong to the central widget, and signals of the model are connected to methods, not to lambdas, which
  would outlive a page. With an analysis open or an export running the change waits until that is closed or done. Logs
  and exceptions are English only.
- **Concurrency:** the user interface runs in the Qt main thread. Analyses (`QThread`), decoding for the player, exports
  and downloading the models (`threading.Thread`) run beside it; only the short PDF report and opening the history hold
  it up. `pipeline` and everything below it are free of Qt and change no global state. Result types are immutable
  (`dataclass(frozen=True)`). Pose detection works on several frames at once, one per thread; FFmpeg and ONNX Runtime
  release the GIL meanwhile.
- **Errors:** every module defines its own language-neutral hierarchy of exceptions (`CoreError`, `StorageError`,
  `VideoError`, `PoseError`, `PipelineError`). Only `UserFacingError` in the app produces texts for the user. No `except
  Exception` without raising again or logging, no `except: pass` (ruff `BLE`, `S110`).
- **Logging:** standard module `logging` with the loggers `sprintsplit.video`, `.pose`, `.pipeline`, `.storage`,
  `.ui`, `.cli`; the app also writes a rotating log file. Stages log their run time. `core` returns results and
  exceptions; only the calibration logs which way failed.
- **Types:** `mypy --strict` for `src` and `tests`. Public functions and classes have a docstring if the name does not
  say everything.
- **Platforms:** paths only through `pathlib`, no assumptions about upper and lower case or separators; open files with
  `encoding="utf-8"`.
- **Privacy:** processing runs only locally: no accounts, no telemetry, no upload. The only network access is the
  one-time download of the pose models.

## Why like this?

- **Python and PySide6:** one language for user interface, numerics and pose models on all three platforms.
- **PyAV instead of OpenCV or Qt Multimedia:** exact timestamps, and what the analysis sees, the player shows too.
- **RTMPose (Halpe-26):** has heel and toes, which contacts need, and is fast enough on a CPU. YOLO-Pose is under the
  AGPL and without foot points, MediaPipe finds only one person, ViTPose is much slower.
- **Butterworth filter at 10 Hz, forwards and backwards:** no shift in time, and usual in sprint biomechanics (8–14 Hz).
- **SQLite for the library, JSON files for large data:** no further dependency, and analyses stay readable.
- **Videos are referenced, not copied:** they are large. A fingerprint tells whether it is still the same one.
- **GPL-3.0 or later:** the FFmpeg of PyAV contains x264 and x265, which are under the GPL, so a finished package has to
  follow it anyway. The pose models are never shipped: the terms of their weights are not settled. Their code is under
  Apache-2.0, but some of the data sets behind the weights may allow only non-commercial use.

## Tests

`tests/` is structured like `src/sprintsplit/`, plus `golden/` (golden tests over `fixtures/`). All run on Linux,
macOS and Windows. They run in German, whatever the computer's app is set to (`tests/conftest.py`), and switch to
English where it matters.

| Area               | Kind                                                        |
|--------------------|-------------------------------------------------------------|
| `core`             | synthetic poses, a drawn track for the calibration          |
| `storage`          | there and back, migrations from every version, temporary folders |
| `video`            | against videos created in the tests (PyAV)                  |
| `pose`             | pre- and post-processing with a fake session; the real models only through [`TEST_VIDEOS.md`](TEST_VIDEOS.md) |
| `pipeline`         | end to end with stored detections and a fake estimator      |
| `app`              | pytest-qt, offscreen                                        |
| `golden`           | two artificial runs from the stored detections on ([`tests/fixtures`](../tests/fixtures/README.md)) |
