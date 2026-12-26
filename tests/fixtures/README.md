# Fixtures for golden file tests

Every subfolder is an artificial run the analysis pipeline is measured against. The figures are modelled on real runs,
but have proportions, size, tempo and noise of their own; the detection finds the keyframes put in. `unit/` contains the
simpler figure `synthetic-sprint` for single unit tests; it does not belong to the golden tests. For every folder the
golden tests (`tests/golden`) calculate all pipeline stages after joint detection (choosing the athlete,
post-processing, keyframes) and the metrics with the current default configuration and compare the result with
`expected.json`. They run on Linux, macOS and Windows.

> The expected values are fixed, except for the tolerances below. Change them only with `UPDATE_GOLDEN=1` and a reason.

## What a folder holds

| File | Content |
| --- | --- |
| `detections.json` | All people detected in every frame, in the program's stored format (envelope `{schemaVersion, payload}`). |
| `metadata.json` | Origin: app and pipeline version, configuration, video, slow-motion factor, possibly the athlete chosen by hand (`athleteTrackID`) and the type (`requestedMode`); the test reads only these two. Optional. |
| `calibration.json` | Optional: calibration as in the analysis folder; with it, distance metrics are compared too. |
| `expected.json` | Expected values: athlete chosen, running direction, recording quality, type, keyframes, averages of the metrics and, per frame, the smoothed positions of hips, neck, knees and ankles as well as knee, hip, shin and trunk angles. One frame per line, so that changes are readable in the diff. |
| `README.md` | Scene, format, disturbances and how it was checked. |

The program creates `detections.json` and `metadata.json`: `sprintsplit export-raw ANALYSIS-FOLDER TARGET` on the
command line (analysis folder e.g. from `analyze --out`) or “Export → Raw data…” in the review.

## Tolerances

Deviations up to these limits count as numerical noise (e.g. between platforms):

| Value | Tolerance |
| --- | --- |
| Joint positions | 0.5 px |
| Angles | 0.5° |
| Quality score and shares | 0.001 |
| Frame times | 2 µs (stored rounded to 1 µs) |
| Keyframe times | 1 ms |
| Metrics | 0.005 in their unit; angles 0.5° |

Athlete, running direction, type, number and side of the keyframes, quality notes and number of frames must match
exactly. The pipeline version in `expected.json` is only for information.

## Updating the expected values

If the result changes on purpose, e.g. through a new cut-off frequency, the expected values are rewritten:

```sh
UPDATE_GOLDEN=1 uv run pytest tests/golden
```

The diff of `expected.json` shows what the change does to the results.

## Adding a new run

Build an artificial run (the format is that of
`sprintsplit export-raw`), add `calibration.json` so that distance metrics are compared too, and describe it in a
`README.md`. Then create the expected values (see above) and check them against the keyframes put in.
