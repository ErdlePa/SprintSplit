# Test videos

How to check a change to the analysis with recordings of your own, and how to make them. The repository contains no
videos. `VIDEOS` stands for the folder with yours.

## Reference values

Note the true values of every clip in a table beside the videos. Useful columns:

| Column | Meaning |
|---|---|
| Clip | folder and file name |
| Body height | m, for `--body-height` and the accuracy |
| Lane width | m, for `--lane-width` |
| Cone spacing | m |
| Reference | device and value, e.g. light gates with distance and time |
| App | value measured last, with the pipeline version |
| Note | e.g. unexplained deviation |

They are for checking, not for tuning: a setting that improves only one clip is not an improvement.

## Checking a change

Everything on a copy outside the repository, never with the real library:

```sh
P=$(mktemp -d)
```

**1. Golden tests** (two artificial runs, without video):

```sh
QT_QPA_PLATFORM=offscreen uv run pytest tests/golden
```

**2. Stored analyses, old against new.** Quick, because pose detection does not run. `DATA` is the
[data folder](ARCHITECTURE.md#stored-data):

```sh
cp -R "DATA/analyses" "$P/analyses"

# with the old state of the code
uv run sprintsplit rerun "$P"/analyses/* --from selectAthlete
uv run sprintsplit export "$P"/analyses/* --out "$P/old"

# with the new state
uv run sprintsplit rerun "$P"/analyses/* --from selectAthlete
uv run sprintsplit export "$P"/analyses/* --out "$P/new"
diff -r -x analysis-data.json -x analyse.json "$P/old" "$P/new"      # no output: no change
```

The files are named in the language chosen in the app; do not change it between the two exports.

For the calibration, each analysis with its video:

```sh
uv run sprintsplit rerun "$P/analyses/ID" --from selectAthlete --video VIDEO --lane-width WIDTH
```

**3. All test videos**, if detection, contacts or calibration change; once with the old and once with the new state,
into separate folders. Lane width per folder from the reference values:

```sh
for video in VIDEOS/*.mov; do
  uv run sprintsplit analyze "$video" --out "$P/videos/$(basename "$video" .mov)" --lane-width WIDTH
done
uv run sprintsplit export "$P"/videos/* --out "$P/video-tables"
```

`analyze` recognises the type of run by itself; in the app it is chosen. Then compare: number and sides of the contacts,
speed and step lengths against the reference values, measured body height. Deviations need an
explanation.

**4. Checked keyframes:**

```sh
uv run sprintsplit validate "$P/analyses" --out "$P/report"
```

## Accuracy targets

| Quantity | Target |
|---|---|
| Keyframes and contact time | at most 1 frame |
| Angles | 3–5° |
| Distances with cones | 3 % |

## Annotating keyframes

1. Start the app with `SPRINTSPLIT_DEVELOPER=1 uv run sprintsplit`: only then does it show the tick below. Open the
   analysis and check touchdowns, toe-offs, movement onset and front block exit frame by frame: move what is
   wrong, add what is missing, delete only what does not exist.
2. If everything is right, tick **Keyframes fully checked** in the “Event” card. It records the keyframes in
   `annotation.json`; a later correction removes the tick.
3. `sprintsplit validate` compares the automatic keyframes with it. **Export → Raw data…** takes the
   `annotation.json` along.

## New recordings

Camera, cones and transfer as in [`RECORDING_AND_CALIBRATION.md`](RECORDING_AND_CALIBRATION.md). A complete set
comprises:

| No. | Discipline            | Frame rate | Special feature                               |
|-----|-----------------------|----------|-----------------------------------------------|
| 1   | Block start           | 240 fps  | standard recording                            |
| 2   | Block start           | 240 fps  | from the other side (running direction reversed) |
| 3   | Block start           | 120 fps  | standard recording                            |
| 4   | Block start           | 60 fps   | standard recording                            |
| 5   | Block start           | 120 fps  | portrait format                               |
| 6   | Top speed (flying)    | 240 fps  | standard recording                            |
| 7   | Top speed             | 240 fps  | from the other side                           |
| 8   | Top speed             | 120 fps  | standard recording                            |
| 9   | Top speed             | 120 fps  | second person clearly visible in the background |
| 10  | Top speed             | 60 fps   | standard recording                            |

If time is short, 1, 3, 6 and 8 first. Plus special cases:

| No. | What                                                           | What for                                    |
|-----|----------------------------------------------------------------|---------------------------------------------|
| 11  | block start or sprint at 30 fps                                | warning about the frame rate                |
| 12  | sprint against the light                                       | detection in difficult light                |
| 13  | slow motion saved slowed down                                  | changing frame rate, slow-motion factor     |
| 14  | sprint filmed panning without a tripod                         | behaviour when the camera moves             |

Note for each clip:

- athlete, body height, lane, lane width;
- frame rate, distance of the camera from the lane, cone spacing;
- for block starts: distance start line–front block and front–rear block;
- times or speeds measured.
