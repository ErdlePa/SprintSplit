# How the analysis works

What happens when a clip is analysed: the stages, their logic, what each needs and what it delivers. Which
code lies where is in [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Overview

```mermaid
flowchart LR
    video([Video]) --> extractPoses --> selectAthlete --> postProcess --> detectEvents --> metrics([Metrics])
    selectAthlete --> calibrate --> metrics
    video -- one frame --> calibrate
    corrections([Corrections by the user]) --> metrics
```

The way in brief; the table names all inputs.

| Stage (`PipelineStage`) | reads the outputs of                    | stored in                                  |
|-------------------------|-----------------------------------------|--------------------------------------------|
| `extractPoses`          | –                                       | `detections.json`                          |
| `selectAthlete`         | `extractPoses`                          | `athlete.json` (raw poses, track, direction) |
| `postProcess`           | `extractPoses`, `selectAthlete`         | `athlete.json` (cleaned poses, quality)    |
| `detectEvents`          | `extractPoses`, `postProcess`           | `events.json`, type in `analysis.json`     |
| `calibrate`             | `extractPoses`, `selectAthlete` + frame | `autocalibration.json`, `calibration.json` |
| metrics (not a stage)   | all, plus corrections and calibration   | not stored                                 |

The dependencies are in the code in `PipelineStage.inputs` (`pipeline/progress.py`). If a stage or its setting changes,
`Pipeline.recompute` recalculates it and all stages depending on it (`stages_to_rerun`). The video is only evaluated
anew if `extractPoses` has changed.

Pose detection takes by far the longest, so it is repeated only if it has to be. `analyze` and `rerun` print the time of
every stage.

**Shortcuts that change the result** and were therefore rejected:

- Tiles only when needed: other joints in almost every frame, and some athletes are found only in a tile.
- Poses only for the tracks themselves, without the people beside them: often another athlete is chosen.
- Choosing the poses only after the tracking of stage 2: frames with a contact are missing.
- CoreML as the default: other joints, and fewer people found.

## The stages in detail

### 0 · Preparation

- **Logic:** when trimming, the app creates a lossless, shorter copy (`video.trim`). Before the analysis it checks the
  video's fingerprint. For a repeated analysis `AthleteSelection.find_again` looks for the previous athlete in the new
  tracks: the candidates are the track that first shows them at their usual size and the one that shows them the
  longest; the one whose following fits them best is taken. Corrections are thus kept.
- **Needs:** video, frame range, for a repeated analysis the stored raw poses of the athlete.
- **Delivers:** track id and start frame of the athlete found again (otherwise nothing is prescribed).

### 1 · `extractPoses`: people, poses, camera movement

Code: `pipeline/source.py` (`VideoPoseSource`), `pose/rtmpose.py`, `core/prospects.py`, `core/camera.py`.

- **Logic:** two passes through the video, because only the whole clip shows who the athlete could be.
  1. The frames of the frame range are decoded in order (`VideoReader`, times from the presentation timestamps, divided
     by a given slow-motion factor). Several frames are worked on at once, one per thread on the CPU
     (`PoseEstimator.at_once`); the order stays.
  2. RTMDet-nano (320×320) looks for people in the whole picture and in two overlapping tiles (`tile_share` 0.6);
     without tiles the crouching or small athlete is missed. Duplicate boxes and parts of a person are removed
     (`_suppress`).
  3. Every 0.1 s `CameraTracker` matches the background (leaving out the boxes of people): shift, zoom and a homography
     of the ground.
  4. `prospects.posed` joins the boxes into tracks and rates them as the athlete is rated later (size, distance, speed
     without the panning). Poses go to the best track, to every one with at least 20 % of its rating, to all people up
     to 0.3 box heights around these (±0.1 s) and, for a repeated analysis, to whoever stands where the previous athlete
     stood.
  5. Boxes that only reach down to the knees are extended to the feet if the frames before and after show the same
     person completely (`prospects.uncut`).
  6. Second pass: RTMPose-m Halpe-26 (256×192) estimates 26 joints with confidence for these boxes. The other people
     keep only their box (`RawDetections.unposed`). If the user clicks one of them in the review, `source.pose_person`
     calculates their poses afterwards.
- **Needs:** video, slow-motion factor, frame range, `DetectionSettings`, `TrackingSettings`, for a repeated analysis
  the raw poses of the previous athlete.
- **Delivers:** `RawDetections`: times, the people with poses per frame (`PoseCandidate`), the boxes of the others,
  frame rate, picture size, failed frames, analysed range, camera samples.

**Slow motion:** without a factor from the user, `core.slowmotion` checks after the first run of stages 2 and 3 how fast
the legs alternate. If that only fits a recording at 120 or 240 fps saved as a slower file (at most about 60 fps; below
1.4 steps/s at 30 fps, a sprint has 3.5 to 5), the times are converted to real time and stages 2 and 3 repeated. If only
part of the clip is slowed down (this would give steps nobody runs), the factor stays 1. The factor found is in the
manifest and in the library, together with whether the user gave it; their 1 (real time) counts too. If another athlete
is chosen, a factor that was found is determined anew. If the factor changes, `save_result` converts the times of the
corrections along. The metadata does not reveal it: Apple's `full-frame-rate-playback-intent` is 0 for normal clips too.

### 2 · `selectAthlete`: following the athlete

Code: `core/tracking.py` (`PoseTracker`: tracks, choice), `core/following.py` (`AthleteSelection.select`: following).

- **Logic:**
  1. Duplicate people of a frame count once. `PoseTracker.tracks` joins the detections into tracks: every person is
     looked for where they should be after their path so far, and only at a similar size.
  2. Every track is followed from the frame in which it is fastest, forwards and backwards (`_follow`). If the athlete
     is lost or the track jumps, the search continues around the expected place. Whoever stood there before, has a
     different size or moves differently is somebody else.
  3. `main_track` chooses the fastest large runner, with the panning taken out. They are followed once more from their
     first frame, so that the result does not depend on which track led to them. If they are lost in the process (more
     than 10 % of the frames), the first result stays.
  4. No switch of person within a clip; once the athlete has left the picture, the track ends.
  5. Running direction from the hips, without the panning: if the camera overtakes the athlete, they move backwards in
     the picture.
  - If the user clicked a person or there is a previous athlete, only this track is followed, from the prescribed frame
    on.
- **Needs:** `RawDetections` (with camera samples), `TrackingSettings`, optionally track id and start frame.
- **Delivers:** `AthleteSelection`: track id, raw poses (`PoseSequence`), running direction.

### 3 · `postProcess`: cleaning the poses

Code: `core/athlete.py` (`AthletePoses.post_process`), `core/processing.py` (`PosePostProcessor`, joint corrections),
`core/leftright.py`, `core/outliers.py`, `core/gait.py`, `core/smoothing.py`, `core/quality.py`.

- **Logic:** two passes of `PosePostProcessor`, each made of `repaired` (confidence, left/right, outliers; the slow
  part) and `finished` (joint corrections, motion model, smoothing). `repaired` runs a second time only if the first
  pass finds swapped legs, and is kept for the next joint correction:
  1. **First pass** without knowledge of the steps. From it, `alternating_legs` tells where the legs are swapped (they
     are swapped back in flight, where they jump the least), and `detect_contacts` the stride duration (`stride_time`),
     with the same `ContactSettings` as `detectEvents`.
  2. **Main pass** with swapped legs, stride and the user's joint corrections: confidence filter → left/right over the
     whole clip → outliers (`OutlierFilter`: first impossible leg postures, then blocks and jumps, then stretched bones;
     then filling in) → joint corrections → motion model (`follow_strides`: every limb against itself one stride before
     and after, never against the other side) → filling gaps → Butterworth smoothing
     → removing and filling the impossible again → joint corrections again, so that they are exact.
  - Beside that, `RecordingQuality.assess` rates the recording:

    | Note | when |
    |---|---|
    | Frame rate | rated down clearly below 60 fps, slightly below 100 fps |
    | Athlete very small | thigh and shin together below 8 % of the picture height, from about 14 m away |
    | Athlete often not detected | in fewer than 80 % of the frames between running in and running out; whoever is at the edge in the first frame or only then starts running was there before |
    | Joints uncertain, legs missing, detection failed | average confidence below 0.5; legs in fewer than 70 % of the frames; more than 2 % failed |
    | Camera moves | only for detections without a homography of the ground: the calibration cannot follow the camera |
- **Needs:** `AthleteSelection`, failed frames, analysed range, camera samples, `PostProcessingSettings`,
  `ContactSettings`, `PoseOverrides`.
- **Delivers:** `AthletePoses`: raw (unchanged), processed, direction, quality.

### 4 · `detectEvents`: type, contacts, keyframes

Code: `core/modes.py`, `core/contacts.py`, `core/topspeed.py`, `core/blockstart.py`.

- **Logic:** in the app the type is always chosen. Without one (command line, old analyses) `classify` decides: set
  position found → block start, otherwise the trunk lean at the beginning.
  - **VMax:** `detect_contacts` (toe rests on its footprint, camera movement taken out, missed contacts between two of
    the other foot searched for), then `top_speed_keyframes`: mid-stance, maximum knee lift, maximum hip extension. Here
    the touchdown counts when the foot is still further from the footprint than for the block start
    (`KeyframeSettings.touchdown_tolerance_share`): the foot coming in fast arrives more slowly in the smoothed poses.
  - **Block start:** set position, movement onset, leaving the blocks, then the contacts of the rest. No block time is
    reported: the movement onset in the video is too imprecise for that.
  - Events lie on whole frames: touchdown is the first frame on the ground, toe-off the first without contact.
- **Needs:** processed poses, direction, camera samples, `ContactSettings`, `KeyframeSettings`, `BlockStartSettings`,
  `ModeSettings`, the type chosen.
- **Delivers:** `EventSet`, type and its confidence.

### 5 · `calibrate`: cones, lane lines, camera

Code: `pipeline/autocalibration.py` (course), `core/features.py` (search in the picture) with `cones`, `lines`,
`linetrace`, `core/autocalibration.py` (decision) with `conefit`, `lanes`, `conepath`. Setup for filming:
[`RECORDING_AND_CALIBRATION.md`](RECORDING_AND_CALIBRATION.md).

- **Logic:**
  1. `read_scene` reads the first analysed frame and the focal length from the video metadata.
  2. `find_features` looks in the picture for:
     - Cones of any colour around the athlete's foot points (deviation from the local colour of the track).
     - A rough camera: with two rows from the cones alone, otherwise also from the lines searched for in the whole
       picture (`find_lines`; also if no line can be traced with two rows).
     - With it, the lines of their lane and of one on each side, traced through the picture (`track_lines`), and with
       the camera sharpened by them the cross lines, such as the start line (`lines_across`; not behind people).
     - Lines beyond a green strip are left out (not a whole lane apart).
     - Cones of a row stand on the same ground and about as far apart as 1 m beside the athlete looks (0.42–2.5 of their
       height in the picture): slots of the starting blocks and lamps behind the track do not count, and with cones
       every 0.5 m every second one counts.
     - The search keeps clear of all people. Cones close to one are added afterwards if they stand exactly where the row
       continues.
  3. `autocalibration.calibrate` fits the camera and decides:
     - Cones (`calibrate_from_cones`): two rows tell which line is which; otherwise all starting values and assignments
       are calculated roughly and only the best three precisely. If this camera measures the athlete below 1.0 or above
       2.6 m, it is rejected. Otherwise the body height is not used, it only checks.
     - Without cones, the camera from the lane lines counts only if it measures the athlete at most 7 % away from their
       body height (`LANE_HEIGHT_TOLERANCE`): filmed from the side the lines are almost parallel, and the scale along
       the lane stays loose.
     - Otherwise the body height is the scale.
  4. If the camera pans (`camera.pans`), `read_scene` looks for the cones in all frames that show the athlete close by
     (every 0.025 s; with more than 160 frames a rough pass first looks for the place with the cones) and calibrates in
     the frame with the most. `conepath.follow` goes from there forwards and backwards frame by frame and then fits all
     cameras together, with every cone allowed to stand a few millimetres off its place.
  - Features edited by hand are kept; the search in the picture is then left out.
- **Background:**
  - The distortion of the lens is taken out for the devices it was measured with (`_LENSES`): otherwise a runner halfway
    to the edge appears faster than in the middle.
  - The athlete's plane follows their footprints, also aslant through the lane. The feet stand beside it by a typical
    distance (15 cm at the start, 3 cm at top speed). The depth is not adjusted to the measured body height: that makes
    athletes slower on one side of the picture.
  - Accuracy (`core/heightcheck.py`): height measured from ankle to nose in four sections of the run against the
    profile, and the mean error of a contact time at the frame rate, added by their squares. 100 % takes 200 fps.
- **Needs:** one video frame, all people per frame (boxes to mask them; only possible athletes have poses for upright
  people and the height of the ground), camera samples, the raw poses of the athlete, lane width, focal length, body
  height. Not the post-processing and not the events.
- **Delivers:** `AutoCalibration`: features found, method, height checks, `Calibration`.
- **Who calls it:** the app's queue and `sprintsplit analyze` (can be switched off with `--no-calibration`);
  `Pipeline.recompute` and `rerun` without `--video` leave it out.

### 6 · Metrics (not a stage)

Code: `AnalysisResult.metrics`, `core/compute.py`, `core/placement.py`, `core/distances.py`; catalogue:
`core/metrics.py`.

- **Logic:** with a calibration, `measured_view` places the poses on the athlete's plane (position in the lane from the
  stance foot, only from detected toes, never from filled-in ones; in a panned clip only near the cones). Then angles at
  the keyframes, durations and, with a calibration, distances and speeds.
- **Three speeds:**

  | Metric | Meaning |
  |---|---|
  | `step.velocity` | average per step, fits step length times frequency |
  | `center_of_mass_speeds` | per frame the momentary speed of the centre of mass over 0.1 s, shown in the video |
  | `run.topSpeed` | VMax: highest average over a stride, in which braking and pushing off, left and right cancel out |

  Only `run.topSpeed` is comparable with the top speed of the 1080 Sprint, which its manufacturer defines as the peak of
  the filtered curve without the variation within a step. In a panned clip it is taken between the outermost cones
  (`Calibration.between`) if a stride fits there. The 1080 measures the whole run, the camera only the section
  in the picture: if the athlete still gets faster at the edge of the picture, the 1080 is higher.
- **Frame rate:** values at touchdown and toe-off (touchdown distance, shin and push-off angle, foot speed) apply to the
  first frame on the ground or without contact and are not comparable between clips at 60 and at 120 fps. At 60 fps they
  differ on average, e.g. 4 cm for the touchdown distance and 3° for the shin. Contact times are not biased.
- **Uncertainty:** every value carries one; for times, angles, speeds and touchdown distance it includes an inaccuracy
  of one frame. It is in the export.
- **Needs:** processed poses, direction, events with the user's corrections, type, calibration, body height, camera
  samples, `MetricSettings`.
- **Delivers:** the metrics; only the columns of the library hold a copy.

## Stepping in while developing

- `sprintsplit rerun FOLDER --from STAGE [--video VIDEO]` recalculates a stored analysis from one stage on and prints
  the time per stage; with `--video` the calibration too.
- `sprintsplit analyze VIDEO --out FOLDER [--no-calibration]` analyses without the user interface.
- If a stage changes its result: raise `PIPELINE_VERSION` and its version in `STAGE_VERSIONS` (`pipeline/versions.py`);
  only it and the stages depending on it are then recalculated. `calibrate` has no stage version, because every run of
  the queue calibrates anew: there only `PIPELINE_VERSION` rises.
- Experiments only with a copy of the library (`SPRINTSPLIT_DATA_DIR`). Checking against the test videos:
  [`TEST_VIDEOS.md`](TEST_VIDEOS.md).
