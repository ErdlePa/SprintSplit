# Getting started with SprintSplit

[Install SprintSplit](../README.md#installing) and start it. At the first start, choose the language and agree to the
download of the pose models.

## The first analysis

1. **Film:** from the side, with cones every metre on both lines of the lane. [More on filming](RECORDING_AND_CALIBRATION.md)
2. **Athlete:** under “Athletes”, create one with name and body height.
3. **Session:** under “Sessions”, create one and add the athlete with **+**.
4. **Recording:** choose the athlete, then “Add recording” and block start or VMax. Trim the video to the run.
5. **Analyse:** choose “Start analysis”. When it is done, a double click opens it.

On the Mac, “AirDrop” in the session adds videos as soon as they arrive.

## Checking the result

- **Athlete:** if the wrong person is marked, use “Choose athlete in the picture”.
- **Keyframes:** drag them on the timeline if touchdown or toe-off is off.
- **Joints:** drag them in the picture.
- **Lengths and speed:** if the accuracy is low, check the cones under “Calibrate”.

## Using the result

- **Results** shows metrics, steps and angles over time.
- **Compare:** select two analyses in the list.
- **Export:** PDF report, video or tables, also for several analyses at once.

Metrics, warnings and keys are explained in the program under “Help”.

## Backing up and removing

- **Backup:** quit the program and copy its data folder: `~/Library/Application Support/SprintSplit` on the Mac,
  `%LOCALAPPDATA%\SprintSplit` on Windows, `~/.local/share/SprintSplit` on Linux, or the folder chosen in the settings.
  Videos stay where they are and are not in it, except trimmed copies.
- **Removing:** run `uv tool uninstall sprintsplit` in the terminal and delete the app. Your data stays.
