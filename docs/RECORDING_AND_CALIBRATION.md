# Recording and calibration

## Filming

**Cones** are the scale: without them, lengths and speeds are only rough estimates.

- Every 1 m exactly **on** both lines of the lane being run in, in pairs exactly opposite each other.
- At least 3 per row, better 5 or more. If need be, one row will do.
- Any colour except white and that of the track.
- Set the lane width in the app if it is not 1.22 m.

**Camera**

- On a tripod at hip height, from the side at right angles to the lane, 8–12 m away.
- Landscape, main camera (1×), 120 or 240 fps. 60 fps is enough for speed and step length, contact times are coarser.
- Most accurate with the camera at rest. Panning works too, see [below](#calibration). Do not zoom.

**Run**

- The athlete runs in the middle of the lane and is fully visible, for sprints over at least 5–8 m.
- For block starts, start line and blocks are in the picture.
- Good light, nobody between camera and athlete.

**Import**

- Transfer the original file, not through a messenger.
- Enter the body height in the athlete's profile; it is needed for the accuracy.
- Trim the video to the run, when adding it or later until its analysis.

## Calibration

The app looks for cones and lane lines by itself and works out from them where the camera stands. It then measures in the
plane the athlete runs in.

| Found | Result |
|---|---|
| Two rows of cones, or cones and lane lines | full perspective, most accurate |
| Lane lines only | perspective, scale along the lane less certain |
| One row of cones only | scale without perspective |
| Neither | scale roughly estimated from the body height |

**Accuracy:** the app compares the height it measures with the one in the profile and takes the frame rate into account.
About 97 % is very good; body proportions alone account for ±3 %.

**Panning camera:** works with both rows of cones, better 8 to 10 per row, and is a little less precise. Lengths and
speeds are measured while the athlete runs beside the cones, angles and times always.

### Correcting

If the calibration is off, choose “Calibrate” in the review. Removing wrongly detected points is mostly enough.

- **Cone:** click to set, drag or arrow keys to move, Backspace to delete.
- **Lane line, cross line:** two clicks each. A cross line runs at right angles to the lane, such as the start line.
- **“Recalibrate”** applies the changes, **“Discard changes”** takes them back, **“Detect again”** searches the frame shown.
