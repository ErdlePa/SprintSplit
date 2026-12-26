# synthetic-sprint

Synthetic recording, created with `generate.py` (fixed random seed). Only for unit tests with a known result; the golden tests run on more lifelike runs (`../../README.md`). The figure
runs at 2.1 m/s and is no yardstick for VMax contacts.

- **Scene:** side view, sprinter runs through the picture to the right; a smaller coach stands still at the right edge.
- **Format:** 1920 × 1080, 120 fps, 1.5 s (180 frames), no slow motion.
- **Device:** none (calculated).
- **Disturbances included:**
  - Noise of the joints (σ = 1.5 px).
  - Uncertain ankles (confidence below 0.3).
  - 6 frames without the sprinter (gap of 0.05 s).
  - 3 frames with swapped sides of the body.
  - 2 frames in which joint detection failed.

After a change to `generate.py`: run `python3 tests/fixtures/unit/synthetic-sprint/generate.py` and the unit tests that
read it.

## Estimating the body height

The figure has no body height of its own. From thigh and shin (190 and 185 px, without noise) the anthropometric ratios
give 764 px; the estimate on the smoothed poses is 2–3 % above that, mainly through the noise of the joints. The
figure's trunk does not have human proportions and is rejected by the median.

## Calibration

`calibration.json` sets 400 px per metre, so that distance metrics are calculated too (freely chosen, the figure has no
real size). The hips move at 850 px/s, that is 2.13 m/s.
