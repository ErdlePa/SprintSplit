<div align="center">

<img src="src/sprintsplit/app/support/logo.svg" width="120" alt="SprintSplit logo">

# SprintSplit

**Analyse your sprint technique from a simple video.**

Block starts and top speed · Mac, Windows and Linux · English and German · free

[Installing](#installing) · [Your first analysis](#your-first-analysis) · [Guide](docs/GUIDE.md)

<img src="docs/images/sprint.jpg" alt="A flying sprint as figures to scale, with contact times and step lengths">

</div>

Film from the side, add the video, and SprintSplit shows angles, contact times, step lengths and speed. Made for athletes
and coaches. Your videos stay on your computer.

## What it does

<table>
<tr><td nowrap><b>Measures every step</b></td><td>Finds the athlete, their joints and every ground contact by itself. See speed, centre of mass and angles right in the video, frame by frame.</td></tr>
<tr><td nowrap><b>Lets you correct</b></td><td>If something is off, drag it into place. The results follow at once.</td></tr>
<tr><td nowrap><b>Reports on one page</b></td><td>A PDF for every run: figures to scale, the key moments, left against right.</td></tr>
<tr><td nowrap><b>Shows progress</b></td><td>All runs of your athletes in one place, two runs side by side, values over time.</td></tr>
<tr><td nowrap><b>Exports</b></td><td>Videos with overlay and tables for Excel.</td></tr>
</table>

Block starts have a report of their own, from the set position through the first steps:

<div align="center">
<img src="docs/images/block-start.jpg" alt="A block start as figures to scale">
</div>

## Installing

Open the terminal, paste the line and press Enter. After a few minutes SprintSplit is among your apps. The same line
updates it later.

**Mac and Linux** (app “Terminal”)

```sh
curl -LsSf https://raw.githubusercontent.com/ErdlePa/SprintSplit/main/install.sh | sh
```

**Windows** (app “PowerShell”)

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/ErdlePa/SprintSplit/main/install.ps1 | iex"
```

## Your first analysis

1. **Film** from the side with a phone on a tripod, at 120 or 240 fps if possible. Put cones every metre on both lines of
   the lane: they tell the program how long a metre is.
2. **Create** an athlete with their body height, and a training session.
3. **Add the video**, trim it to the run and start the analysis.
4. **Open** the result with a double click.

<div align="center">
<img src="docs/images/calibration.jpg" width="80%" alt="An empty lane with the cones and lane lines the program has found">
<br>
<em>The program finds cones and lane lines by itself.</em>
</div>

Without cones it still measures angles and times, but lengths and speed only roughly.

**Read on:** [step-by-step guide](docs/GUIDE.md) · [how to film](docs/RECORDING_AND_CALIBRATION.md) · “Help” in the program

## Good to know

- The results are estimates and no medical advice.
- At the first start the program downloads its pose models from OpenMMLab.
- SprintSplit is free software by Paul Erdle under the [GPL](LICENSE), without warranty.

Technical details: [Development](docs/DEVELOPMENT.md)
