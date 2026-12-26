"""Which version of the analysis computed a result, and what every version changed."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from sprintsplit.pipeline.progress import PipelineStage
from sprintsplit.pipeline.result import AnalysisManifest

PIPELINE_VERSION = 42
"""Raise it whenever a change alters stored results or the calibration; older analyses are then offered for
recomputation. Raise the changed stage's version in `STAGE_VERSIONS` with it.

- 1: first release.
- 2: running direction from the raw instead of the processed poses.
- 3: RTMPose (Halpe-26) with heel and toes.
- 4: stage `detect_events`: mode and keyframes.
- 5: toes or ankles, and the lean of a cut-off start, judged by the frames with the athlete only;
  the athlete is looked for again where the track is lost or jumps to somebody else.
- 6: camera movement measured during pose detection; a moving camera is a quality issue.
- 7: a person found twice in a frame counts once; the athlete is not taken over by a track that switches to
  somebody passing, nor by a much smaller or larger person.
- 8: block start: the front foot leaves the block at the push-off (triple extension); hip and ankle angle.
- 9: measured on the athlete's plane where the calibration tells the camera; the other foot's contact is
  looked for between two of the same foot; keypoints off their way or stretching a bone are put back.
- 10: each leg on the plane its foot stands in; a contact found between two of the other foot ends where
  the foot lands and leaves, not where it is down most clearly.
- 11: the athlete chosen by itself is the fastest person (with the camera's panning taken out), not the one
  in the picture longest.
- 12: left and right limbs decided over the whole clip by how they cross; the athlete's speed is the median
  step of consecutive frames; the feet stand where they are nearest the camera.
- 13: a ground contact lasts as long as the toe rests on its footprint (with the camera's panning taken out);
  of two rests of a foot without a swing between, the lower one counts.
- 15: persons are also looked for in two tiles of the picture, parts of a person are dropped; no left/right
  exchange at a resting foot; block start: the movement begins on the last way out of the set position, and
  the front foot's rests in the block are no contacts, and the foot spacing in the blocks is measured on
  the lane's plane.
- 16: touchdown and toe-off lie nearer to the foot's rest (touchdown was about 2 frames early at 100 fps),
  rests of a rolling foot are one contact from the first rest on, the set position is marked 0.5 s before
  the movement onset instead of in the middle of the still phase, the movement onset is the neck's (the hips
  follow later), no legs exchanged for a contact that fell into two, and a last touchdown whose toe-off the
  end of the data hides is kept.
- 17: the ground is followed while the camera moves (a homography per camera sample): the calibration, its
  cones and lane lines (and the feet of a step measured without a camera) are carried to every frame by it
  instead of by the background's shift.
- 18: a toe-off as the athlete runs out of the picture is not before the foot rolls off (the toe's keypoint
  drifts at the edge); no take-off angle where the body is at the picture's edge.
- 19: a footprint belongs to one foot, whichever toe the detector finds on it; before, the legs could be
  exchanged in the middle of a contact, with touchdown or toe-off far off and a wrong takeoff angle. The
  automatic calibration trusts the cones over lane lines that disagree, and beside blue cones takes only
  the lane lines of their own track.
- 20: calibration from the lane lines followed through the picture and the lines across them; a blue cone
  with a hidden foot belongs to its row.
- 21: a blue cone stands opposite a green one, which tells the calibration how the camera is turned.
- 22: the athlete's height takes no part in the calibration any more; it checks it.
- 23: no depth adjusted along the athlete's way (it made them slower from left to right); a row of blue
  cones must be spaced like the green one; following the athlete starts where their track shows its
  usual size, not on somebody small it began with; the athlete's plane lies midway between the left and
  the right foot; at top speed the speed is a straight line's slope over a stride.
- 24: legs no body can take are dropped before the outliers are judged and never rebuilt from their
  neighbours: a knee bent forward, a heel or toe far from its ankle, a leg drawn on top of the other one;
  a limb's keypoint is put back against its parent only for gaps up to `window`, a foot's up to `refill`;
  no knee bent forward is left after filling and smoothing.
- 25: a limb's keypoints are checked and filled against the same limb a stride before and after (`gait`),
  never against the other side's; gaps the strides put out of the picture stay empty.
- 26: once the athlete has run out of the picture, nobody is followed any more (`tracking`): the track
  was often handed to somebody standing at the edge.
- 27: at top speed a touchdown counts from farther off the footprint (`KeyframeSettings`): it came a frame
  late, contacts a frame short.
- 28: without cones, the lane lines' camera counts only if it measures the athlete about as tall as they are
  (it was off by up to a factor of 15 in speed); else the body height gives the scale.
- 29: cones of any colour, also mixed within a row, looked for around the athlete's lane, whose two lines the
  rows stand on; only that lane and the ones next to it are followed. Somebody much smaller in the background
  (or a trolley taken for one) no longer ends the athlete's track.
- 30: the calibration keeps the camera as fitted to all cones, not bent to the end cones of the row.
- 31: the calibration knows how the lens bends the lane lines; with it the athlete's plane at top speed
  follows their footprints aslant through the lane.
- 32: the bends of the phone's lens are taken out where they were measured (iPhone 16 Pro Max, 1080p at
  120 fps).
- 33: a person's box cut off at the knees is made whole before their pose is looked for; no ground contacts
  under 60 ms; the speed shown with every frame is the momentary one.
- 34: only boxes of somebody whom the longer ones just before and after show whole on the same way are made
  whole, not those of somebody sitting whom the athlete passes. Cones are a plausible metre apart and stand on
  the same ground: no slots of a starting block, no lamps behind the track, and cones every half metre are not
  taken for a metre apart; cones joined by the line they stand on are told apart. No lane lines from beyond a
  strip of infield, and no camera from cones that measures the athlete as tall as nobody is. Which foot is
  nearer the camera follows from the way they run.
- 35: cones that show close beside a person continue their row: somebody standing by the camera hid them.
- 36: the running direction is told without the camera's panning (`selectAthlete`): an athlete the camera
  overtook seemed to run the other way, with all angles mirrored.
- 37: a panning camera is followed by the cones (`core.conepath`): calibrated in the frame that shows most of
  them, not in the first, and measured beside them. No lengths while the camera pans and the
  cones do not tell its way, unless a scale was set.
- 38: the start line and other lines across the lanes are found wherever they lie: near the camera they often
  fell between the places looked at. Not looked for in people. With two rows of cones the camera is fitted to
  them first, which tells which line is which: the same calibration, sooner.
- 39: a video saved in slow motion (120 or 240 frames a second played at 30) is told by its steps
  (`core.slowmotion`) and analysed in real time, unless the user gave a factor.
- 40: a person is looked for where they go next, not where they were, and is nobody of another size: an
  athlete passing somebody was lost for up to 0.1 s, with a ground contact in it, and at 60 frames a second
  often for the rest of the clip. A wrong keypoint no longer drops the good ones after it (`postProcess`), and
  legs exchanged back are so from where the detector exchanged them: touchdowns came up to 80 ms late.
- 41: a footprint's height is judged by those the picture shows at that moment, carried there with the ground:
  a panned lane bends, and one line through the whole way dropped contacts at its ends, others with every
  cut (`detectEvents`, `postProcess`, which follows the strides the contacts tell). With a panning camera the
  top speed is looked for between the cones, where the athlete's place is most exact (`Calibration.between`),
  each cone may stand a little off its place, and only footprints near the cones tell where in the lane the
  athlete runs (calibration only): the panned recording of a run came out 0.12 m/s faster than the tripod's,
  now 0.08.
- 42: no warning about the frame rate from 100 frames a second on, instead of 120 (`selectAthlete`).
"""

STAGE_VERSIONS: Mapping[PipelineStage, int] = MappingProxyType(
    {
        PipelineStage.EXTRACT_POSES: 3,
        PipelineStage.SELECT_ATHLETE: 5,
        PipelineStage.POST_PROCESS: 3,
        PipelineStage.DETECT_EVENTS: 4,
    }
)
"""The version of each stored stage's code. Raise a stage's version whenever a change alters its output: that
stage and those depending on it are recomputed, the stages before it are kept; for pose detection, the video
is analysed again. The calibration is saved apart and made anew with every run of the queue.

Only persons who could be the athlete get poses (`core.prospects`) and the camera leaves out the
detector's boxes instead of the skeletons'. That alone left pose detection at version 1: earlier detections
hold everybody's poses, more than today's, and gave the same events. Version 2 makes cut-off boxes whole,
which is worth analysing the videos again: in some clips a quarter of the frames lacked the feet.
Version 3 leaves those of bystanders as they are, which in other clips had cost the athlete's track."""

_WITHOUT_STAGE_VERSIONS = 26
"""The last pipeline version whose manifests do not keep the stages' versions: its results are those of
version 1 of every stage."""
_SAME_DETECTIONS_SINCE = 17
"""The pipeline version since which pose detection (models, tiles, camera) is that of version 1."""


def stage_versions(manifest: AnalysisManifest) -> dict[PipelineStage, int]:
    """The versions of the stages that computed the stored result; 0 for a stage that is outdated
    for sure."""
    if manifest.stage_versions is not None:
        return dict(manifest.stage_versions)
    version = manifest.pipeline_version
    return {
        stage: int(
            version >= _WITHOUT_STAGE_VERSIONS
            or (stage is PipelineStage.EXTRACT_POSES and version >= _SAME_DETECTIONS_SINCE)
        )
        for stage in STAGE_VERSIONS
    }
