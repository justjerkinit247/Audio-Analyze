# ASMO body-part motion observer — diagnostic pilot v1

This offline observer adds a body-aware signal alongside ASMO's existing
camera-compensated foreground optical-flow screen. It does not replace that
screen, modify prompts, perform rendering, update memory, promote policy,
or validate anatomy, identity, semantic choreography or audio synchronization.
It is experimental and intentionally outside the production gate.

## Research basis and implementation

- [BlazePose](https://arxiv.org/abs/2006.10204) and [MediaPipe Pose Landmarker
  Python API](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker?tab=Python):
  lightweight human landmark tracking in video with a CPU option.
- [PyAV presentation timestamps](https://pyav.org/docs/stable/api/frame.html):
  use actual decoded PTS × time base, not guessed constant frame rates.
- [AIST++](https://openaccess.thecvf.com/content/ICCV2021/papers/Li_AI_Choreographer_Music_Conditioned_3D_Dance_Generation_With_AIST_ICCV_2021_paper.pdf):
  compares kinematic and music beats. Our selected 2D feature maxima are
  independent experimental accent proxies, not the paper's metric.
- [VBench++](https://arxiv.org/abs/2411.13503): retain distinct quality metrics;
  a better body-motion signal is not an overall quality score.

For upright single-person, fixed-camera full-body clips:

| Feature | Interpretation |
| --- | --- |
| Left and right knee flexion (degrees) | 180 minus projected hip–knee–ankle angle |
| Pelvis drop (torso units) | Vertical pelvis relative to ankle midpoint, normalized by projected torso |
| Left/right pelvis shift (torso units) | Image-axis lateral pelvis displacement relative to feet |
| Absolute hip-line tilt (degrees) | Projected hip line tilt; not a 3D hip roll or yaw |

Image x coordinates are aspect corrected. Relative geometry is invariant to
pure uniform zoom and translation, not camera rotation, cuts, perspective
changes, foreshortening, or camera-induced occlusion. Joint positions are
projected, not world-space. Feet may move and torso length may vary; those
effects can confound these measurements. Identity is not tracked across
frames and the detector may miss other people. Hip-shift "left" and "right"
describe screen directions, not anatomical left/right.

Per-feature visibility **and** presence must be ≥0.70 and coordinates must
be in frame. Multiple detected people are abstained. Nominal pilot minima
are 85% frame coverage, median effective FPS ≥20 and no timestamp gap >0.10 s.
Local peaks require two-sided prominence and valid observations in the
surrounding ≈0.18 s windows; event separation ≥0.20 s. The feature-specific
thresholds in source are engineering defaults only. The timing screen matches
requested feature-specific cues one-to-one within ±0.08 s (signed offsets,
missed cues, extra peaks, precision/recall); it abstains near boundaries or
missing observations at planned cues. No cue list means no timing screen.
These metrics are frame-coverage based (not time-weighted for VFR).
No correspondence to the original soundtrack is asserted: cue times must
be explicitly aligned to the first video frame by the operator.

## Offline operation (after active rendering ends)

Use an existing **project Python** environment (not ComfyUI embedded Python),
with compatible PyAV and MediaPipe Tasks packages and an independently
obtained official Pose Landmarker model file. No downloads are performed
by the observer or tests. Model asset licensing and compatibility are the
operator's responsibility. Package/model availability and real CPU runtime
must still be checked on the workstation before choosing a supported pin.
The video is decoded locally, CPU delegate is explicit; no remote APIs or
GPU generation. Input is limited to 30 s and 1800 frames.

Example (from repository root, using the installed project package):

    python -m audio_analyze.asmo_body_motion --video "clip.mp4" --pose-model "pose_landmarker_full.task" --out "motion-observer.json"

Optional `--cues "motion-cues.json"` with explicit metric-specific events:

    {"left_knee_flexion_deg":[0.5,1.5,2.5],"pelvis_drop_torso":[0.5,1.5,2.5]}

The output contains per-feature samples, evidence coverage, peak events,
optional timing screens, content hashes for video/model/cues/source, and
actual extractor library versions where available. Existing reports cannot
be overwritten. No existing GTRG manifests, memory or checkpoints are read
or rewritten. The report is not a signed proof of inference; no automatic
promotion path consumes it.

## Validation and next gate

    python -m unittest discover -s tests -p test_asmo_body_motion.py -v

CPU tests use synthetic landmark geometry, mock video/detector integration
and fake media bytes for report binding; no actual pose inference or decoded
real-clip accuracy is claimed. Units test projected joint angle, aspect
correction, camera-translation/zoom invariance, static and mistimed motion,
two-sided peak timing, confidence/multi-person abstention, missing cue
windows, timestamps, one-to-one matching and report non-overwrite.
 
Next: label real examples from baseline/candidate and independently
annotated held-out clips (correct motion, stationary subject, offbeat action,
camera-only movement, occlusion, rotation and syncopation). Benchmark actual
CPU cost, precision/recall, signed timing error, visibility coverage and
failure modes before linking to the existing adaptive evaluator. A 2D
observer alone cannot certify hip rolls. Later compare complementary pose,
tracking and semantic vision cues and verify real audio offsets.

## GTRG checkpoint handoff (alpha.4)

The existing CLI also accepts `--run-directory <completed Phase 4 run>` instead of `--video`. It verifies the terminal state, exact export, ordered retained checkpoints, anchors, master frame clock, declared quality classification and model/source hashes. Each scene receives an independent CPU observation on the actual retained frames. `--cues` in run mode is a map keyed by scene index, each value the same explicit body-part metric-to-times map used by standalone mode. Do not infer choreography cues from generic beat times. No scoring across cuts, audio-sync certification or automatic promotion. Real inference and calibration remain unverified.
