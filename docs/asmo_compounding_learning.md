# ASMO research direction: cumulative, regression-protected learning

## Current source assessment (2026-12-20)

ASMO is learning prompt/recipe selection and policy, not updating the weights
of the LTX generation model. Its beat-feedback module explicitly describes its
camera-compensated motion-speed peaks as screening proxies, not validated
semantic gesture timing. The frame observer samples frames for a narrative
pilot; the feature extractor includes prompt-word counts and human scorecard
fields. These are useful signals, but none is a calibrated per-body-part
choreography evaluator. The offline adaptive comparator screens one intervention
at a time; it does not yet measure a succession of promoted policies or retained
improvements. Integrated exact-replay receipts and evidence gates are valuable
prerequisites, not proof of continually improving generations.

The cloud LTX 2.5 candidate showed better visible motion by operator review.
Both arms used the same model; the added intervention was beat timestamps.
Unknown random seed and one pair prevent causal or cumulative conclusions.
No persistent learning was promoted in that canary.

## External research and implications

| Research | Implication for ASMO (proposed, not implemented) |
| --- | --- |
| [AI Choreographer / AIST++](https://openaccess.thecvf.com/content/ICCV2021/papers/Li_AI_Choreographer_Music_Conditioned_3D_Dance_Generation_With_AIST_ICCV_2021_paper.pdf) compares music and kinematic beats in 3D dance. | Explicitly evaluate movement accents rather than generic motion magnitude. Kinetic minima may be useful for direction changes, but not every move has its intended accent at a velocity minimum. Compare accent definitions against annotated video. |
| [VBench++](https://arxiv.org/abs/2411.13503) decomposes generation quality and validates against human preferences. | Keep beat, action, visual quality, identity, anatomy, background, camera and temporal consistency separate. A better timing score cannot excuse a broken body or identity drift. |
| [Motion-I2V](https://arxiv.org/abs/2401.15977) and [Motion Prompting](https://openaccess.thecvf.com/content/CVPR2025/papers/Geng_Motion_Prompting_Controlling_Video_Generation_with_Motion_Trajectories_CVPR_2025_paper.pdf) explore explicit spatial/temporal motion conditioning. | Prefer inspectable trajectories and body-part event plans where a renderer supports them. Compare the same model with text versus guided intervention; do not assume LTX supports another paper's interface. |
| [Gradient Episodic Memory](https://proceedings.neurips.cc/paper_files/paper/2017/file/f87522788a2be2d171666752f97ddebb-Paper.pdf) evaluates performance across prior and future tasks during continual learning. | Borrow the evaluation matrix concept for ASMO policy revisions and retained skills. ASMO does not implement GEM or neural-weight training. |
| [Safe Policy Improvement with Baseline Bootstrapping](https://proceedings.mlr.press/v97/laroche19a.html) uses the baseline under uncertainty. | Use conservative champion/challenger selection; fall back on previously approved scoped recipes when evidence is weak. No RL guarantees transfer to ASMO's different setting. |
| [The Reusable Holdout](https://arxiv.org/abs/1506.02629) addresses overfitting from repeated adaptive evaluation. | Separate development, regression, and untouched final test material. A continuously reused regression panel is not an independent holdout. |

## Highest-priority missing capability: semantic motion measurement

The first [offline observer pilot](asmo_body_motion_observer.md) now exists with synthetic/mocked validation. Real-clip measurement and calibration remain open; the research direction below defines the next acceptance work. Build and validate an offline observer before widening the render loop. For a fixed-camera,
full-body, single-subject dance pilot, decode frames with original PTS and source
audio alignment; retain pose/track confidence and visibility; measure
pelvis-centered body motion, hip displacement/rotation proxies, knee flexion,
and selected joint velocities. Distinguish translation, camera motion,
direction reversals and intentional held poses. Report explicit coverage and
uncertainty; do not infer reliable 3D rotation solely from 2D landmarks.
Start with a CPU-friendly candidate pose estimator, benchmark actual runtime,
and retain the existing camera-compensated flow as a complementary screen.
No new always-on GPU dependency by default.

Annotate genuine accents, off-beat motion, stationary subjects, camera-only
movement and deliberately syncopated movements. Compare measurement output
against held-out human annotations; use one-to-one event matching with
predeclared timing tolerance, precision, recall, signed timing error and
missed/extra accents. Do not promote any score until its scale and uncertainty
are calibrated. Keep artifact hashes, evaluator revision, actual model and
source input hashes. Produce measured or inconclusive, never fabricate absent
evidence. Body-part plans must match the actual requested action; a hip metric
does not validate hand articulation or instrument playing.

## How to demonstrate compounding rather than isolated improvement

1. Freeze and identify initial champion policy P0, including engine version,
   model family/checkpoint, relevant recipe constraints and evaluator revision.
2. Define contextual skill cells (action family, subject/framing, tempo,
   model, guidance mode). Learning in one cell is not automatically valid in
   another. A correction for hip bounces must not override lip sync or guitar.
3. Propose one attributable change P1 relative to P0. Use the existing
   adaptive experiment gate with measured, matched pairs and controlled seeds.
   Cloud seeds that cannot be controlled need repeated, randomized tests
   explicitly designed for that limitation; mark early pairs exploratory.
4. Re-evaluate previously approved cells; independently review all evidence,
   including failures. If improvement and retention gates pass, allow a
   versioned promotion to P1 with immutable predecessor and rollback data.
5. Propose P2 relative to P1, and repeat. Retest earlier skills and evaluate
   new/held-out subjects. Retain and combine compatible improvements; detect
   conflicting policies rather than concatenating prompts indefinitely.
6. Track a policy-by-task matrix against the unchanged P0 and immediate
   predecessor using comparable settings. Report cumulative gain versus P0,
   incremental gain versus predecessor, worst prior-task regression,
   newly learned skill count, transfer to unseen examples, uncertainty and
   cost/latency. Do not multiply percentages or sum incompatible scores.
   Growth may plateau or regress; ASMO should reject regressions, not claim
   guaranteed exponential improvement.
7. Keep regression material distinct from untouched final test material.
   Publish a final evaluation only when the policy is frozen. Roll back to
   the last approved context-specific policy if real new evidence regresses.

The [cumulative experiment contract](asmo_cumulative_experiment.md) now implements the offline fixed-panel review gate, with synthetic CPU validation only. First real acceptance experiment: two sequential eligible interventions, with
previously approved tasks and a new held-out task, explicit predecessor hashes,
and calibrated measurements. Report retained gain and any regression,
not just the best candidate. Existing five-pair screening minimum is not a
statistical guarantee. Machine-guided promotion stays disabled until real
measurement and review contracts pass. This is a design/research milestone,
not an implemented evaluator or proof of compounding improvement.

## Research queue

1. Body-part-aware observer and confidence/coverage contract.
2. Stable motion representation (phase, direction, amplitude, tempo and
   choreography event labels) across renderer adapters.
3. Sequential policy comparison, retention/rollback and context-scoped memory.
4. Boundary continuity: evaluate pose, velocity, subject identity and audio
   at scene joins, rather than just last-frame equality.
5. Renderer transfer: establish per-model capabilities and test text versus
   native trajectory guidance without assuming equivalent checkpoints/seeds.

Keep this work read-only/offline until the relevant evaluator and comparison
tests pass; never run additional paid or local GPU jobs without the existing
operator-approved test boundary.
