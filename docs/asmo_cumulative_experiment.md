# ASMO cumulative learning / retention experiment — v1

This offline evaluator implements a conservative sequential experiment
contract for ASMO's policy/recipe-selection behavior. It does not train LTX
weights, implement a neural continual-learning algorithm, render, update
memory or authorize promotion. A successful report is eligible for review
only. The existing single-intervention comparator remains available.

## Why another gate?

A correction can improve one action while harming another, and small repeated
regressions can accumulate even if each individual revision appears acceptable.
The [continual-learning evaluation matrix concept](https://proceedings.neurips.cc/paper_files/paper/2017/file/f87522788a2be2d171666752f97ddebb-Paper.pdf)
motivates repeatedly evaluating earlier tasks. Research on
[adaptive holdout reuse](https://arxiv.org/abs/1506.02629) also motivates keeping
a final held-out panel distinct from a regression panel. These works inform
the experimental design, not numerical thresholds or a proof for ASMO.
See [cumulative learning research plan](asmo_compounding_learning.md).

## Contract

Predeclare P0 and at least two revisions (maximum eight policies total).
Each policy is a real saved configuration or snapshot with a SHA-256 and exact
immediate predecessor; every revision declares one target task and primary
metric. A context fixes one task, one random seed, input hashes and a hash of
all policy-invariant renderer settings (model, workflow, runtime, dimensions,
duration, FPS, sampler, steps, and other settings). The policy snapshot should
include the changed strategy and the one declared intervention being tested.
This contract checks hashes, not the semantic content or whether exactly one
intervention changed; use the existing single-intervention comparator in
addition when applicable.

Each task/split cell needs at least five contexts; every target task needs
both a regression and a final holdout cell. Context IDs and random seeds are
unique, and the regression and holdout panels must have disjoint seed-image
and scene-contract hashes. Different hashes alone cannot prove independent
subjects or scenes. Audio may be shared for a controlled soundtrack study;
use disjoint songs explicitly when testing cross-song transfer.

Render all policies against the same regression contexts. Render only P0
and the final frozen candidate on holdout (intermediate holdout rows are
rejected). Do not inspect or use holdout results to tune the sequence; this
offline contract cannot independently establish when data was observed.
If a regression predecessor fails, later steps are blocked and the holdout
is not scored. Keep every intended result/failed attempt; do not substitute
a selected best retry. Missing and inconclusive runs prevent eligibility.

### Screening rules (unchanged engineering thresholds from v1 comparator)

- Every targeted regression context must gain at least 0.05 in its declared
  metric compared with the immediate predecessor.
- On **every** regression context and metric, the candidate may not fall more
  than 0.02 below the maximum score of **any prior regression-eligible policy**
  (including P0). This high-water protection detects gradual erosion.
- Every measured candidate score must be ≥0.75 and candidate quality gate
  must pass. No averaging away individual vetoes.
- The final holdout must meet the same quality floors and nonregression
  protection against P0, and each targeted task/metric must gain ≥0.05 vs P0
  on every corresponding held-out context.
- Missing evidence is not a zero or a pass. Report mean incremental/cumulative
  deltas for each of the eight metrics, with scored/planned counts, plus the
  worst retention delta and context-level vetoes. Do not multiply percentages.

These thresholds are engineering screens, not calibrated significance limits.
The high-water method is conservative and can be sensitive to noisy
measurements and a winner's curse; calibrate the evaluator/repeat measurements
before deployment. The final holdout cannot test retention versus intermediate
policies that were not evaluated there. It tests transfer versus P0 only.
A positive result does not imply that all future outputs improve.

## JSON and CLI

Manifest fields (exact v1):

- `version` = 1, `experiment_id`, `evaluator_sha256` (SHA-256 of the
  versioned calibrated evaluator/config).
- `policies`: ordered list of `policy_id`, `policy_sha256`,
  `parent_policy_sha256` (null for P0), `target_task` and
  `primary_metric` (both null for P0).
- `contexts`: list of `context_id`, `task_id`, `split` ("regression" or
  "holdout"), `random_seed` (uint64), `seed_image_sha256`, `audio_sha256`,
  `scene_contract_sha256`, `render_settings_sha256`.
- Metrics: same eight names defined by asmo_adaptive_experiment.METRICS.

Run before collecting evidence to print the manifest hash and required
policy/context run-contract hashes:

    python -m audio_analyze.asmo_cumulative_experiment seal --manifest sequence.json

Observations JSON exact fields:

- `version` = 1, `manifest_sha256`.
- `policy_artifacts`: list of `policy_id`, `path` for saved policy snapshots.
- `runs`: list with `policy_id`, `context_id`, `run_contract_sha256`,
  `media_path`, `media_sha256`, `evaluator_sha256`,
  `measurement_status` ("measured" or "inconclusive"), `quality_gate`
  ("pass", "fail" or "inconclusive"), `scores` (all eight 0–1 values if
  measured; empty object if inconclusive).

Paths are absolute or relative to the observations JSON. Validate and compare:

    python -m audio_analyze.asmo_cumulative_experiment compare --manifest sequence.json --observations observations.json --report cumulative-report.json

The report cannot overwrite an existing file. It contains review eligibility,
predecessor chain, context-level outcomes and cumulative/retention data,
not raw artifact paths. Byte-hash verification is not signed runtime
attestation. Seed control, policy application and score validity need
independent execution/measurement evidence.

## Cost and current status

With only one target task, 3 policies and 5 contexts in each split, the plan
requires 25 render observations; the 2-task synthetic test uses 50. This is
a future validation contract, not permission to execute that many paid or
local renders. Today’s two cloud clips have no controlled seed and cannot
satisfy it. Use smaller exploratory tests to calibrate before committing
GPU/API budget. No additional rendering is performed by this module.

    python -m unittest discover -s tests -p test_asmo_cumulative_experiment.py -v

CPU tests use synthetic scores and bytes, and verify both two-step gains
and high-water erosion rejection, predecessor blocking, final holdout veto,
missing/inconclusive evidence, malformed/duplicate evidence, snapshot and
media hash binding, and write-once reports. Actual body observer inference,
human calibration, adequate holdout design, runtime provenance, and repeated
rendered observations remain prerequisites before promotion or production
learning. No automatic promotion is implemented.
