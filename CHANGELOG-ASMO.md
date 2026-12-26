# ASMO changelog

Adaptive Semantic Motion Orchestration — independently versioned motion,
semantic planning, evaluation and adaptive learning engine.
See [version policy](docs/versioning.md) and [current versions](versions.json).

## 0.6.0-alpha.4 — 2026-12-20

- Extend the existing body motion observer to consume a completed Phase 4 run's exact retained scene checkpoints, with manifest, export, checkpoint, model and timestamp bindings. Draft status remains explicit; no calibrated scores or policy promotion. Synthetic/mocked CPU validation only.

## 0.6.0-alpha.3 — 2026-12-20

- Adds [cumulative policy experiment](docs/asmo_cumulative_experiment.md):
  offline fixed-panel evaluation of two or more successive revisions, byte-bound
  policy/media snapshots, predecessor checks, retention versus prior high-water
  scores and final holdout review.
- Adds synthetic tests of cumulative gain, slow regression, missing evidence
  and holdout veto; no production promotion, memory or renderer writes.
- Real body-observer calibration and cumulative GPU evidence remain outstanding.
  GTRG version unchanged.

## 0.6.0-alpha.2 — 2026-12-20

- Adds standalone offline body-part motion observer with optional CPU
  MediaPipe/PyAV video extraction, projected geometry, local prominence
  events, confidence/coverage abstention and feature-specific timing screens.
- Adds artifact/evaluator provenance and synthetic/mocked CPU tests.
- Diagnostic only; not yet real-clip calibrated, no automatic learning or
  production quality gate. GTRG runtime and version unchanged.
  See [observer documentation](docs/asmo_body_motion_observer.md).

## 0.6.0-alpha.1 — 2026-12-20

First formal independently tracked development baseline. The 0.6 marker
reflects the recent priority-six integrated-learning CPU milestone, not six
prior published releases, a numerical maturity score, or completion of all
six priorities on real media.

### Included at baseline

- Lyric/audio timing, motion ontology, beat-grid targeting, sync calibration,
  motion directives and prompt-injection support.
- Integrated LTX feedback analysis, policy, strategy memory and negative
  prompt memory; local semantic motion and beat-guide experiments.
- Read-only historical memory audit and durable candidate provenance.
- Evidence guards against missing measurements, untested negative prompts,
  unapproved strategies and exact replay in the integrated loop.
- Offline matched-pair adaptive evaluation contract with eight distinct
  quality metrics; CPU synthetic tests and review-only promotion eligibility.

### Evidence and limits

- Original ASMO subsystem merge: [1de07ef](https://github.com/justjerkinit247/Audio-Analyze/commit/1de07ef).
- Integrated loop: [da26f1c](https://github.com/justjerkinit247/Audio-Analyze/commit/da26f1c).
- Evidence repair: [3a7d6f3](https://github.com/justjerkinit247/Audio-Analyze/commit/3a7d6f3fe8a3eaaca74704953d88fcb7083c56ec).
- Adaptive evaluation: [01fce51](https://github.com/justjerkinit247/Audio-Analyze/commit/01fce518cec976428be1494e619889a095096a40).
- Integrated CPU learning validation: [c144c37](https://github.com/justjerkinit247/Audio-Analyze/commit/c144c37d8696ff0a5af341ba1d97d9ab4bb829bf).

The cloud motion canary is preliminary: no controlled random seed or
repeatable measured efficacy claim. Actual video scoring, evaluator
validation, held-out subject/model testing, and safe promotion on real
evidence remain open. The exact-replay guard is not a transaction or a
global deduplication guarantee.
