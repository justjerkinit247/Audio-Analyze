# Priority 6 — Complete learning-loop CPU validation

The integrated LTX-ASMO loop now guards its three observation-writing stages
(policy, skill/strategy memory, and negative-prompt memory) against exact
replays. A SHA-256 receipt binds session identity, scene feedback and scene
result metadata file hashes; the skill/strategy receipt additionally binds
the visual critic report. Policy-dependent rankings are excluded from the
fingerprint. Each stage reserves its receipt exclusively before writing,
and marks it complete only after the writer returns. Replaying a completed
receipt skips the writer and still builds the next plan. An incomplete receipt
blocks automatic replay; inspect the state and restore/reconcile partial
writes before manually resolving it. Do not delete receipts merely to retry.

Receipts live under state_root/learning_receipts, outside the rotating active
directory. They are not authorization to change generation inputs.

The no-policy-update and no-memory-update options are now independent:
with both disabled, the integrated loop writes diagnostic/next-plan files
but neither persistent policy, memory nor learning receipts. Negative baseline
and subject rules remain available without initializing memory. Existing
standalone memory/planner commands retain their update defaults.

## CPU regression coverage

Run from repository root with the project installed:

```powershell
python -m pytest tests/test_asmo_complete_learning_loop.py tests/test_asmo_evidence_learning.py tests/test_asmo_adaptive_experiment.py -q
```

The new integration tests exercise actual session ingest, feature extraction,
critic, feedback, policy, strategy scoring, memory, planner and feedback
adapter modules against temporary state, plus the priority-5 offline comparator.
They check missing reviews, independent update controls, observed failure
candidates, exact replay, new session, interrupted receipt and a synthetic
five-pair promotion-review result that does not change production prompts or
memory. Review values and artifact bytes are synthetic, not decoded media;
audio is explicitly absent in these tests. Existing audio-enabled smoke tests
remain separate.

## Scope and limitations

This is a single-writer exact-replay guard for the integrated intelligence
loop, not a transaction across the underlying JSON/JSONL files. Do not run
concurrent writers to the same state root. Receipts do not retroactively
deduplicate old history, prevent changed/edited feedback from counting again,
or protect direct standalone memory update commands and other generation
paths. Review identity is still scene-based, not independently authenticated
against rendered video. Existing feedback values do not supply all eight
priority-5 metrics; no live evaluator or promotion path has been added.
Real clip measurement, artifact-bound scoring, held-out scenes and GPU
runtime validation remain necessary for an actual efficacy claim.

Research: [NIST AI RMF Measure](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf)
supports repeatable documented testing before deployment and documenting
limits; [Sculley et al., ML technical debt](https://research.google/pubs/machine-learning-the-high-interest-credit-card-of-technical-debt/)
identifies hidden feedback loops and system-level dependency risks. The
receipt and no-update behavior are GTRG-specific engineering controls, not a
claim of compliance or proof of actual video-quality improvement.
