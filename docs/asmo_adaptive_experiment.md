# ASMO controlled adaptive improvement (v1)

Priority 5 adds an offline, fail-closed comparison contract. It does not alter
production prompts, the memory bank, or the generation workflow. Historical
accept/retry counts alone are not evidence that a prompt intervention works.

## Method

Use a matched baseline and candidate for every predeclared scene/seed pair.
Keep seed image, audio, scene requirements, model, workflow, runtime, seed,
dimensions, duration, sampler and all other render parameters fixed within
each pair. Change exactly one of: positive prompt, negative prompt or guidance
scale. Use the same versioned evaluator. Retain every planned pair, including
failed or inconclusive observations; never select the best retry.

The v1 engineering gate (not calibrated or a statistical significance test):

* At least five distinct planned pairs, with unique random seeds.
* Each pair must improve the declared primary metric by at least 0.05 on a
  0–1 scale, with no other metric decreasing by more than 0.02.
* Each candidate score must be at least 0.75, and candidate quality gate pass.
* All pairs must satisfy these rules. A smaller successful experiment is
  canary-only. Missing or inconclusive measurements cannot qualify.
* Even a successful experiment is only eligible for promotion review.
  No automatic promotion, memory write, prompt edit, or GPU operation.

Scores are higher-is-better on eight distinct dimensions: beat alignment,
action adherence, subject consistency, anatomy stability, background consistency,
camera adherence, visual quality, temporal consistency. The numerical scales
need a versioned, validated evaluator and human-quality calibration; the
existing feedback fields are not a substitute for these measurements.

Research basis: the [NIST paired observations handbook](https://www.itl.nist.gov/div898/handbook/prc/section3/prc311.htm)
supports comparing within matched pairs. [VBench++](https://arxiv.org/abs/2411.13503)
supports decomposing image-to-video quality into distinct dimensions and
checking alignment with human judgments. Neither source establishes the
numerical thresholds used here. Five pairs are a screening minimum, not proof
of statistical significance or broad generalization.

## File contract

The manifest is a JSON object with exact fields:
- version (1), experiment_id (short identifier), intervention (one of
  positive_prompt_sha256, negative_prompt_sha256, guidance_scale),
  primary_metric (one of the eight snake_case metric names),
  evaluator_sha256 (digest of versioned scoring implementation/config).
- baseline_settings and candidate_settings: objects with
  model_sha256, workflow_invariants_sha256, runtime_sha256,
  other_render_settings_sha256, positive_prompt_sha256, negative_prompt_sha256,
  guidance_scale, width, height, frames, fps, steps, sampler, scheduler.
  Digest the full corresponding canonical configurations; workflow invariants
  exclude the one intervened value, not unrelated settings. Use integers for
  dimensions, frame count and steps; numbers for fps and guidance;
  short identifiers for sampler and scheduler.
- pairs: 1–64 objects, each with pair_id, random_seed (unsigned 64-bit integer),
  seed_image_sha256, audio_sha256, scene_contract_sha256.

All digests are lowercase SHA-256. Run:

```powershell
python -m audio_analyze.asmo_adaptive_experiment seal --manifest experiment.json
```

Retain the seal before rendering. It prints the manifest digest and per-pair
baseline/candidate run-contract digests. The observation JSON contains exact
fields version (1), manifest_sha256, runs (list). Each run contains:
pair_id, arm (baseline or candidate), run_contract_sha256,
media_path (absolute or relative to observation JSON), media_sha256,
evaluator_sha256, measurement_status (measured or inconclusive),
quality_gate (pass, fail or inconclusive), scores (eight metric keys and
numeric 0–1 values when measured, empty object otherwise). Retain original
run receipts and generated artifacts. Missing runs remain visibly missing.

```powershell
python -m audio_analyze.asmo_adaptive_experiment compare --manifest experiment.json --observations observations.json --report comparison.json
```

The report must not already exist. It records manifest and observation hashes,
pair-level artifact hashes for paired runs, paired deltas and quality vetoes,
mean primary gain, thresholds and decision. It verifies bytes of supplied
artifacts, not the correctness of their decoding, evaluator claims or actual
settings; declared hashes do not authenticate execution or prove when the
manifest was sealed. Unique seeds and artifacts do not establish statistical
independence. A future runner/evaluator adapter must populate trustworthy
receipts and score actual outputs, including holdout scenes, before any
review can approve adoption. In the meantime this is a CPU-only comparator
and is deliberately disconnected from production promotion.

CPU tests (synthetic artifact bytes, no actual video evaluation):
```powershell
python -m pytest tests/test_asmo_adaptive_experiment.py -q
```
