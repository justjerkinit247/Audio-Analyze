# GTRG changelog

Gospel Twerk Reel Generator - independently versioned application and production integration.
See [version policy](docs/versioning.md) and [current versions](versions.json).

## 0.18.0-alpha.3 — 2027-01-01

- Add local LTX model discovery and component routing to the existing AAOContinuous node. Automatic selection resolves compatible encoders and VAEs and compiles only the selected child render path. Existing workflows remain in place.
- Support explicit local profiles for renamed models and split LTX 2.5 components. Add guarded adapter and diagnostics upgrades. Automatic routing uses prompt-only motion.
- Report fast-disk launch settings in the existing PowerShell launcher. CPU graph and discovery tests cover routing. Live ComfyUI and GPU performance remain unverified.

## 0.18.0-alpha.2 — 2027-01-01

- Restore the native LTX 2.3 development and distilled and LTX 2.5 choices to AAOContinuous. The saved production workflow's LTX 2.3 selection was rejected by the routed-model allowlist.
- Update the guarded adapter installer to recognize the exact preceding routed build from its audited backup. CPU tests cover saved model validation and child graph compilation. Live ComfyUI registration and GPU rendering remain unverified.

## 0.18.0-alpha.1 - 2026-12-31

- Add a GTRG/ASMO ComfyUI model selector for LTX Video 0.9.6 2B distilled/dev and original LTX-2 19B distilled. The generated editor switches the visible checkpoint, text encoder, scheduler and latent connections. It retains ASMO, scene continuation, original audio and optional rhythmic export.
- Add guarded workflow installation and missing-model checks. The first-generation 2B distilled model is the default. CPU graph and simulated editor tests cover switching. Live ComfyUI registration and GPU rendering remain unverified. ASMO version unchanged.

## 0.17.0-alpha.2 - 2026-12-28

- Repair the connected IC-LoRA latent canvas before the child render is submitted: read the selected motion LoRA header, align seed, latent and track dimensions to the reference grid, retain the existing decoded-output scaler and fail early on unsupported connections or dimensions. The reported 288x512 latent with a 320x576 guide now uses 320x576 internally and retains 288x512 output. The saved editor and ASMO behavior are unchanged.
- Extend the guarded recovered-adapter installer to recognize the previous five-profile build. Evidence: 13 targeted CPU tests passed (dimension regression, model routing and exact recovered-adapter installation). No GPU validation or production render performed; live runtime stability remains unverified. ASMO version unchanged.

## 0.17.0-alpha.1 — 2026-12-27

- Milestone: a single connected production canvas now compiles the selected native LTX 2.3 dev or distilled FP8, either LTXV 0.9.6 2B checkpoint, or LTX 2.5 distilled GGUF prompt-only child route. All retain the existing audio planning, scene/checkpoint chain, original soundtrack and optional rhythmic editor/export. Preserve saved canvas and existing recovered LTX 2.5 guided route.
- LTX 2.3 distilled FP8 uses its own checkpoint and no additional distillation LoRA; LTX 2.5 uses its independent UNET, GGUF text encoder and separate audio/video VAEs without IC-LoRA. The component files were located in the configured workstation model libraries, including E:/AI_MODELS. The standalone LTX 2.3 Q2 GGUF transformer is not exposed until its matching components and execution route are verified.
- The guarded workstation installer supports the audited original pair and the recognized preceding installer build with its original backup, preserves the prior guided route and refuses unknown source changes. Evidence: 38 targeted CPU tests passed, 5 skipped, 4 subtests passed, including all five controller paths from the actual recovered adapter in a temporary test directory. No GPU render, paid API or media inspection. Live workstation installation and runtime stability remain unverified. ASMO unchanged.

## 0.16.0-alpha.2 — 2026-12-27

- Add guarded workstation installer for the exact audited recovered adapter pair. Integrate 2B dropdown routing without replacing the recovered LTX 2.5 guided path, existing workflow files, package dependencies or other adapter modules. The default invocation is read-only; explicit --apply requires the idle server to be closed, saves the original pair and a receipt, refuses unknown sources, and recognizes an identical repeated installation.
- Evidence: read-only installation preparation against the actual workstation source succeeded; 7 CPU tests passed, including a temporary-directory backup, apply, repeated install, server guard, unknown-source refusal and four-model dropdown contract. No live workstation files were changed, no generation was queued, and runtime rendering remains unverified. ASMO unchanged.

## 0.16.0-alpha.1 — 2026-12-27

- Milestone: select native LTX 2.3 22B FP8 or either installed LTXV 0.9.6 2B checkpoint in the AAOContinuous model dropdown. Compile a compatible child render graph when switching from the standard joint A/V canvas; preserve the saved editor, seed/audio planning, ASMO checkpoint handoff, original soundtrack, rhythmic editorial pipeline and resume fingerprint.
- The 2B path uses the LTXV T5 encoder, checkpoint video VAE, video-only latent/scheduler and fixed portrait dimensions; excludes 22B-only text encoding, joint audio latents and IC-LoRA dependencies from the executed child path without removing them from the saved canvas. Distilled profile uses 8 steps/CFG 1, dev profile 20 steps/CFG 3; defaults are not live benchmarks. Missing checkpoint or encoder stops before run allocation.
- Validation: 33 targeted CPU tests passed, 5 skipped, 4 subtests passed; no paid API, GPU render or generated-media inspection. Native runtime and workstation adapter installation remain to be verified. Select prompt_only for the 2B profiles. GGUF and other renderer families are not yet supported by this adapter; the existing LTX 2.3 native route is preserved. ASMO remains 0.6.0-alpha.4.

## 0.15.0-alpha.1 — 2026-12-26

- Milestone: optional three-layer rhythmic editorial assembly based on Barron's manual Resolve technique. Plan continuous base coverage, rhythmic overlay cuts/fades and independent performance accents with optional pre-beat gaps; durations and FPS remain adjustable. Preserve existing audio-analysis markers and accepted scene checkpoints rather than regenerate scenes (41f957b, 96abf4b, 1606ea9, 7ba1453, 2177802).
- Add local CPU FFmpeg compositing, original-soundtrack export, ComfyUI controls and preview, and asynchronous post-completion scheduling without requeuing generation (dd54208, bc28645, 6af0386). Preserve the original export; rhythmic output is opt-in.
- Add a prewired, separately installed ComfyUI editorial variant with both editorial controls disabled by default (4a2bf91). Preserve the original production graph, existing saved workflows, checkpoint schemas and ASMO 0.6.0-alpha.4. Newly installed workflow filenames derive their product labels from versions.json.
- Evidence: version-registry, workflow-installation and diagnostics CPU regression checks: 19 passed, 8 subtests passed. CPU planner, checkpoint and synthetic compositor tests were added throughout this milestone; the new workflow and diagnostics package were installed on the workstation. No live end-to-end rhythmic export or GPU render is claimed. Existing saved workflows remain usable; install the version-labelled variant to use the new filename. This is a development prerelease, not a formal release tag.

## 0.14.0-alpha.7 — 2026-12-20

- Draft restoration of the original 36-node motion-gate production canvas, with four diagnostics and preserved live telemetry; automatic naming and one attempt. Exact recovered-source capture normalization proposed and tested offline, not installed or added to recognized adapter fingerprints. Full-canvas live validation remains required.
- Existing Body Motion Observer can schedule a single CPU post-processing observation on a linked GTRG run, wait for terminal rendering status, and display its progress without requeuing the renderer. Explicit model/interpreter required; no automatic retry, no adapter change. Exact prior diagnostic package can be upgraded with a backup and without altering any workflow.

## 0.14.0-alpha.6 — 2026-12-20

- Add visible dependency readiness, live run status and opt-in CPU body motion / cumulative evidence nodes to the existing native editor graph. Retain renderer and API graph, default model/settings, and ASMO version. Install as a separate package without overwriting workstation workflows. Workstation registration and live rendering remain to be verified.

## 0.14.0-alpha.5 — 2026-12-20

- Restore the existing Ollama startup/readiness helper omitted from the newer local night/pilot path. Preparation may start a saved local model service but does not pull or restart; guarded submission requires availability both before and after GPU check without mutating the service. Current default Gemma 3 4B unchanged; no new model selector or inference validation claimed.

## 0.14.0-alpha.4 — 2026-12-20

- Optional two-second, single-scene LTX 2.3 runtime pilot through the existing guarded preparation and submission path. The twelve-second default stays unchanged. CPU regression checks remain mandatory; real model stability and continuation are separate. ASMO unchanged.

## 0.14.0-alpha.3 — 2026-12-20

- Mandatory isolated Windows NVIDIA runtime preflight for the local night preparation and guarded submission, including architecture compatibility, resource diagnostics and tiny synchronized CUDA arithmetic.
- Guarded submission validates prepared input and adapter fingerprints, runtime identity and idle queue, and records a write-once attempt marker before POST. No automatic retry.
- Native GPU crash handling is unit-tested with simulated subprocess failures; actual workstation GPU compatibility and manual ComfyUI workflow enforcement remain unverified. ASMO unchanged.

## 0.14.0-alpha.2 — 2026-12-20

- New cloud canary and local CPU preflight preparations record both declared component versions, actual Git checkout identity/dirty status if available, requested model, preparation parameters and artifact/source hashes in a separate write-once sidecar.
- No changes to existing run or checkpoint manifests, adapter, or the renderer. Actual execution provenance and full GPU validation remain separate. ASMO's runtime version is unchanged; research requirements were documented separately.

## 0.14.0-alpha.1 — 2026-12-20

First formal independently tracked development baseline, not a public release.
The number 0.14 adopts the owner's proposed pre-1.0 convention; prior
workflow names such as 1.4 were not formal product releases.

### Included at baseline

- Source audio/image selection, generation planning, ComfyUI orchestration,
  local LTX 2.3 and cloud LTX 2.5 canary transport.
- Native Phase 4 scene continuation, unique run names, checkpointing and
  final assembly; recovered workstation compatibility and offline preflight.
- Three-scene CPU clock, anchor, integrity and synthetic media export
  contracts; the full unattended GPU run and its visual quality are unproven
  by those contracts.
- Cloud baseline/candidate generation and post-generation feedback with
  persistent learning disabled.

### Evidence and limits

- Phase 4 merge: [347b637](https://github.com/justjerkinit247/Audio-Analyze/commit/347b637fb3aa72f6256ccc13db7f6fa5596fc8ce).
- Cloud canary and preflight: [9822863](https://github.com/justjerkinit247/Audio-Analyze/commit/9822863bfed2f5a3c0fcb4625d6f29e96634a1b0).
- Workstation recovery: [a3a124f](https://github.com/justjerkinit247/Audio-Analyze/commit/a3a124fd43aae73e8601490af21bd83fb0c90f6e).
- Offline initialization: [18d8667](https://github.com/justjerkinit247/Audio-Analyze/commit/18d8667639df9fb437741e71a0fe92e45e66a19a).

Next milestones: integrated workflow monitoring and previews, full adapter
reconciliation, repeatable real multi-scene output, and validated LTX 2.5
local continuation. These are not claimed as completed.
