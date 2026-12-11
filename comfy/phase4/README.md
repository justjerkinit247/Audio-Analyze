# ASMO continuous generation 1.4

Open the 1.4 editor workflow after starting ComfyUI with the updated RenderBridge. Set the original audio, one identity seed and optional lyrics in the input node. The second node takes total duration, FPS, scene count, the checkpoint, the attempt limit per scene and a run name. The workstation copy uses the same local input paths as 1.3. The portable workflows in this repository have blank input paths.

Press Run once. The first prompt returns the path to the run status. A coordinator in the local ComfyUI process submits one scene at a time to that server's normal queue. Keep ComfyUI open during generation. Under the ComfyUI output folder, open `ASMO_1_4/<run_name>/status.json` for the current scene, prompt ID or error. A successful export appears there as `continuous.mp4`. A failed child records its scene index, prompt ID and available ComfyUI execution error fields (node ID/type and exception type/message) in the same status file. Full inputs, prompts and tracebacks are not copied into the summary; exception messages may themselves contain local paths. The default is one render attempt per scene, so the coordinator does not request additional render attempts unless the operator explicitly changes the attempt limit.

To resume after a restart, submit the same workflow with the same run name and inputs. Each scene has an accepted receipt, a lossless FFV1 intermediate and a PNG anchor. The coordinator checks the configuration and checkpoint hashes before selecting the first incomplete scene. Use a new name for a different run. If only export failed, resubmission retries assembly using the existing receipts.

## Fresh Windows laptop migration

A Git clone restores the workflow and adapter source, not the complete previous workstation runtime. Follow [new PC migration](../../docs/new_pc_migration.md) to install Python 3.11, the repository dependencies, and local Ollama/Gemma. The setup runs Phase 4 CPU contracts as well as repository smoke tests; optional media tests may skip if the media stack is absent.

Install the Windows Portable edition from [official ComfyUI instructions](https://docs.comfy.org/installation/comfyui_portable_windows). Choose the GPU package based on the laptop hardware; use CUDA 12.6 for NVIDIA 10-series, rather than assuming the desktop GPU is also in the laptop. The known desktop runtime was ComfyUI 0.37.0; a fresh portable release is not automatically an identical runtime. Do not update or replace a known-working workstation installation as part of laptop migration. The existing canary searches these portable locations: `Downloads/ComfyUI-Setup/ComfyUI_windows_portable`, `Downloads/ComfyUI_windows_portable`, and `Documents/ComfyUI_windows_portable`.

Transfer the exact working custom-node source directories from the old workstation or a trusted backup into the new ComfyUI `custom_nodes` folder:
- `ComfyUI_AudioAnalyze_Orchestration`
- `ComfyUI_AudioAnalyze_RenderBridge`
- `ComfyUI-LTXVideo` for guided profiles

These first two packages are **not** included in the Git repository. Do not substitute similarly named packages or assume the adapter is a complete installation. Copy the remaining required custom-node packages and model files from the old workstation inventory, and install their dependencies into ComfyUI's embedded Python; do not copy credentials or machine-specific virtual environments. Update local fixture paths and check the exact model names against `native_recipe.json`. The model weights are not in GitHub. A fresh portable installation can run the built-in image canary before these transfers, but cannot run Phase 4 until the required packages and models are available.

With ComfyUI closed, run the adapter installation below only after the workstation packages exist. Restart locally and run `scripts/Test-GTRG-Local-Comfy.ps1` from the repository root, then the read-only runtime check with actual local paths. Do not start LTX rendering until these gates pass and the operator authorizes the render.

## Installation on this workstation

The adapter extends the existing local RenderBridge and orchestration worker. The installer checks for the expected source fragments, compiles the edited modules and backs up each changed file. To reproduce installation, run `python install.py <ComfyUI/custom_nodes>` from this directory, then load the editor JSON in ComfyUI after a restart. The accompanying API JSON is the operator submission for API clients. Both require the existing workstation model files, Python environments, RenderBridge, ASMO feedback modules and local Gemma.

### Optional Gemma coordinate repair and diagnostics

The preserved `asmo-coordinate-repair.patch` can be enabled with `python install.py <ComfyUI/custom_nodes> --coordinate-repair`. The installer checks and applies it against a scratch copy of the local worker with Git, recognizes an already-applied patch when its reverse context matches, and stops before writing installed files if the patch or hooks do not match. This remains opt-in until verified against the actual workstation worker; it does not alter the native render recipe.

The read-only runtime check accepts local fixture paths via `--audio-path`, `--seed-paths`, `--repo-path`, and `--python-path` (optional `--lyrics-path`). It does not modify the portable API JSON. Use an audio fixture at least four seconds long. GitHub Actions separately runs offline contracts and a CPU media job with real synthetic video/audio encoding; neither calls ComfyUI or a paid API.

## Experimental beat-conditioned child graph

The default remains `prompt_only`. The separate `GTRG ASMO Beat Guide Experimental API.json` selects `beat_accent_ic_lora`, two scenes in four seconds at 24 FPS, one render attempt. It requires the previously installed local ComfyUI-LTXVideo nodes and `ltx-2.3-22b-ic-lora-motion-track-control-ref0.5.safetensors`. No download, cloud request or generation is initiated by installation or CI.

The guide takes each validated Gemma foreground box and the original output-relative ASMO cue times. It produces distinct subject-center tracks, with modest downward accents at the quantized cue frames plus the one-frame continuation offset. Boundary cues that cannot fit an accent are recorded and excluded. It fails if no interior cue or confident subject is available. This is an experimental beat-accent template, not semantic choreography, hand/pose tracking or arbitrary narrative motion.

The child graph feeds the track video into the IC-LoRA guide, connects both conditioning outputs and the guided video latent to the actual sampler, then crops guide latents before decoding. The guided canvas is 320x576 (divisible by 64 for the half-resolution reference); the final frames return to 288x512. Seed scaling uses stretch, not crop, to preserve normalized subject coordinate mapping. Guide strength 0.85 is an experimental starting point. The original audio path and native baseline recipe are unchanged.

Accepted scene receipts distinguish the requested guide coordinates from the existing optical-flow beat screen, including whether a timing edit occurred. A passing screen is not proof of semantic gestures or conditioning causality; a controlled baseline/guided comparison and operator visual review are required. The guided runtime check loads the installed LTXVideo package and validates the selected graph without rendering. Before submitting a guided child, the controller also invokes the actual installed gate's capture function with the selected motion profile; an old gate, absent registered nodes, a disconnected conditioning route, or missing/incompatible local motion LoRA blocks submission. The IC-LoRA header must declare a reference downscale factor of 2, checked without loading weights. Reinstall the current adapter to extend the capture whitelist and route audit; the original prompt-only audit remains intact. Guided retry expansion is intentionally disabled until its capture contract is verified on the workstation. The repository CI verifies the CPU node and graph connections, not the GPU conditioning behavior.

### Experimental subject-specific Gemma choreography

A second opt-in profile, `semantic_ic_lora`, is selected by `GTRG ASMO Semantic Guide Experimental API.json`. It uses the same native motion-control route but replaces generic vertical accents with Gemma-authored spatial keyframes. The current image, already validated subject boxes and roles, prepared action, and audio-derived cue frame indices are sent to the existing local `gemma3:4b` Ollama model as a single structured request. The endpoint is fixed to loopback with proxies and redirects disabled, and the request asks Ollama to unload its model afterward. No paid API or model download is initiated.

The semantic pilot is limited to four seconds, eight interior cues and four subjects per scene. The compiler fixes each subject's first point to its localized center, checks exact keyed subject identities and ordered frames, rejects nonfinite/out-of-range coordinates and excessive jumps, interpolates each track independently, and holds the last position through trailing padding. Supporting subjects may remain still; at least one subject must show planned displacement around each usable cue. Invalid or missing plans stop the job rather than inventing a trajectory or retrying. Planned body-center motion is not hand/pose estimation, identity verification or proof of semantic fidelity. Test fixtures exercise independent directional and supporting tracks, not actual Gemma inference. Real visual quality and synchronization still require an authorized local test.

Use a new run name after adapter changes; source hashes deliberately prevent mixing checkpoints from differing versions.

## Timing and resources

The initial production profile exposes the recovered 288 × 512 native LTX 2.3 recipe at 24 FPS. The existing planner supports 2–20 seconds per scene. The workstation measurement covers a 57-frame generation. Longer durations within the allowed model and planner limits still need hardware testing. The adapter rejects unverified model/FPS selections.

The planner rounds cumulative requested boundaries to the nearest frame, then derives audio sample boundaries from absolute frame positions. Before submitting any child job, the controller decodes enough source audio to confirm that the requested interval exists and rejects a missing audio stream or missing repository source directory. Input hashes are checked before planning, before saving accepted scenes, and before and after final encoding; an input mismatch blocks publication of the new MP4. These checks do not lock external files against concurrent edits. Scene two and later include the previous accepted frame's time slot in generation. Native in-place image conditioning writes the seed at latent time zero with strength 0.7. That slot can differ visually from the seed after sampling. The adapter trims that time slot and trailing padding before ASMO evaluation. Accepted timing edits are included in the saved anchor.

The recovered recipe uses an empty audio latent. Original audio supplies planning, cue evaluation and the single final soundtrack. The model receives the same generation frame count for the audio and video latents. Gemma's generation cue times include the leading anchor. The quality gate measures the trimmed output on its own clock.

CPU boundary metrics report sampled color change and repeated frames. Gemma receives the current seed, recent accepted motion history and original identity reference. Pose and movement direction remain uncertain unless observed. Temporal-tail and latent-extension strategies have no enabled profile. A two-scene GPU run and operator review are required to establish visual continuity and choreography on this workstation.
