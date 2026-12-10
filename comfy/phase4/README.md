# ASMO continuous generation 1.4

Open the 1.4 editor workflow after starting ComfyUI with the updated RenderBridge. Set the original audio, one identity seed and optional lyrics in the input node. The second node takes total duration, FPS, scene count, the checkpoint, the attempt limit per scene and a run name. The workstation copy uses the same local input paths as 1.3. The portable workflows in this repository have blank input paths.

Press Run once. The first prompt returns the path to the run status. A coordinator in the local ComfyUI process submits one scene at a time to that server's normal queue. Keep ComfyUI open during generation. Under the ComfyUI output folder, open `ASMO_1_4/<run_name>/status.json` for the current scene, prompt ID or error. A successful export appears there as `continuous.mp4`. A failed child records its scene index, prompt ID and available ComfyUI execution error fields (node ID/type and exception type/message) in the same status file. Full inputs, prompts and tracebacks are not copied into the summary; exception messages may themselves contain local paths. The default is one render attempt per scene, so the coordinator does not request additional render attempts unless the operator explicitly changes the attempt limit.

To resume after a restart, submit the same workflow with the same run name and inputs. Each scene has an accepted receipt, a lossless FFV1 intermediate and a PNG anchor. The coordinator checks the configuration and checkpoint hashes before selecting the first incomplete scene. Use a new name for a different run. If only export failed, resubmission retries assembly using the existing receipts.

## Installation on this workstation

The adapter extends the existing local RenderBridge and orchestration worker. The installer checks for the expected source fragments, compiles the edited modules and backs up each changed file. To reproduce installation, run `python install.py <ComfyUI/custom_nodes>` from this directory, then load the editor JSON in ComfyUI after a restart. The accompanying API JSON is the operator submission for API clients. Both require the existing workstation model files, Python environments, RenderBridge, ASMO feedback modules and local Gemma.

### Optional Gemma coordinate repair and diagnostics

The preserved `asmo-coordinate-repair.patch` can be enabled with `python install.py <ComfyUI/custom_nodes> --coordinate-repair`. The installer checks and applies it against a scratch copy of the local worker with Git, recognizes an already-applied patch when its reverse context matches, and stops before writing installed files if the patch or hooks do not match. This remains opt-in until verified against the actual workstation worker; it does not alter the native render recipe.

The read-only runtime check accepts local fixture paths via `--audio-path`, `--seed-paths`, `--repo-path`, and `--python-path` (optional `--lyrics-path`). It does not modify the portable API JSON. Use an audio fixture at least four seconds long. GitHub Actions separately runs offline contracts and a CPU media job with real synthetic video/audio encoding; neither calls ComfyUI or a paid API.

## Experimental beat-conditioned child graph

The default remains `prompt_only`. The separate `GTRG ASMO Beat Guide Experimental API.json` selects `beat_accent_ic_lora`, two scenes in four seconds at 24 FPS, one render attempt. It requires the previously installed local ComfyUI-LTXVideo nodes and `ltx-2.3-22b-ic-lora-motion-track-control-ref0.5.safetensors`. No download, cloud request or generation is initiated by installation or CI.

The guide takes each validated Gemma foreground box and the original output-relative ASMO cue times. It produces distinct subject-center tracks, with modest downward accents at the quantized cue frames plus the one-frame continuation offset. Boundary cues that cannot fit an accent are recorded and excluded. It fails if no interior cue or confident subject is available. This is an experimental beat-accent template, not semantic choreography, hand/pose tracking or arbitrary narrative motion.

The child graph feeds the track video into the IC-LoRA guide, connects both conditioning outputs and the guided video latent to the actual sampler, then crops guide latents before decoding. The guided canvas is 320x576 (divisible by 64 for the half-resolution reference); the final frames return to 288x512. Seed scaling uses stretch, not crop, to preserve normalized subject coordinate mapping. Guide strength 0.85 is an experimental starting point. The original audio path and native baseline recipe are unchanged.

Accepted scene receipts distinguish the requested guide coordinates from the existing optical-flow beat screen, including whether a timing edit occurred. A passing screen is not proof of semantic gestures or conditioning causality; a controlled baseline/guided comparison and operator visual review are required. The guided runtime check loads the installed LTXVideo package and validates the selected graph without rendering. Guided retry expansion is intentionally disabled until its capture contract is verified on the workstation. The repository CI verifies the CPU node and graph connections, not the GPU conditioning behavior.

## Timing and resources

The initial production profile exposes the recovered 288 × 512 native LTX 2.3 recipe at 24 FPS. The existing planner supports 2–20 seconds per scene. The workstation measurement covers a 57-frame generation. Longer durations within the allowed model and planner limits still need hardware testing. The adapter rejects unverified model/FPS selections.

The planner rounds cumulative requested boundaries to the nearest frame, then derives audio sample boundaries from absolute frame positions. Before submitting any child job, the controller decodes enough source audio to confirm that the requested interval exists and rejects a missing audio stream or missing repository source directory. Input hashes are checked before planning, before saving accepted scenes, and before and after final encoding; an input mismatch blocks publication of the new MP4. These checks do not lock external files against concurrent edits. Scene two and later include the previous accepted frame's time slot in generation. Native in-place image conditioning writes the seed at latent time zero with strength 0.7. That slot can differ visually from the seed after sampling. The adapter trims that time slot and trailing padding before ASMO evaluation. Accepted timing edits are included in the saved anchor.

The recovered recipe uses an empty audio latent. Original audio supplies planning, cue evaluation and the single final soundtrack. The model receives the same generation frame count for the audio and video latents. Gemma's generation cue times include the leading anchor. The quality gate measures the trimmed output on its own clock.

CPU boundary metrics report sampled color change and repeated frames. Gemma receives the current seed, recent accepted motion history and original identity reference. Pose and movement direction remain uncertain unless observed. Temporal-tail and latent-extension strategies have no enabled profile. A two-scene GPU run and operator review are required to establish visual continuity and choreography on this workstation.
