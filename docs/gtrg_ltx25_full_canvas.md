# LTX 2.5 GGUF in the existing GTRG production canvas (draft)

This extends the restored 41-node / 67-link production graph, not the six-node
pilot. The original editor template is retained for regression and recovery.
`scripts/gtrg_integrate_ltx25_canvas.py` converts that canvas in memory without
removing any node ID or adding a second coordinator. It preserves the input
paths from the source, the audio planner, validation, scene window, ASMO
motion review, checkpoint/anchor, continuous export, auto run naming,
readiness, status, opt-in body observer, cumulative evaluator and telemetry.

The existing renderer positions are repurposed for the previously successful
`distilled\\ltx-2.5-22b-distilled-UD-Q2_K_XL.gguf`, Gemma 4 12B Q2_K text
encoder, separate LTX 2.5 audio and video VAEs, and Euler ancestral sampler.
The old distillation LoRA is not applied to the already-distilled transformer.
The motion-track IC-LoRA is retained from the dedicated guided pilot; its
cross-model effectiveness is still unverified. AAOBeatTracks replaces the
legacy trajectory producer in this profile and its receipt is connected to
the existing checkpoint. The old manual track controls remain in the original
2.3 template, not on the active 2.5 path. The planner/reviewer still use their
existing Ollama model; the Gemma 4 GGUF is the render text encoder.

The recovered continuation code explicitly rejected connected 2.5 canvases.
`comfy/phase4/ltx25-full-canvas-recovery.patch` is a **combined review-only**
patch against the original recovered continuation.py SHA-256
`5ec76a933d9e53e6f95a7698c9eb4b4e2805bbca51561ac5f4055c44f08d8977`.
It supersedes (do not stack with) full-canvas-readiness-recovery.patch.
Proposed SHA-256:
`98b087aac1390133848aacb696c459b96288a6d9c9c044852c04558de272e1df`.
It checks the connected LTX 2.5 renderer against the dedicated guided recipe,
passes the real profile to the ASMO capture audit, and sends the guide receipt
through the existing checkpoint to Save(). Existing 2.3/FAST and dedicated 2.5
dispatch remain available. The runtime fingerprint allowlist is unchanged.

Scope: one 2-second scene, 24 fps, one render attempt, fresh auto name,
beat-accent guide, original audio export. Existing timeline supports only
2-second LTX 2.5 output scenes (49 generated frames). Do not expand duration
per scene or claim multiscene GPU quality until tested. No automatic promotion
or automatic retries. Motion or cumulative improvement is not established.

CPU proof:
`GTRG_RECOVERED_ADAPTER=<exact audited snapshot> python -m unittest discover -s tests -p test_gtrg_ltx25_full_canvas.py -v`.
Checks graph preservation, exact patch result, dedicated and connected dispatch,
actual guided route validator, child scene index/receipt, rejection of wrong
loaders/links/profile. The helper's structural API projection is not a live
Comfy frontend serialization. Before installation, reconcile current workstation
source hashes, verify registered node input/output shapes (especially GGUF
loaders, AAOBeatTracks and the updated Checkpoint), validate the live exported
API with no render, then run one guarded real pilot. The original saved
workflows, current adapter and models must not be overwritten or updated
until this check is complete. A disposable converted graph can be prepared
from the restored source via the converter's two path arguments; it refuses
overwriting the destination. No server or GPU is started by the converter.

Upstream loader implementation: https://github.com/city96/ComfyUI-GGUF/blob/main/nodes.py

## Workstation review

The guarded installer defaults to a no-write dry run. The combined patch is
not an approved installation, and adapter allowlist changes are not implicit.
Use the [PR 121 workstation handoff](gtrg_pr121_workstation_handoff.md)
for the exact local review order and the read-only exported API checker.
