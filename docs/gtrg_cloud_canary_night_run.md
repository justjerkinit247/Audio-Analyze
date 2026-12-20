# Priority 7: Cloud canary, then local continuation preflight

From the repository root on Windows:

```powershell
python scripts/gtrg_ltx_cloud_canary.py --live
```

Select a full-body single-performer seed and soundtrack. The first six seconds
are selected by default; for a different excerpt use `--start 30` (seconds).
Use the existing LTX_API_KEY environment variable; if absent the script prompts
with hidden input. No key, base64 media or signed output URLs are written to
the job ledger. The selected image and six-second excerpt are sent to LTX.
Dry preparation without --live never calls LTX. Explicit --live authorizes
two six-second LTX-2.5 Fast portrait jobs (estimated $1.08; actual billing by
LTX). No automatic resubmit. If interrupted, use saved job IDs in the console
rather than restarting blindly. Both arms use the same image, audio, model,
resolution and FPS; only the candidate prompt adds audio-derived beat times.
No documented seed control, so this is a canary, not controlled efficacy proof.
Downloaded clips are decoded, hashed and sent through independent local
intelligence loops with the two persistent-learning update flags disabled.
Unreviewed clips do not have fabricated quality scores. Review clips before
deciding on the local run.

After both cloud clips have been downloaded and the feedback loop completes:

```powershell
python scripts/gtrg_local_night_preflight.py
```

The latest cloud canary must be complete and intact. Optional --jobs selects a
specific jobs.json, --portable specifies a nonstandard portable installation.
This creates a 12-second soundtrack from the same source offset, prepares
three four-second scenes at 24 fps with one attempt each, restores the existing
Ollama startup/readiness check for the current Gemma 3 4B default (no downloads
or restarts; may start an existing local model service), runs the mandatory
[isolated GPU runtime gate](gtrg_gpu_runtime_gate.md), verifies installed
Phase 4 adapter file hashes, checks the actual operator and child graph and
all 288 output frames/audio slices with embedded ComfyUI Python on CPU,
then runs continuation/checkpoint/anchor/synthetic-export tests on CPU.
Missing dependencies fail preflight. The generated graph and pass receipt
are local only; no prompt is submitted. It uses the existing validated
LTX 2.3 prompt-only recipe, not the unverified local 2.5 continuation graph.

For a shorter first model check, add `--pilot` to the preflight command.
This prepares a single two-second scene (48 retained frames, one attempt)
instead of twelve seconds; no render is automatically submitted. Full three-
scene preparation remains the default.

If the test passes and clips are satisfactory, run the printed guarded
submission command only after operator approval and with the intended ComfyUI
server idle. Do not manually queue the editor workflow or send the graph to
/prompt to bypass the gate. Old CPU-only receipts are no longer accepted. Preserve the status.json and accepted checkpoints. Do not
change the repository or adapter during the run. A rejected scene stops
the run rather than retrying. A successful export is continuous.mp4.

Last-frame conditioning cannot guarantee visually seamless movement: matching
color or frame count does not establish pose/action continuity. The local run
must verify real boundaries. Research: LTX [audio-to-video API](https://docs.ltx.io/api-documentation/api-reference/async-video-generation/submit-audio-to-video/),
[pricing](https://docs.ltx.io/pricing), [idempotency](https://docs.ltx.io/idempotent-requests/),
and [Rolling Forcing](https://arxiv.org/abs/2509.25161) on accumulated errors
in long autoregressive video. No claim that GTRG implements Rolling Forcing.

New preparations record independent declared component versions and source checkout
identity in `preparation_provenance.json`. These are preparation receipts only;
existing runs and continuation checkpoint manifests are unchanged.
