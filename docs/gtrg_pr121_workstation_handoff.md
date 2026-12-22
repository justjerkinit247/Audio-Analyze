# PR 121: safe workstation review and one guarded LTX 2.5 pilot

This is a review handoff, not permission to install, merge or submit a GPU
job. The existing working LTX 2.3 and standalone LTX 2.5 routes stay intact.
No downloads, model changes, CUDA changes, automatic retries, or policy
promotion are required. Finish any active local run first.

## 1. Fetch without replacing local work

From Windows PowerShell (the canonical repository only):

```powershell
Set-Location "$env:USERPROFILE\Documents\Audio-Analyze"
git status --short --branch
git remote -v
git log -5 --oneline
git stash list
git fetch origin
git worktree add --detach "$env:USERPROFILE\Documents\Audio-Analyze-pr121-review" origin/feature/asmo-observe-completed-gtrg-run
Set-Location "$env:USERPROFILE\Documents\Audio-Analyze-pr121-review"
git log -1 --oneline
```

The review worktree is disposable and independent of uncommitted files in
the working checkout. If the review directory already exists, inspect it;
do not delete or reset it. Fetch does not merge. Use the original project
venv for tests if it exists, not an unverified new environment.

```powershell
$py = "$env:USERPROFILE\Documents\Audio-Analyze\.venv\Scripts\python.exe"
$env:PYTHONPATH = "$PWD\src"
& $py -m unittest discover -s tests -p test_phase4_continuation.py -v
& $py -m unittest discover -s tests -p test_gtrg_live_api_review.py -v
& $py -m pytest -q tests/test_gemma_bounded_visual_contract.py tests/test_ltx_gemma_visual_heading.py
```

Stop on failures; do not weaken validation or change the live adapter to
make a test pass. Review GitHub Actions on PR 121 before any install.
The legacy two-node API remains separate from the restored 41-node canvas;
a structural projection is not a real browser export.

## 2. Reconcile the actual installed RenderBridge

After the queue is idle and ComfyUI has exited completely, run the existing
installer **without** its apply flag. This inspects the exact adapter hashes,
current saved workflow and diagnostics package, prepares the candidate in
memory and refuses unknown files. It does not modify files or launch ComfyUI.

```powershell
$portable = "$env:USERPROFILE\Downloads\ComfyUI-Setup\ComfyUI_windows_portable"
# Collect every mismatch in one report, without changing anything:
& $py -B scripts/gtrg_review_workstation.py --portable $portable
# Only after the report is clear, run the existing guarded dry run:
& $py -B scripts/install_gtrg_ltx25_canvas.py --portable $portable
```

The read-only report distinguishes exact matches, missing/changed files,
unexpected phase modules and an already-applied patch; it does not permit
any of them to bypass installer checks. Source-setting presence is not a
file-existence or media-validity check. The report contains hashes and
status, not source path values. A listening port is a blocker, not proof
of an active render. If either command refuses a hash or workflow, keep
the installed files and capture the error. Reconcile source with the exact recovered snapshot; do not bypass
the hash check or stack the readiness-only and combined LTX 2.5 patches.
Do not change the adapter fingerprint allowlist automatically.

The draft installer has a separate apply flag that writes backed-up files.
Do not use it until the actual source and local edits are reconciled, the
candidate is reviewed and explicit authorization is recorded. Prepare a
separate disposable workflow with the converter if useful; it refuses
overwriting existing files.

## 3. Verify real serialization and runtime registration before rendering

In a reviewed test environment, launch ComfyUI normally. Load the candidate
canvas, confirm all expected nodes register, and use the frontend's API
format export (not the normal workflow JSON). Do not press Queue/Run.
Use the original known local audio/seed paths and verified project Python.
The AAOInputs repository setting must point to the reviewed code actually
intended to run (the review worktree for isolated validation, or the
canonical checkout after its explicit reconciliation). Merely fetching
the branch does not update an existing saved workflow's repo setting.
Leave both ASMO observation and cumulative evaluation disabled for this
initial review.

Save the API export to an agreed local path. From the review worktree:

```powershell
$api = "$env:TEMP\gtrg-ltx25-live-api.json"
$info = "$env:TEMP\gtrg-ltx25-object-info.json"
# Save the actual browser API export at $api first.
Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:8188/object_info" -OutFile $info
& $py scripts/gtrg_review_live_api.py $api $info
```

The checker is offline/read-only. A pass means the expected pilot nodes,
links, critical settings and registered linked ports agree. It is not a
runtime or model-capacity guarantee. Any mismatch requires inspection of
the actual API, not a relaxed test. Do not publish local paths or the
unredacted browser export.

## 4. First real pilot: explicit approval only

Only after CI, source reconciliation, reviewed installation, live export
and runtime checks pass: use one 2-second scene, 24 fps, 49 generated
frames / 48 retained frames, 320x576 guided latent, 288x512 final scaling,
one attempt, fresh automatic run name, original soundtrack, and
beat_accent_ic_lora. Keep the tested local GGUF models. No retry or
multiscene expansion on failure. Collect the precise run receipt, retained
checkpoint, frame and audio clock, guide receipt and MP4 path. Do not
inspect the rendered visual content unless requested.

ASMO CPU observation is a separate explicitly enabled step only after the
pose model and dependencies are verified. Observe the exact completed
checkpoint, not an arbitrary clip; never requeue a render to recover
observation. Neither a motion receipt nor an observer report alone proves
beat alignment or learning effectiveness.

## Exit criteria

The PR remains draft until the tests pass, the actual installed adapter is
reconciled, and real frontend/runtime evidence is reviewed. The milestone
is one reproducible full-canvas LTX 2.5 MP4 with the expected retained
frame/audio clock and checkpoint evidence on the GTX 1070. Later
measurement and multiscene work are separate milestones.
