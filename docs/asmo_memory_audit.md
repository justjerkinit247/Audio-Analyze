# ASMO historical memory audit

The evidence-gated learning fix prevents new unsupported strategy updates. It
does not reconstruct or reset historical memory. These files are local runtime
state (ignored by Git), so a GitHub checkout cannot establish their contents.

With ComfyUI and learning jobs idle, run from the repository root:

```powershell
py -m src.audio_analyze.asmo_memory_audit --report "$env:TEMP\ASMO-Memory-Audit.json"
```

To include Phase 4 per-run learning directories in an existing ComfyUI output
folder, supply its exact path:

```powershell
py -m src.audio_analyze.asmo_memory_audit --report "$env:TEMP\ASMO-Memory-Audit.json" --comfy-output "$env:USERPROFILE\Downloads\ComfyUI-Setup\ComfyUI_windows_portable\ComfyUI\output"
```

The default state root is `outputs/ltx_video_run/_state`. Supply one or more
`--state-root PATH` arguments to audit other checkouts or migrated backups
instead. Without `--report`, JSON is printed to stdout. The optional report
path must be outside audited state roots, and must not already exist.

The report includes:

- Current skill weights and a replay from the default weight using available
  ledger rows, contrasted against replay using only evidence-tagged rows.
- Provenance classifications for strategy, winning and failure records.
- Generation-motion memory (report version 2): recorded accept/retry/inconclusive
  outcomes, current v2 acceptance-gate metadata versus legacy/incomplete
  metadata, exact pattern-to-event matches, mismatches, duplicate pattern
  records and missing event links.
- Recipe counters compared with a replay of available well-formed generation
  events. This is a consistency check, not a correction or a performance score.
- Negative-prompt ledger coverage and policy weight inventory. Legacy negative
  rows can be compared with retry events by session and clip, but even a unique
  candidate is unverified: these old rows lack durable event IDs.
- Active/previous review coverage, file hashes, malformed records, and files
  changed during auditing. Phase 4 discovery reports whether the expected
  directory was found.
- No video frames, raw prompts, lyrics, or negative-prompt terms.

Evidence-tagged records satisfy the current metadata contract; this is not
independent proof of visual quality. Exact generation-event matches establish
record consistency only; they do not establish independent media verification.
The report does not export raw events, recipes, IDs, or negative terms. Legacy untagged records are **unproven**,
not necessarily wrong. Replaying an incomplete history cannot reconstruct the
true weights. Even a complete-looking ledger can omit prior baselines or
contain repeated evaluations; old strategy rows lack durable review/session
links. Do not automatically reset the live memory to replayed weights. Preserve
the memory and review the report with any archived source evidence first.

This command does not initialize, edit, or delete any ASMO runtime files.

CPU regression tests:

```powershell
py -m unittest discover -s tests -p test_asmo_memory_audit.py
```
