# LTX-ASMO Integrated Intelligence Loop v1

This branch combines the tested add-ons into one workflow:

```text
LTX live session
→ return files
→ assembler journal
→ human scorecard
→ optional visual critic
→ feature extractor
→ feedback analyzer
→ strategy scorer
→ ASMO Memory Bank
→ audio analysis upgrade
→ next scene plan
```

## Run the integrated loop

```powershell
py -m src.audio_analyze.ltx_intelligence_loop `
  --plan-json "outputs\ltx_video_run\holy_cheeks_ltx_plan.json" `
  --state-root "outputs\ltx_video_run\_state" `
  --audio "inputs\audio\Holy Cheeks.wav" `
  --output-plan "outputs\ltx_video_run\holy_cheeks_ltx_plan_next.json"
```

## Optional visual AI input

If an outside visual AI produces a structured JSON report, pass it in:

```powershell
py -m src.audio_analyze.ltx_intelligence_loop `
  --plan-json "outputs\ltx_video_run\holy_cheeks_ltx_plan.json" `
  --state-root "outputs\ltx_video_run\_state" `
  --audio "inputs\audio\Holy Cheeks.wav" `
  --external-critic-json "outputs\ltx_video_run\_state\active\critic\external_visual_ai.json" `
  --output-plan "outputs\ltx_video_run\holy_cheeks_ltx_plan_next.json"
```

## Evidence-gated learning

Missing or invalid review values are recorded as JSON `null` with missing evidence,
not estimated quality scores. Strategies are ranked only when all required inputs
are present for at least one common scene. The score report identifies scored and
unscored strategies and includes the evidence counts. Explicit human scores and
explicitly supplied external critic reports remain labeled by source; an external
report is not independently validated by this loop.

With no trusted review, the strategy scorer emits an empty ranking and the memory
bank does not adjust skill weights based on fabricated scores. Prompt diagnostics
can still inform planning but are not recorded as observed quality failures.
Old strategy rows without evidence metadata cannot be reused as verified winners.
Existing skill weights and historical memory files are preserved; this change
does not retroactively reconstruct or reset previously learned weights.

Regression test (CPU only, no API or video generation):

```powershell
python -m unittest discover -s tests -p test_asmo_evidence_learning.py
```

## Local test

```powershell
python -m pytest tests/test_ltx_integrated_intelligence_loop_smoke.py
```

## Output files

```text
outputs/ltx_video_run/_state/active/features/audio_analysis_upgrade.json
outputs/ltx_video_run/_state/active/features/scene_features.jsonl
outputs/ltx_video_run/_state/active/critic/visual_critic_report.json
outputs/ltx_video_run/_state/active/feedback/feedback_packet.json
outputs/ltx_video_run/_state/active/feedback/strategy_scores.json
outputs/ltx_video_run/_state/active/feedback/intelligence_loop_summary.json
outputs/ltx_video_run/_state/memory/memory_summary.json
outputs/ltx_video_run/holy_cheeks_ltx_plan_next.json
```
