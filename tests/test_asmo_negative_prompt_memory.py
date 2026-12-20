import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from audio_analyze import asmo_negative_prompt_memory as memory
from audio_analyze import ltx_next_scene_planner


def sample_feedback_packet():
    return {
        "session_id": "session-1",
        "scene_feedback": [
            {
                "scene_id": 1,
                "detected_issues": ["motion_intent_mismatch", "camera_intent_mismatch"],
                "scores": {"motion_intent_match": 0.4, "camera_intent_match": 0.45},
            },
            {
                "scene_id": 2,
                "detected_issues": ["prompt_obedience_low", "seed_drift"],
                "scores": {"prompt_obedience": 0.35, "visual_quality": 0.55},
            },
        ],
    }


def test_update_negative_prompt_memory_writes_memory_and_ledger(tmp_path):
    state_root = tmp_path / "_state"

    report = memory.update_negative_prompt_memory_from_feedback(state_root, sample_feedback_packet())

    assert report["status"] == "complete"
    memory_path = state_root / "memory" / "asmo_negative_prompt_memory.json"
    ledger_path = state_root / "memory" / "negative_prompt_ledger.jsonl"
    feedback_terms_path = state_root / "active" / "feedback" / "asmo_negative_prompt_terms.json"
    assert memory_path.exists()
    assert ledger_path.exists()
    assert feedback_terms_path.exists()

    stored = json.loads(memory_path.read_text(encoding="utf-8"))
    assert stored["term_counts"]["motion drift"] == 1
    assert stored["term_counts"]["chaotic camera movement"] == 1
    assert stored["issue_counts"]["seed_drift"] == 1
    assert "changed subject identity" in stored["scene_terms"]["2"]

    ledger_lines = ledger_path.read_text(encoding="utf-8").splitlines()
    assert len(ledger_lines) == 2


def test_terms_for_next_run_keeps_baseline_subject_but_withholds_candidates(tmp_path):
    state_root = tmp_path / "_state"
    memory.update_negative_prompt_memory_from_feedback(state_root, sample_feedback_packet())

    terms = memory.terms_for_next_run(state_root, scene_id=1, scene_hint="duck flies toward clouds")

    assert "blurry motion" in terms
    assert "motion drift" not in terms
    assert "camera drift away from subject" not in terms
    assert "malformed wings" in terms


def test_apply_negative_memory_updates_negative_prompt_section(tmp_path):
    state_root = tmp_path / "_state"
    memory.update_negative_prompt_memory_from_feedback(state_root, sample_feedback_packet())
    plan = {
        "results": [
            {
                "clip_index": 1,
                "seed_filename_prompt_hint": "duck flies toward clouds",
                "prompt_text": "Base prompt.\n\n[MOTION_PROMPT]\nDuck flies.\n\n[NEGATIVE_PROMPT]\nblurry motion\n",
                "filename_hint_expansion": {
                    "scene_hint": "duck flies toward clouds",
                    "negative_prompt": "blurry motion",
                    "combined_ltx_text": "[MOTION_PROMPT]\nDuck flies.\n\n[NEGATIVE_PROMPT]\nblurry motion\n",
                },
            }
        ]
    }

    patched = memory.apply_negative_memory_to_plan_data(plan, state_root)
    item = patched["results"][0]
    negative = item["filename_hint_expansion"]["negative_prompt"]

    assert patched["asmo_negative_prompt_memory_applied"] is True
    assert "motion drift" not in negative
    assert "chaotic camera movement" in negative
    assert "malformed wings" in negative
    assert "motion drift" not in item["prompt_text"]
    assert item["filename_hint_expansion"]["negative_prompt_before_asmo_memory"] == "blurry motion"


def test_next_scene_planner_updates_and_applies_negative_memory(tmp_path):
    state_root = tmp_path / "_state"
    feedback_path = state_root / "active" / "feedback" / "feedback_packet.json"
    feedback_path.parent.mkdir(parents=True)
    feedback_path.write_text(json.dumps(sample_feedback_packet()), encoding="utf-8")
    (state_root / "active" / "feedback" / "strategy_scores.json").write_text(json.dumps({"ranked": []}), encoding="utf-8")

    plan_path = tmp_path / "plan.json"
    output_path = tmp_path / "next_plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "clip_index": 1,
                        "seed_filename_prompt_hint": "duck flies toward clouds",
                        "prompt_text": "Base prompt.\n\n[MOTION_PROMPT]\nDuck flies.\n\n[NEGATIVE_PROMPT]\nblurry motion\n",
                        "filename_hint_expansion": {
                            "scene_hint": "duck flies toward clouds",
                            "negative_prompt": "blurry motion",
                            "combined_ltx_text": "[MOTION_PROMPT]\nDuck flies.\n\n[NEGATIVE_PROMPT]\nblurry motion\n",
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    patched = ltx_next_scene_planner.build_next_plan(plan_path, state_root, output_path)

    assert output_path.exists()
    assert patched["asmo_negative_prompt_memory_applied"] is True
    assert "asmo_negative_prompt_memory_summary" in patched
    negative = patched["results"][0]["filename_hint_expansion"]["negative_prompt"]
    assert "motion drift" not in negative
    assert "camera drift away from subject" not in negative


def test_large_candidate_counts_never_beat_evidence_gate(tmp_path):
    state = tmp_path / "_state"
    memory.update_negative_prompt_memory_from_feedback(state, sample_feedback_packet())
    path = state / "memory" / "asmo_negative_prompt_memory.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["term_counts"]["invented candidate"] = 999999
    stored["scene_terms"]["1"].append("invented candidate")
    path.write_text(json.dumps(stored), encoding="utf-8")
    before = path.read_bytes()
    terms = memory.terms_for_next_run(state, scene_id=1)
    assert "invented candidate" not in terms
    assert "motion drift" not in terms
    assert path.read_bytes() == before


def test_explicit_negatives_preserved_in_both_representations(tmp_path):
    state = tmp_path / "_state"
    memory.update_negative_prompt_memory_from_feedback(state, sample_feedback_packet())
    plan = {"results": [{"clip_index": 1, "prompt_text": "Move.\n[NEGATIVE_PROMPT]\nexplicit one, motion drift",
                         "filename_hint_expansion": {"negative_prompt": "explicit two",
                         "combined_ltx_text": "Move.\n[NEGATIVE_PROMPT]\nexplicit three"}}]}
    patched = memory.apply_negative_memory_to_plan_data(plan, state)
    item = patched["results"][0]
    for term in ("explicit one", "explicit two", "explicit three", "motion drift"):
        assert term in item["prompt_text"]
        assert term in item["filename_hint_expansion"]["negative_prompt"]
    assert "camera drift away from subject" not in item["prompt_text"]
    assert patched == memory.apply_negative_memory_to_plan_data(patched, state)


def test_explicit_negative_section_without_expansion_survives(tmp_path):
    plan = {"results": [{"clip_index": 1, "prompt_text": "Move.\n[NEGATIVE_PROMPT]\ncustom explicit term"}]}
    patched = memory.apply_negative_memory_to_plan_data(plan, tmp_path)
    assert "custom explicit term" in patched["results"][0]["prompt_text"]
    plan = {"results": [{"clip_index": 1, "prompt_text": "Move."}]}
    out = memory.apply_negative_memory_to_plan_data(plan, tmp_path)
    assert out["results"][0]["prompt_text"].startswith("Move.\n\n[NEGATIVE_PROMPT]\n")
    assert "ASMO learned negative prompt memory:" not in out["results"][0]["prompt_text"]


def test_pregate_plan_rejected_without_rewriting_history(tmp_path):
    state = tmp_path / "_state"
    plan = {"asmo_negative_prompt_memory_applied": True,
            "results": [{"clip_index": 1, "prompt_text": "Move.",
                         "asmo_negative_prompt_memory": {"status": "applied", "terms": ["legacy"]}}]}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    for op in (lambda: memory.apply_negative_memory_to_plan_data(plan, state),
               lambda: ltx_next_scene_planner.build_next_plan(path, state, tmp_path / "out.json")):
        try:
            op()
        except ValueError as exc:
            assert "original unaugmented plan" in str(exc)
        else:
            raise AssertionError("legacy negative plan was silently reused")
    assert not state.exists()
    assert not (tmp_path / "out.json").exists()
