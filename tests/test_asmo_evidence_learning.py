"""CPU regressions: missing or invalid observations must not train ASMO."""
import json
import tempfile
import unittest
from pathlib import Path

from src.audio_analyze.asmo_memory_bank import init_memory_bank, update_memory_from_active_state
from src.audio_analyze.ltx_feature_extractor import extract_scene_features
from src.audio_analyze.ltx_feedback_analyzer import build_feedback_packet
from src.audio_analyze.ltx_next_scene_planner import patch_plan_with_memory
from src.audio_analyze.ltx_strategy_scorer import score_strategies
from src.audio_analyze.ltx_visual_critic import build_visual_critic_report


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class EvidenceLearningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        init_memory_bank(self.root)
        write(self.root / "active/scene_returns/scene_01_result.json",
              {"clip_index": 1, "status": "complete", "prompt_text": "camera motion"})
        self.feedback_path = self.root / "active/feedback/feedback_packet.json"

    def snapshot(self):
        names = ("movement_skills.json", "camera_skills.json", "winning_patterns.jsonl",
                 "failure_patterns.jsonl", "strategy_scores.jsonl")
        return {name: (self.root / "memory" / name).read_bytes() for name in names}

    def run_loop(self):
        report = build_visual_critic_report(self.root)
        build_feedback_packet(self.root)
        scores = score_strategies(self.root)
        memory = update_memory_from_active_state(self.root)
        return report, scores, memory

    def test_no_review_cannot_train_or_rank_strategies(self):
        before = self.snapshot()
        report, scores, _ = self.run_loop()
        self.assertTrue(all(v is None for v in report["scenes"][0]["visual_scores"].values()))
        self.assertEqual(report["scenes"][0]["detected_flags"], [])
        self.assertEqual(scores["ranked"], [])
        self.assertTrue(all(v["score"] is None for v in scores["strategies"].values()))
        self.assertEqual(before, self.snapshot())

    def test_explicit_zero_is_evidence_not_missing(self):
        write(self.root / "active/review/human_scorecard.json",
              {"scene_01": {"beat_sync": 0, "motion_match": 0}})
        _, scores, memory = self.run_loop()
        beat = scores["strategies"]["simple_downbeat_locked_choreo"]
        self.assertEqual(beat["score"], 0.0)
        self.assertEqual(beat["evidence_counts"], {"beat_sync": 1, "motion_intent_match": 1})
        self.assertLess(memory["movement_skills"]["skills"]["downbeat_locked_motion"]["weight"], 1)

    def test_good_review_can_still_train(self):
        write(self.root / "active/review/human_scorecard.json", {"scene_01": {
            "beat_sync": 9, "motion_match": 9, "camera_match": 9,
            "visual_quality": 9, "prompt_obedience": 9,
        }})
        _, scores, memory = self.run_loop()
        self.assertEqual(scores["strategies"]["simple_downbeat_locked_choreo"]["score"], 0.9)
        self.assertGreater(memory["movement_skills"]["skills"]["downbeat_locked_motion"]["weight"], 1)
        self.assertGreater(memory["winning_patterns"], 0)
        self.assertIsNone(scores["strategies"]["seed_fidelity_priority"]["score"])

    def test_partial_review_does_not_create_complete_strategy_score(self):
        write(self.root / "active/review/human_scorecard.json", {"scene_01": {"beat_sync": 9}})
        _, scores, _ = self.run_loop()
        self.assertIsNone(scores["strategies"]["simple_downbeat_locked_choreo"]["score"])
        self.assertEqual(scores["ranked"], [])

    def test_scores_from_different_scenes_cannot_form_a_strategy(self):
        write(self.feedback_path, {"scene_feedback": [
            {"scene_id": 1, "scores": {"beat_sync": 0.9}, "score_evidence": {"beat_sync": "human_scorecard"}},
            {"scene_id": 2, "scores": {"motion_intent_match": 0.9}, "score_evidence": {"motion_intent_match": "human_scorecard"}},
        ]})
        scores = score_strategies(self.root)
        self.assertIsNone(scores["strategies"]["simple_downbeat_locked_choreo"]["score"])

    def test_bad_values_do_not_become_human_evidence(self):
        for bad in (True, float("nan"), float("inf"), -1, 11, "bad"):
            with self.subTest(value=bad):
                row = extract_scene_features({"clip_index": 1}, {"beat_sync": bad})
                self.assertIsNone(row["human_scores"]["beat_sync"])

    def test_explicit_external_critic_is_labeled_and_can_score(self):
        external = self.root / "external.json"
        write(external, {"scene_01": {"seed_fidelity": 0.9, "continuity": 0.8}})
        report = build_visual_critic_report(self.root, external)
        self.assertEqual(report["scenes"][0]["score_evidence"]["seed_fidelity"], "external_critic_report")
        self.assertIsNone(report["scenes"][0]["visual_scores"]["motion_readability"])
        self.assertEqual(score_strategies(self.root)["strategies"]["seed_fidelity_priority"]["score"], 0.87)

    def test_legacy_scores_and_fabricated_quality_issues_are_ignored(self):
        before = self.snapshot()
        write(self.root / "active/feedback/strategy_scores.json", {"ranked": [
            {"name": "simple_downbeat_locked_choreo", "score": 0.65},
            {"name": "camera_follows_motion", "score": 1.0, "status": "scored", "evidence_version": 1,
             "evidence_counts": {"camera_intent_match": 1}},
        ]})
        write(self.feedback_path, {"scene_feedback": [{
            "scene_id": 1, "scores": {"beat_sync": 0.1},
            "detected_issues": ["weak_beat_sync", "winning_pattern_candidate"],
            "score_evidence": {"beat_sync": "default"},
        }]})
        update_memory_from_active_state(self.root)
        self.assertEqual(before, self.snapshot())

    def test_prompt_diagnostics_do_not_train_outcome_memory(self):
        write(self.root / "active/scene_returns/scene_01_result.json",
              {"clip_index": 1, "status": "complete", "prompt_text": "camera " * 1000})
        before = self.snapshot()
        _, scores, _ = self.run_loop()
        self.assertEqual(scores["ranked"], [])
        self.assertEqual(before, self.snapshot())

    def test_confirmed_generation_error_is_still_recorded(self):
        write(self.root / "active/scene_returns/scene_01_result.json",
              {"clip_index": 1, "status": "failed", "prompt_text": "camera motion"})
        _, scores, memory = self.run_loop()
        self.assertEqual(scores["ranked"], [])
        self.assertEqual(memory["failure_patterns"], 1)
        self.assertIn("generation_failed", self.snapshot()["failure_patterns.jsonl"].decode())

    def test_legacy_winning_strategy_is_not_reintroduced_as_verified(self):
        legacy = {"name": "simple_downbeat_locked_choreo", "score": 0.99, "type": "strategy"}
        plan = patch_plan_with_memory({"results": [{"clip_index": 1, "prompt_text": "original"}]},
                                      {}, {"ranked": [legacy]}, {"winning_patterns": [legacy]})
        self.assertEqual(plan["strategy_scores_applied"], [])
        self.assertNotIn("Favor learned winning strategies", plan["results"][0]["prompt_text"])

    def test_neutral_or_extreme_weights_and_issue_flags_do_not_mutate_prompt(self):
        memory = {"movement_skills": {"skills": {"downbeat_locked_motion": {"weight": 5.0}}},
                  "camera_skills": {"skills": {"camera_follows_motion": {"weight": 5.0}}},
                  "prompt_rules": {"rules": {"prioritize_seed_fidelity_when_drift_detected": True}}}
        scene = {"scene_id": 1, "detected_issues": ["weak_beat_sync", "seed_drift", "motion_overload"]}
        prompt = "A still camera.\n\n" + "User wording. " * 450 + "[NEGATIVE_PROMPT]\ncustom negative"
        original = {"results": [{"clip_index": 1, "prompt_text": prompt}]}
        patched = patch_plan_with_memory(original, {"scene_feedback": [scene]}, {}, memory)
        self.assertEqual(patched["results"][0]["prompt_text"], prompt)
        self.assertEqual(patched["results"][0]["asmo_memory_bank_directive"], "")
        self.assertFalse(patched["asmo_memory_bank_applied"])
        self.assertEqual(original["results"][0]["prompt_text"], prompt)

    def test_even_evidence_tagged_scores_are_candidates_not_promoted(self):
        tagged = {"name": "simple_downbeat_locked_choreo", "score": 0.99, "status": "scored",
                  "evidence_version": 1, "evidence_counts": {"beat_sync": 1, "motion_intent_match": 1},
                  "type": "strategy"}
        plan = patch_plan_with_memory({"results": [{"clip_index": 1, "prompt_text": "original"}]},
                                      {}, {"ranked": [tagged]}, {"winning_patterns": [tagged]})
        self.assertEqual(plan["strategy_scores_applied"], [])
        self.assertEqual(plan["strategy_score_candidates"], [tagged])
        self.assertEqual(plan["results"][0]["prompt_text"], "original")

    def test_policy_and_raw_global_adjustments_are_diagnostics_only(self):
        from src.audio_analyze.asmo_engine.feedback_adapter import apply_feedback_to_plan, patch_prompt
        policy = {"learned_adjustments": {"downbeat_lock_boost": 1.0, "motion_intensity_delta": 0.2}}
        scene = {"scene_id": 1, "recommended_adjustments": {"simplify_motion_plan": True},
                 "detected_issues": ["winning_pattern_candidate"]}
        packet = {"session_id": "session", "global_adjustments": {"increase_downbeat_locking": True},
                  "scene_feedback": [scene]}
        plan = {"results": [{"clip_index": 1, "prompt_text": "Do not move.\n[NEGATIVE_PROMPT]\nmovement"}]}
        self.assertEqual(patch_prompt(plan["results"][0]["prompt_text"], scene,
                                     packet["global_adjustments"], policy), plan["results"][0]["prompt_text"])
        out = apply_feedback_to_plan(plan, packet, policy)
        self.assertEqual(out["results"][0]["prompt_text"], plan["results"][0]["prompt_text"])
        self.assertFalse(out["asmo_feedback_applied"])
        self.assertEqual(out["results"][0]["asmo_feedback_adjustments"], {})
        self.assertEqual(out["results"][0]["asmo_feedback_candidate_adjustments"], scene["recommended_adjustments"])
        self.assertEqual(out, apply_feedback_to_plan(out, packet, policy))

    def test_both_paths_reject_legacy_augmented_plans(self):
        from src.audio_analyze.asmo_engine.feedback_adapter import apply_feedback_to_plan
        from src.audio_analyze.ltx_next_scene_planner import build_next_plan
        for plan in ({"asmo_memory_bank_applied": True, "results": [{"prompt_text": "original"}]},
                     {"results": [{"prompt_text": "ASMO feedback update: move"}]},
                     {"results": [{"prompt_text": "original", "asmo_feedback_applied": True}]}):
            with self.subTest(plan=plan):
                with self.assertRaisesRegex(ValueError, "original unaugmented plan"):
                    patch_plan_with_memory(plan, {}, {}, {})
                with self.assertRaisesRegex(ValueError, "original unaugmented plan"):
                    apply_feedback_to_plan(plan, {})
                path = self.root / "base.json"
                write(path, plan)
                before = self.snapshot()
                with self.assertRaisesRegex(ValueError, "original unaugmented plan"):
                    build_next_plan(path, self.root, self.root / "output.json")
                self.assertEqual(before, self.snapshot())
                self.assertFalse((self.root / "output.json").exists())


if __name__ == "__main__":
    unittest.main()
