"""CPU integration: real ASMO modules, artificial receipts and review values."""
from pathlib import Path
import json
import tempfile
import unittest

from src.audio_analyze.ltx_run_state import rotate_for_new_live_session, ingest_scene_result
from src.audio_analyze.ltx_intelligence_loop import run_intelligence_loop, apply_observation_once
from src.audio_analyze.asmo_engine.feedback_adapter import apply_feedback_to_plan
from src.audio_analyze.asmo_negative_prompt_memory import NEGATIVE_MARKER
from src.audio_analyze.asmo_adaptive_experiment import evaluate, digest, file_digest, run_contract_digest, METRICS


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class CompleteLearningLoopTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.state = self.root / "state"
        self.plan = self.root / "plan.json"
        self.out = self.root / "next.json"
        self.prompt = "One performer, still camera.\n\n[NEGATIVE_PROMPT]\ncustom exclusion"
        write(self.plan, {"results": [{"clip_index": 1, "prompt_text": self.prompt,
                                      "guidance_scale": 1.5, "scene": {"start": 0, "end": 4}}]})
        self.session = rotate_for_new_live_session(self.state)
        self.result = self.root / "result.json"
        write(self.result, {"clip_index": 1, "status": "complete", "prompt_text": self.prompt,
                            "guidance_scale": 1.5, "scene": {"duration": 4},
                            "downloaded_mp4": "synthetic.mp4"})
        ingest_scene_result(self.state, self.result)

    def review(self, score):
        write(self.state / "active/review/human_scorecard.json", {"scene_01": {
            "beat_sync": score, "motion_match": score, "camera_match": score,
            "prompt_obedience": score, "visual_quality": score}})

    def loop(self, **kwargs):
        return run_intelligence_loop(self.plan, self.state, self.out,
                                     audio_dir=self.root / "no-audio", **kwargs)

    def learned(self):
        return {str(p.relative_to(self.state)): p.read_bytes()
                for folder in ("policy", "memory", "learning_receipts")
                for p in (self.state / folder).rglob("*") if p.is_file()}

    def assert_gated(self):
        plan = read(self.out)
        row = plan["results"][0]
        self.assertFalse(plan["asmo_memory_bank_applied"])
        self.assertEqual(plan["strategy_scores_applied"], [])
        self.assertEqual(row["prompt_text"].split(NEGATIVE_MARKER)[0].strip(),
                         self.prompt.split(NEGATIVE_MARKER)[0].strip())
        self.assertIn("custom exclusion", row["prompt_text"])
        self.assertEqual(row["guidance_scale"], 1.5)
        return plan

    def test_no_update_flags_no_persistent_learning_writes(self):
        self.review(2)
        before = self.learned()
        self.loop(update_policy=False, update_memory=False)
        self.assertEqual(self.learned(), before)
        self.assert_gated()

    def test_no_update_flags_existing_memory_unchanged(self):
        self.review(2)
        self.loop()
        before = self.learned()
        self.loop(update_policy=False, update_memory=False)
        self.assertEqual(self.learned(), before)
        self.assert_gated()

    def test_flags_are_independent(self):
        self.review(2)
        self.loop(update_policy=True, update_memory=False)
        self.assertTrue((self.state / "policy/asmo_policy.json").is_file())
        self.assertFalse((self.state / "memory").exists())
        policy = (self.state / "policy/asmo_policy.json").read_bytes()
        self.loop(update_policy=False, update_memory=True)
        self.assertEqual((self.state / "policy/asmo_policy.json").read_bytes(), policy)
        self.assertTrue((self.state / "memory/asmo_negative_prompt_memory.json").is_file())

    def test_missing_reviews_never_rank_or_apply(self):
        self.loop()
        plan = self.assert_gated()
        self.assertEqual(plan["strategy_score_candidates"], [])
        memory = read(self.state / "memory/memory_summary.json")
        self.assertEqual(memory["winning_patterns"], 0)
        self.assertEqual(memory["failure_patterns"], 0)

    def test_reviewed_failure_then_exact_replay(self):
        self.review(2)
        self.loop()
        plan = self.assert_gated()
        self.assertTrue(plan["strategy_score_candidates"])
        negatives = read(self.state / "memory/asmo_negative_prompt_memory.json")
        self.assertGreater(negatives["term_counts"]["off-beat motion"], 0)
        self.assertNotIn("off-beat motion", plan["results"][0]["prompt_text"])
        self.assertGreater(plan["asmo_negative_prompt_memory_summary"]["global_term_count"], 0)
        policy = read(self.state / "policy/asmo_policy.json")
        self.assertEqual(policy["strategies"]["simple_downbeat_locked_choreo"]["losses"], 1)
        before = self.learned()
        summary = self.loop()
        self.assertEqual(before, self.learned())
        self.assertEqual(sum(s.get("status") == "skipped_exact_replay" for s in summary["steps"]), 3)
        self.assertEqual(plan["results"], self.assert_gated()["results"])
        packet = read(self.state / "active/feedback/feedback_packet.json")
        adapter = apply_feedback_to_plan(read(self.plan), packet, policy)
        self.assertEqual(adapter["results"][0]["prompt_text"], self.prompt)
        self.assertFalse(adapter["asmo_feedback_applied"])

    def test_new_session_is_new_observation(self):
        self.review(9)
        self.loop()
        before = read(self.state / "policy/asmo_policy.json")
        rotate_for_new_live_session(self.state)
        ingest_scene_result(self.state, self.result)
        self.review(9)
        self.loop()
        after = read(self.state / "policy/asmo_policy.json")
        name = "simple_downbeat_locked_choreo"
        self.assertEqual(after["strategies"][name]["wins"], before["strategies"][name]["wins"] + 1)
        self.assert_gated()

    def test_interrupted_receipt_blocks_automatic_replay(self):
        evidence = {"session_id": self.session["session_id"], "scene_feedback": []}
        def broken():
            raise OSError("simulated partial write")
        with self.assertRaises(OSError):
            apply_observation_once(self.state, "test", evidence, broken)
        with self.assertRaisesRegex(RuntimeError, "Unresolved learning receipt"):
            apply_observation_once(self.state, "test", evidence, lambda: self.fail("replayed"))

    def test_comparator_does_not_promote_live_loop(self):
        # Artificial scores exercise the reviewed comparator, not video measurement.
        self.review(9)
        self.loop()
        before = self.learned()
        base = dict(model_sha256=digest("model"), workflow_invariants_sha256=digest("workflow"),
                    runtime_sha256=digest("runtime"), other_render_settings_sha256=digest("other"),
                    positive_prompt_sha256=digest("base"), negative_prompt_sha256=digest("negative"),
                    guidance_scale=1.5, width=288, height=512, frames=96, fps=24, steps=8,
                    sampler="euler", scheduler="normal")
        pair = dict(pair_id="p1", random_seed=123, seed_image_sha256=digest("image"),
                    audio_sha256=digest("audio"), scene_contract_sha256=digest("scene"))
        manifest = dict(version=1, experiment_id="synthetic", intervention="positive_prompt_sha256",
                        primary_metric="beat_alignment", evaluator_sha256=digest("test_evaluator"),
                        baseline_settings=base, candidate_settings=dict(base, positive_prompt_sha256=digest("candidate")),
                        pairs=[dict(pair, pair_id=f"p{i}", random_seed=123+i) for i in range(5)])
        observations = dict(version=1, manifest_sha256=digest(manifest), runs=[])
        for pair in manifest["pairs"]:
            for arm, score in (("baseline", .80), ("candidate", .90)):
                artifact = self.root / (pair["pair_id"] + arm + ".mp4")
                artifact.write_bytes(artifact.name.encode())
                scores = dict.fromkeys(METRICS, .85)
                scores["beat_alignment"] = score
                observations["runs"].append(dict(pair_id=pair["pair_id"], arm=arm, scores=scores,
                    media_path=str(artifact), media_sha256=file_digest(artifact),
                    run_contract_sha256=run_contract_digest(manifest, pair, arm),
                    measurement_status="measured", quality_gate="pass",
                    evaluator_sha256=manifest["evaluator_sha256"]))
        report = evaluate(manifest, observations)
        self.assertEqual(report["decision"], "eligible_for_promotion_review")
        self.assertFalse(report["automatic_promotion"])
        self.assertEqual(before, self.learned())
        self.loop()
        self.assertEqual(before, self.learned())
        self.assert_gated()


if __name__ == "__main__":
    unittest.main()
