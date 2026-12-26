"""Offline audit tests: distinguish missing evidence and preserve all source files."""
import contextlib
import io
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from src.audio_analyze.asmo_memory_audit import audit_state, main


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def ledger(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def weight(report, name):
    return next(row for row in report["skill_weights"] if row["skill"] == name)


def tagged(name, score, metrics):
    return {"name": name, "score": score, "status": "scored", "evidence_version": 1,
            "evidence_counts": dict.fromkeys(metrics, 1)}


class MemoryAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "_state"

    def snapshot(self):
        return {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}

    def test_missing_root_is_not_created(self):
        report = audit_state(self.root)
        self.assertEqual(report["status"], "no_memory_found")
        self.assertFalse(self.root.exists())
        self.assertIsNone(weight(report, "downbeat_locked_motion")["current_weight"])

    def test_legacy_replay_reproduces_point_84_without_calling_it_false(self):
        write(self.root / "memory/movement_skills.json",
              {"skills": {"downbeat_locked_motion": {"weight": .84}}})
        ledger(self.root / "memory/strategy_scores.jsonl", [
            {"name": "simple_downbeat_locked_choreo", "score": .65},
            {"name": "movement_simplicity", "score": .638},
        ])
        before = self.snapshot()
        report = audit_state(self.root)
        row = weight(report, "downbeat_locked_motion")
        self.assertEqual(row["all_ledger_replay_from_default"], .84)
        self.assertEqual(row["evidence_tagged_replay_from_default"], 1.)
        self.assertEqual(row["unproven_updates"], 2)
        self.assertEqual(row["assessment"], "historical_unproven_updates")
        self.assertEqual(before, self.snapshot())

    def test_mixed_memory_with_explicit_zero(self):
        write(self.root / "memory/movement_skills.json", {"skills": {"downbeat_locked_motion": {"weight": .92}}})
        ledger(self.root / "memory/strategy_scores.jsonl", [
            {"name": "simple_downbeat_locked_choreo", "score": .65},
            tagged("simple_downbeat_locked_choreo", 0, ("beat_sync", "motion_intent_match")),
            tagged("movement_simplicity", .9, ("motion_intent_match", "motion_directive_count")),
        ])
        row = weight(audit_state(self.root), "downbeat_locked_motion")
        self.assertEqual(row["unproven_updates"], 1)
        self.assertEqual(row["evidence_tagged_updates"], 2)
        self.assertEqual(row["evidence_tagged_replay_from_default"], 1.04)
        self.assertEqual(row["all_ledger_replay_from_default"], .96)
        self.assertEqual(row["assessment"], "unexplained_weight_or_prior_baseline")

    def test_malformed_ledger_disables_replay(self):
        p = self.root / "memory/strategy_scores.jsonl"
        ledger(p, [{"name": "simple_downbeat_locked_choreo", "score": .65}])
        with p.open("a", encoding="utf-8") as f:
            f.write("{broken\n")
        report = audit_state(self.root)
        self.assertFalse(report["strategy_ledger_complete_for_replay"])
        self.assertIsNone(weight(report, "downbeat_locked_motion")["all_ledger_replay_from_default"])
        self.assertEqual(report["files"]["memory/strategy_scores.jsonl"]["invalid_lines"], [2])

    def test_pattern_provenance_and_negative_memory(self):
        ledger(self.root / "memory/winning_patterns.jsonl", [
            {"type": "strategy", "name": "simple_downbeat_locked_choreo", "score": .9},
            {"type": "strategy", **tagged("simple_downbeat_locked_choreo", .9, ("beat_sync", "motion_intent_match"))},
        ])
        ledger(self.root / "memory/negative_prompt_ledger.jsonl",
               [{"session_id": "example", "scene_id": 1, "terms": ["private term"]}])
        report = audit_state(self.root)
        self.assertEqual(report["pattern_counts"]["winning_patterns.jsonl"],
                         {"unproven_legacy_or_incomplete": 1, "evidence_tagged": 1})
        self.assertEqual(report["negative_memory"]["rows_without_score_provenance"], 1)
        self.assertNotIn("private term", json.dumps(report))

    def generation_event(self, event_id, decision, **changes):
        verdict = {"decision": decision, "quality_gate_version": 2,
                   "quality_passed": True, "beat_screen_version": 1,
                   "beat_screen_passed": True, "reasons": ["motion"]}
        return {"event_id": event_id, "run_id": "private-run", "clip_index": 1,
                "decision": decision, "verdict": verdict, "metrics": {"private-metric": 1},
                "provenance": "measured_subject_motion_with_gemma_review",
                "recipe": {"private-prompt": "do not export"}, **changes}

    def test_generation_event_matches_and_recipe_replay(self):
        win = self.generation_event("quality-v2:beat-v1:win", "accept")
        fail = self.generation_event("quality-v2:beat-v1:fail", "retry")
        key = hashlib.sha256(json.dumps(win["recipe"], sort_keys=True).encode()).hexdigest()[:16]
        write(self.root / "memory/generation_motion_learning.json",
              {"version": 1, "events": {r["event_id"]: r for r in (win, fail)},
               "recipes": {key: {"recipe": win["recipe"], "accepted": 1, "rejected": 1}}})
        ledger(self.root / "memory/winning_patterns.jsonl", [win, win])
        ledger(self.root / "memory/failure_patterns.jsonl", [fail])
        ledger(self.root / "memory/negative_prompt_ledger.jsonl",
               [{"session_id": "private-run", "scene_id": 1, "terms": ["secret"]}])
        before = self.snapshot()
        report = audit_state(self.root)
        gen = report["generation_motion_learning"]
        self.assertEqual(gen["event_counts"], {"accept_v2_gate_metadata": 1, "retry_with_recorded_reasons": 1})
        self.assertEqual(gen["pattern_event_links"]["winning_patterns.jsonl"],
                         {"exact_event_match": 1, "duplicate_exact_event_record": 1})
        self.assertEqual(gen["recipe_summary_counts"], {"matches_available_events": 1, "missing_summary": 0})
        self.assertEqual(gen["negative_ledger_retry_candidates"], {"one_retry_candidate_unverified": 1})
        self.assertEqual(gen["terminal_events_without_exact_pattern_match"], 0)
        self.assertIn("sha256", report["files"]["memory/generation_motion_learning.json"])
        for private in ("private-run", "private-metric", "private-prompt", "do not export", "secret"):
            self.assertNotIn(private, json.dumps(report))
        self.assertEqual(before, self.snapshot())

    def test_generation_conflicting_or_ambiguous_records(self):
        first = self.generation_event("legacy-1", "retry")
        second = self.generation_event("legacy-2", "retry")
        accept = self.generation_event("legacy-3", "accept")
        key = hashlib.sha256(json.dumps(first["recipe"], sort_keys=True).encode()).hexdigest()[:16]
        write(self.root / "memory/generation_motion_learning.json",
              {"version": 1, "events": {"legacy-1": first, "legacy-2": second, "legacy-3": accept,
                                       "wrong-key": first, "broken": []},
               "recipes": {key: {"recipe": first["recipe"], "accepted": 0, "rejected": 1}}})
        ledger(self.root / "memory/failure_patterns.jsonl",
               [{**first, "recipe": {}}, {"event_id": "not-found"}, accept, {}])
        ledger(self.root / "memory/negative_prompt_ledger.jsonl",
               [{"session_id": "private-run", "scene_id": 1},
                {"session_id": "private-run", "scene_id": 2}, {"session_id": []}])
        gen = audit_state(self.root)["generation_motion_learning"]
        self.assertEqual(gen["event_counts"]["invalid_or_unsupported_event"], 2)
        self.assertEqual(gen["event_counts"]["accept_legacy_or_gate_incomplete"], 1)
        self.assertEqual(gen["pattern_event_links"]["failure_patterns.jsonl"],
                         {"event_payload_or_decision_mismatch": 2, "event_missing_or_invalid": 1, "no_event_id": 1})
        self.assertEqual(gen["negative_ledger_retry_candidates"],
                         {"ambiguous_retry_candidates": 1, "no_retry_candidate": 2})
        self.assertEqual(gen["terminal_events_without_exact_pattern_match"], 3)
        self.assertEqual(gen["recipe_summary_counts"]["event_count_or_recipe_mismatch"], 1)

    def test_generation_missing_or_malformed_memory(self):
        p = self.root / "memory/generation_motion_learning.json"
        report = audit_state(self.root)
        self.assertEqual(report["files"]["memory/generation_motion_learning.json"]["status"], "missing")
        self.assertFalse(report["generation_motion_learning"]["schema_v1_recognized"])
        p.parent.mkdir(parents=True)
        p.write_text("{broken", encoding="utf-8")
        report = audit_state(self.root)
        self.assertEqual(report["files"]["memory/generation_motion_learning.json"]["status"], "malformed")
        self.assertFalse(report["generation_motion_learning"]["schema_v1_recognized"])

    def test_narrative_gate_and_no_recipe_summary(self):
        row = self.generation_event("quality-v2:narrative-v1:one", "accept",
                  verdict={"decision": "accept", "quality_gate_version": 2, "quality_passed": True,
                           "review_policy": "narrative_frame_evidence_v1", "narrative_timing_version": 1,
                           "narrative_timing_passed": True, "narrative_review": {"decision": "pass"}})
        write(self.root / "memory/generation_motion_learning.json",
              {"version": 1, "events": {row["event_id"]: row}, "recipes": {}})
        gen = audit_state(self.root)["generation_motion_learning"]
        self.assertEqual(gen["event_counts"], {"accept_v2_gate_metadata": 1})
        self.assertEqual(gen["recipe_summary_counts"], {"missing_summary": 1})
        self.assertEqual(gen["terminal_events_without_exact_pattern_match"], 1)

    def test_new_generation_negative_candidate_is_durably_linked_and_unproven(self):
        from src.audio_analyze.asmo_generation_feedback import record_observation
        kwargs = dict(event_id="sample", run_id="run", clip_index=1,
                      verdict={"decision": "retry", "reasons": ["frozen_subjects"]},
                      metrics={"status": "measured"}, recipe={"private": "recipe"})
        self.assertEqual(record_observation(self.root, **kwargs)["status"], "recorded")
        self.assertEqual(record_observation(self.root, **kwargs)["status"], "already_recorded")
        report = audit_state(self.root)
        counts = report["generation_motion_learning"]["negative_candidate_validation"]
        self.assertEqual(counts["linkage_counts"], {"exact_candidate_link_efficacy_untested": 1})
        self.assertEqual(counts["current_term_mapping_counts"], {"consistent_with_current_mapping": 1})
        self.assertEqual(counts["recorded_event_candidates_without_exact_ledger_link"], 0)
        self.assertNotIn("frozen foreground subjects", json.dumps(report))
        before = self.snapshot()
        self.assertEqual(audit_state(self.root), report)
        self.assertEqual(self.snapshot(), before)

    def test_linked_candidate_payload_mismatch_duplicate_and_missing_pattern(self):
        from src.audio_analyze.asmo_generation_feedback import record_observation
        record_observation(self.root, event_id="a", run_id="run", clip_index=1,
                           verdict={"decision": "retry", "reasons": ["frozen_subjects"]},
                           metrics={"status": "measured"}, recipe={})
        path = self.root / "memory/negative_prompt_ledger.jsonl"
        row = json.loads(path.read_text().strip())
        ledger(path, [row, row, {**row, "terms": ["different"]},
                      {**row, "source_event_id": "not-there"}])
        report = audit_state(self.root)["generation_motion_learning"]["negative_candidate_validation"]
        self.assertEqual(report["linkage_counts"],
                         {"exact_candidate_link_efficacy_untested": 1, "duplicate_linked_candidate": 1,
                          "linked_candidate_payload_mismatch": 1, "linked_event_missing_or_invalid": 1})
        (self.root / "memory/failure_patterns.jsonl").unlink()
        report = audit_state(self.root)["generation_motion_learning"]["negative_candidate_validation"]
        self.assertEqual(report["linkage_counts"]["linked_event_missing_exact_failure_pattern"], 2)
        self.assertEqual(report["recorded_event_candidates_without_exact_ledger_link"], 1)

    def test_legacy_reason_match_and_mapping_never_become_verified(self):
        first = self.generation_event("legacy-a", "retry",
                                      verdict={"decision": "retry", "reasons": ["frozen_subjects"]})
        second = self.generation_event("legacy-b", "retry",
                                       verdict={"decision": "retry", "reasons": ["anatomy_unstable"]})
        write(self.root / "memory/generation_motion_learning.json",
              {"version": 1, "events": {r["event_id"]: r for r in (first, second)}, "recipes": {}})
        write(self.root / "memory/asmo_negative_prompt_memory.json",
              {"issue_terms": {"frozen_subjects": ["term a"], "motion_intent_mismatch": ["term b"]}})
        ledger(self.root / "memory/negative_prompt_ledger.jsonl",
               [{"session_id": "private-run", "scene_id": 1,
                 "issues": ["frozen_subjects", "motion_intent_mismatch"], "terms": ["term a", "term b"]},
                {"session_id": "private-run", "scene_id": 1,
                 "issues": ["frozen_subjects", "motion_intent_mismatch"], "terms": ["other"]},
                {"session_id": "private-run", "scene_id": 1, "issues": [], "terms": []}])
        counts = audit_state(self.root)["generation_motion_learning"]["negative_candidate_validation"]
        self.assertEqual(counts["linkage_counts"], {"legacy_one_issue_match_unverified": 2, "legacy_no_issue_match": 1})
        self.assertEqual(counts["current_term_mapping_counts"],
                         {"consistent_with_current_mapping": 1, "differs_from_current_mapping": 1,
                          "malformed_issue_or_term_list": 1})

    def test_retry_without_supported_issue_does_not_invent_candidate(self):
        from src.audio_analyze.asmo_generation_feedback import record_observation
        record_observation(self.root, event_id="x", run_id="run", clip_index=1,
                           verdict={"decision": "retry", "reasons": ["unknown"]},
                           metrics={"status": "measured"}, recipe={})
        gen = audit_state(self.root)["generation_motion_learning"]
        self.assertEqual(gen["negative_candidate_validation"]["linkage_counts"], {})
        self.assertEqual(gen["negative_candidate_validation"]["recorded_event_candidates_without_exact_ledger_link"], 0)

    def test_report_refuses_overwrite_and_inside_state(self):
        dest = Path(self.temp.name) / "report.json"
        dest.write_text("keep", encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--state-root", str(self.root), "--report", str(dest)])
        self.assertEqual(dest.read_text(), "keep")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--state-root", str(self.root), "--report", str(self.root / "report.json")])
        self.assertFalse(self.root.exists())

    def test_comfy_learning_discovery_and_report(self):
        output = Path(self.temp.name) / "output"
        state = output / "ASMO_1_4/test-run/learning"
        write(state / "memory/movement_skills.json", {"skills": {"downbeat_locked_motion": {"weight": 1.0}}})
        dest = Path(self.temp.name) / "report.json"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--state-root", str(self.root), "--comfy-output", str(output), "--report", str(dest)]), 0)
        report = json.loads(dest.read_text())
        self.assertEqual([s["status"] for s in report["states"]], ["no_memory_found", "audited"])
        self.assertFalse(self.root.exists())


if __name__ == "__main__":
    unittest.main()
