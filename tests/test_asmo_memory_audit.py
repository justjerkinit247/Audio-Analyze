"""Offline audit tests: distinguish missing evidence and preserve all source files."""
import contextlib
import io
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
