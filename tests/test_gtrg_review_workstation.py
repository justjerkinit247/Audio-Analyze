"""Read-only workstation report tests with synthetic files, never a live install."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import install_gtrg_ltx25_canvas as installer
from gtrg_review_workstation import review


class WorkstationReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.portable = Path(temp.name)
        self.comfy = self.portable / "ComfyUI"
        self.bridge = self.comfy / "custom_nodes/ComfyUI_AudioAnalyze_RenderBridge"
        (self.bridge / "phase4").mkdir(parents=True)
        (self.comfy / "main.py").touch()
        (self.portable / "python_embeded").mkdir()
        (self.portable / "python_embeded/python.exe").touch()
        self.workflow = self.comfy / "user/default/workflows" / installer.TARGET
        self.workflow.parent.mkdir(parents=True)
        source = json.loads((installer.ROOT / "comfy/workflows" / installer.TEMPLATE).read_text())
        node = next(n for n in source["nodes"] if n["id"] == 15)
        for key in ("audio_path", "seed_paths", "repo_path", "python_path"):
            node["widgets_values_named"][key] = "private-local-setting"
        self.workflow.write_text(json.dumps(source))
        self.files = {"phase4/continuation.py": b"original", "phase4/motion.py": b"motion"}
        for name, data in self.files.items():
            (self.bridge / name).write_bytes(data)
        for name, value in {
            "HASHES": {k: installer.sha(v) for k, v in self.files.items()},
            "PATCHED": installer.sha(b"patched"),
            "server_closed": lambda: None,
            "apply_patch": lambda old, diff: b"patched" if old == b"original" else self.reject(),
        }.items():
            p = patch.object(installer, name, value)
            p.start()
            self.addCleanup(p.stop)

    @staticmethod
    def reject():
        raise ValueError("unknown source")

    def snapshot(self):
        return {str(p.relative_to(self.portable)): p.read_bytes()
                for p in self.portable.rglob("*") if p.is_file()}

    def test_ready_report_is_read_only_and_redacts_source_values(self):
        before = self.snapshot()
        report = review(self.portable)
        self.assertEqual(report["status"], "ready_for_installer_dry_run_only")
        self.assertEqual(report["checks"]["workflow"]["nodes"], 41)
        self.assertEqual(report["checks"]["workflow"]["links"], 67)
        self.assertNotIn("private-local-setting", json.dumps(report))
        self.assertEqual(before, self.snapshot())

    def test_collects_all_adapter_and_workflow_blockers_without_writes(self):
        (self.bridge / "phase4/continuation.py").write_bytes(b"patched")
        (self.bridge / "phase4/motion.py").unlink()
        (self.bridge / "phase4/extra.py").write_bytes(b"extra")
        self.workflow.write_text('{"nodes":[],"links":[]}')
        before = self.snapshot()
        with patch.object(installer, "server_closed", side_effect=ValueError("active")):
            report = review(self.portable)
        self.assertEqual(report["status"], "blocked")
        items = report["checks"]["adapter"]
        self.assertEqual(items["phase4/continuation.py"]["status"], "already_patched")
        self.assertEqual(items["phase4/motion.py"]["status"], "missing")
        self.assertEqual(items["phase4/extra.py"]["status"], "unexpected")
        self.assertEqual(report["checks"]["workflow"]["status"], "not_verified")
        self.assertGreaterEqual(len(report["blockers"]), 6)
        self.assertEqual(before, self.snapshot())

    def test_installer_rejects_extra_phase_file_even_if_known_hashes_match(self):
        (self.bridge / "phase4/extra.py").write_bytes(b"extra")
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "extra.py"):
            installer.install(self.portable, apply=True)
        self.assertEqual(before, self.snapshot())

    def test_missing_and_non_string_source_settings_block_review(self):
        document = json.loads(self.workflow.read_text())
        node = next(n for n in document["nodes"] if n["id"] == 15)
        settings = node["widgets_values_named"]
        settings.update(audio_path=None, seed_paths=[], repo_path=False, python_path="   ")
        self.workflow.write_text(json.dumps(document))
        report = review(self.portable)
        self.assertEqual(report["status"], "blocked")
        for key in ("audio_path", "seed_paths", "repo_path", "python_path"):
            self.assertFalse(report["checks"]["source_settings_present"][key])
            self.assertIn("Source setting requires local confirmation: " + key, report["blockers"])

    def test_workflow_path_traversal_rejected(self):
        with self.assertRaises(ValueError):
            review(self.portable, "../other.json")


if __name__ == "__main__":
    unittest.main()
