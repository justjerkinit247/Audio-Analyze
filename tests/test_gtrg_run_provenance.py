from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gtrg_run_provenance import capture_preparation, checkout_identity, declared_comfy_version, file_sha256

ROOT = Path(__file__).resolve().parents[1]


class PreparationProvenanceTests(unittest.TestCase):
    def test_separate_declared_versions_and_no_execution_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copyfile(ROOT / "versions.json", root / "versions.json")
            run = root / "run"
            run.mkdir()
            sentinel = run / "manifest.json"
            sentinel.write_text("old checkpoint")
            args = dict(phase="cloud_canary_prepared", model="test-model", parameters={"fps": 24})
            path = capture_preparation(root, run, **args)
            before = path.read_bytes()
            data = json.loads(before)
            self.assertEqual(data["declared_component_versions"],
                             {key: record["version"] for key, record in
                              json.loads((root / "versions.json").read_text())["components"].items()})
            self.assertEqual(data["version_registry_sha256"], file_sha256(root / "versions.json"))
            self.assertEqual(data["source_checkout"], {"commit": None, "working_tree_dirty": None})
            self.assertFalse(data["render_submitted_at_capture"])
            self.assertIsNone(data["gemma_model_executed"])
            self.assertIsNone(data["comfyui_declared_version"])
            with self.assertRaises(FileExistsError):
                capture_preparation(root, run, **args)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(sentinel.read_text(), "old checkpoint")

    @unittest.skipUnless(shutil.which("git"), "Git not installed")
    def test_checkout_identity_tracks_real_commit_and_dirty_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def git(*args):
                return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
            git("init", "-q")
            (root / "file").write_text("first")
            git("add", "file")
            git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "initial")
            head = git("rev-parse", "HEAD")
            self.assertEqual(checkout_identity(root), {"commit": head, "working_tree_dirty": False})
            (root / "file").write_text("changed")
            self.assertEqual(checkout_identity(root), {"commit": head, "working_tree_dirty": True})
            child = root / "not-repo-root"
            child.mkdir()
            self.assertIsNone(checkout_identity(child)["commit"])

    def test_comfy_version_is_parsed_without_executing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(declared_comfy_version(root))
            (root / "comfyui_version.py").write_text('raise RuntimeError("never import")\n__version__ = "0.49.0"\n')
            self.assertEqual(declared_comfy_version(root), "0.49.0")


if __name__ == "__main__":
    unittest.main()
