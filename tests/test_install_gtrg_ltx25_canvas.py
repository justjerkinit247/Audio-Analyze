"""Guarded installer tests. No ComfyUI import or model load."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import install_gtrg_ltx25_canvas as installer

class WorkflowTests(unittest.TestCase):
    def test_preserves_paths_and_identity(self):
        doc=json.loads((ROOT/"comfy/workflows"/installer.TEMPLATE).read_text())
        node=next(n for n in doc["nodes"] if n["id"]==15)
        node["widgets_values"][0]="example.wav"
        node["widgets_values_named"]["audio_path"]="example.wav"
        result=json.loads(installer.prepare_workflow(json.dumps(doc).encode(),doc))
        self.assertEqual(result["id"],doc["id"])
        self.assertEqual(next(n for n in result["nodes"] if n["id"]==15),node)
        self.assertEqual(len(result["nodes"]),41)
        self.assertEqual(len(result["links"]),67)

    def test_refuses_other_graph(self):
        doc=json.loads((ROOT/"comfy/workflows"/installer.TEMPLATE).read_text())
        with self.assertRaises(ValueError):
            installer.prepare_workflow(b'{"nodes":[],"links":[]}',doc)


@unittest.skipUnless(os.environ.get("GTRG_RECOVERED_ADAPTER"),"Requires exact recovered adapter snapshot")
class InstallationTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.portable=Path(temp.name)
        self.comfy=self.portable/"ComfyUI"
        self.comfy.mkdir()
        (self.comfy/"main.py").touch()
        self.bridge=self.comfy/"custom_nodes/ComfyUI_AudioAnalyze_RenderBridge"
        shutil.copytree(os.environ["GTRG_RECOVERED_ADAPTER"],self.bridge)
        self.workflow=self.comfy/"user/default/workflows"/installer.TARGET
        self.workflow.parent.mkdir(parents=True)
        self.original=(ROOT/"comfy/workflows"/installer.TEMPLATE).read_bytes()
        self.workflow.write_bytes(self.original)
        self.adapter=self.bridge/"phase4/continuation.py"
        self.old_adapter=self.adapter.read_bytes()
        p=patch.object(installer,"server_closed")
        p.start(); self.addCleanup(p.stop)

    def test_dry_run_then_install_and_backups(self):
        installer.install(self.portable)
        self.assertEqual(self.workflow.read_bytes(),self.original)
        self.assertEqual(self.adapter.read_bytes(),self.old_adapter)
        backup=installer.install(self.portable,apply=True)
        self.assertEqual((backup/self.workflow.name).read_bytes(),self.original)
        self.assertEqual((backup/"continuation.py").read_bytes(),self.old_adapter)
        self.assertEqual(installer.sha(self.adapter.read_bytes()),installer.PATCHED)
        self.assertEqual(len(json.loads(self.workflow.read_bytes())["nodes"]),41)

    def test_refuses_modified_companion(self):
        (self.bridge/"phase4/motion.py").write_text("changed")
        with self.assertRaisesRegex(ValueError,"motion.py"):
            installer.install(self.portable,apply=True)
        self.assertEqual(self.workflow.read_bytes(),self.original)
        self.assertEqual(self.adapter.read_bytes(),self.old_adapter)

    def test_file_write_failure_rolls_back_adapter_and_diagnostics(self):
        real=installer.atomic_write
        def fail_once(path,data):
            if path==self.workflow: raise OSError("test injected failure")
            return real(path,data)
        with patch.object(installer,"atomic_write",side_effect=fail_once):
            with self.assertRaises(OSError): installer.install(self.portable,apply=True)
        self.assertEqual(self.adapter.read_bytes(),self.old_adapter)
        self.assertEqual(self.workflow.read_bytes(),self.original)
        self.assertFalse((self.comfy/"custom_nodes"/installer.PACKAGE).exists())

if __name__=="__main__": unittest.main()
