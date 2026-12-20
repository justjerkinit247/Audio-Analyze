import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from gtrg_local_night_preflight import identify_adapter


class AdapterIdentityTests(unittest.TestCase):
    def fixture(self, root):
        repo, bridge = root/"repo", root/"bridge"
        (repo/"comfy/phase4").mkdir(parents=True)
        (bridge/"phase4").mkdir(parents=True)
        files={"phase4/continuation.py":b"new source", "nodes.py":b"node source"}
        for name,data in files.items():
            (bridge/name).write_bytes(data)
        (repo/"comfy/phase4/recovered_adapter_manifest.json").write_text(json.dumps({
            "files":{name:hashlib.sha256(data).hexdigest() for name,data in files.items()}
        }))
        return repo,bridge

    def test_exact_recovery_and_changed_hook(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, bridge = self.fixture(Path(tmp))
            self.assertEqual(identify_adapter(bridge,repo),"recovered_workstation_20261220")
            (bridge/"nodes.py").write_text("changed")
            with self.assertRaisesRegex(ValueError,"nodes.py"):
                identify_adapter(bridge,repo)

    def test_unexpected_module_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, bridge = self.fixture(Path(tmp))
            (bridge/"phase4/unexpected.py").write_text("extra")
            with self.assertRaisesRegex(ValueError,"unexpected.py"):
                identify_adapter(bridge,repo)

if __name__ == "__main__":
    unittest.main()
