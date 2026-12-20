"""Regression guard: prior startup helper is reused without destructive actions."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from audio_analyze import ollama_startup as startup

MODEL="gemma3:4b"
URL="http://127.0.0.1:11434"
READY={"models":[{"name":MODEL}]}
EMPTY={"models":[]}


class GuardedStartup(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory=Path(temp.name)
        for name,value in (("model_directory",lambda:self.directory),("WINDOWS",True),
                           ("_start",Mock()),("_restart_windows_listener",Mock())):
            p=patch.object(startup,name,value);p.start();self.addCleanup(p.stop)
        self.pull=Mock(return_value=Mock(returncode=0))
        p=patch.object(startup.subprocess,"run",self.pull);p.start();self.addCleanup(p.stop)
        p=patch.object(startup.time,"sleep",lambda _:None);p.start();self.addCleanup(p.stop)

    def manifest(self):
        path=self.directory/"manifests/registry.ollama.ai/library/gemma3/4b"
        path.parent.mkdir(parents=True)
        path.write_text("{}")

    def test_saved_model_can_start_without_pull(self):
        self.manifest()
        with patch.object(startup,"_read_tags",side_effect=[None,READY]):
            startup.ensure_ollama(URL,MODEL,allow_download=False,allow_restart=False)
        startup._start.assert_called_once()
        startup._restart_windows_listener.assert_not_called()
        self.pull.assert_not_called()

    def test_missing_model_never_pulls(self):
        with patch.object(startup,"_read_tags",return_value=EMPTY):
            with self.assertRaisesRegex(RuntimeError,"No download attempted"):
                startup.ensure_ollama(URL,MODEL,allow_download=False,allow_restart=False)
        startup._start.assert_not_called()
        startup._restart_windows_listener.assert_not_called()
        self.pull.assert_not_called()

    def test_live_check_does_not_start_service(self):
        self.manifest()
        with patch.object(startup,"_read_tags",return_value=None):
            with self.assertRaisesRegex(RuntimeError,"not reachable"):
                startup.ensure_ollama(URL,MODEL,allow_download=False,allow_restart=False,allow_start=False)
        startup._start.assert_not_called()
        startup._restart_windows_listener.assert_not_called()
        self.pull.assert_not_called()

    def test_existing_listener_not_restarted(self):
        self.manifest()
        with patch.object(startup,"_read_tags",return_value=EMPTY):
            with self.assertRaisesRegex(RuntimeError,"No download attempted"):
                startup.ensure_ollama(URL,MODEL,allow_download=False,allow_restart=False)
        startup._start.assert_not_called()
        startup._restart_windows_listener.assert_not_called()
        self.pull.assert_not_called()

    def test_legacy_default_can_pull_missing_model(self):
        with patch.object(startup,"_read_tags",side_effect=[EMPTY,READY]):
            startup.ensure_ollama(URL,MODEL)
        self.pull.assert_called_once()
        self.assertEqual(self.pull.call_args.args[0],["ollama","pull",MODEL])

    def test_healthy_listener_untouched(self):
        with patch.object(startup,"_read_tags",return_value=READY):
            startup.ensure_ollama(URL,MODEL,allow_download=False,allow_restart=False,allow_start=False)
        startup._start.assert_not_called()
        startup._restart_windows_listener.assert_not_called()
        self.pull.assert_not_called()


if __name__=="__main__":
    unittest.main()
