"""Fixed pilot preset keeps the same model path and single-attempt guard."""
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from gtrg_local_night_preflight import run_settings


class PilotTests(unittest.TestCase):
    def test_two_second_single_scene(self):
        preset=run_settings(True)
        self.assertEqual(preset,dict(duration=2,scenes=1,fps=24,attempts=1,
                                     run_name="auto:RuntimePilot",motion_profile="prompt_only"))
        self.assertEqual(preset["duration"]*preset["fps"],48)

    def test_default_unchanged(self):
        self.assertEqual(run_settings(),dict(duration=12,scenes=3,fps=24,attempts=1,
                                              run_name="auto:NightRun",motion_profile="prompt_only"))

    def test_distinct_settings(self):
        pilot,night=run_settings(True),run_settings()
        self.assertNotEqual(pilot["run_name"],night["run_name"])
        self.assertEqual(pilot["motion_profile"],night["motion_profile"])
        pilot["duration"]=99
        self.assertEqual(run_settings(True)["duration"],2)


if __name__=="__main__":
    unittest.main()
