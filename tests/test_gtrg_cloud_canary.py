import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gtrg_ltx_cloud_canary as cloud


class CloudCanaryTests(unittest.TestCase):
    def test_only_prompt_differs(self):
        requests = cloud.payloads("image", "audio", cloud.BASE_PROMPT, [.25, 1, 2, 6])
        base, candidate = requests.values()
        self.assertEqual({k for k in base if base[k] != candidate[k]}, {"prompt"})
        self.assertIn("0.25, 1.00, 2.00", candidate["prompt"])
        self.assertNotIn("seed", candidate)

    def test_missing_beats_refused(self):
        with self.assertRaises(ValueError):
            cloud.payloads("image", "audio", cloud.BASE_PROMPT, [0, 7])

    def test_two_paid_jobs_max_without_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            ledger = {"arms": {"baseline": {"idempotency_key": "a"},
                               "candidate": {"idempotency_key": "b"}}}
            calls = []
            def mock(key, endpoint, payload, request_id):
                calls.append(request_id)
                self.assertEqual(endpoint, cloud.ENDPOINT)
                self.assertEqual(json.loads((run / "jobs.json").read_text())["arms"][
                    "baseline" if request_id == "a" else "candidate"]["status"], "submitting")
                return {"id": "job_" + request_id}
            cloud.submit_pair("dummy", {"baseline": {}, "candidate": {}}, run, ledger, mock)
            self.assertEqual(calls, ["a", "b"])
            self.assertNotIn("dummy", (run / "jobs.json").read_text())

    def test_submit_failure_no_retry_or_second_job(self):
        with tempfile.TemporaryDirectory() as temp:
            calls = []
            def mock(*args):
                calls.append(1)
                raise RuntimeError("mock timeout")
            with self.assertRaises(RuntimeError):
                cloud.submit_pair("dummy", {"baseline": {}, "candidate": {}}, Path(temp),
                    {"arms": {"baseline": {"idempotency_key": "a"},
                              "candidate": {"idempotency_key": "b"}}}, mock)
            self.assertEqual(calls, [1])

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg missing")
    def test_exact_excerpt_and_short_input(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.wav"
            with wave.open(str(source), "wb") as out:
                out.setparams((1, 2, 48000, 0, "NONE", ""))
                out.writeframes(b"\0" * 48000 * 2 * 7)
            cloud.make_excerpt(shutil.which("ffmpeg"), source, root / "clip.wav", 1)
            with wave.open(str(root / "clip.wav")) as clip:
                self.assertEqual(clip.getnframes(), 288000)
            with self.assertRaisesRegex(ValueError, "shorter"):
                cloud.make_excerpt(shutil.which("ffmpeg"), source, root / "short.wav", 2)


if __name__ == "__main__":
    unittest.main()
