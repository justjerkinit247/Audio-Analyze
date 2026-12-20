"""Synthetic CPU tests: artifacts are dummy bytes, not generated videos."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from audio_analyze import asmo_adaptive_experiment as exp


class AdaptiveExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self, count=5):
        settings = {key: exp.digest(key) for key in exp.SETTINGS if key.endswith("_sha256")}
        settings.update(width=288, height=512, frames=96, fps=24, steps=8,
                        guidance_scale=1.5, sampler="euler", scheduler="normal")
        manifest = dict(version=1, experiment_id="test-01", intervention="positive_prompt_sha256",
                        primary_metric="beat_alignment", evaluator_sha256=exp.digest("evaluator"),
                        baseline_settings=settings, candidate_settings=dict(settings, positive_prompt_sha256=exp.digest("candidate")),
                        pairs=[dict(pair_id=f"p{i}", random_seed=i, seed_image_sha256=exp.digest("image"),
                                    audio_sha256=exp.digest("audio"), scene_contract_sha256=exp.digest("scene"))
                               for i in range(count)])
        obs = dict(version=1, manifest_sha256=exp.digest(manifest), runs=[])
        for pair in manifest["pairs"]:
            for arm in ("baseline", "candidate"):
                name = f"{pair['pair_id']}-{arm}.mp4"
                path = self.root / name
                path.write_bytes(name.encode())
                scores = dict.fromkeys(exp.METRICS, .84)
                scores["beat_alignment"] = .80 if arm == "baseline" else .86
                obs["runs"].append(dict(pair_id=pair["pair_id"], arm=arm,
                    run_contract_sha256=exp.run_contract_digest(manifest, pair, arm),
                    media_path=name, media_sha256=exp.file_digest(path),
                    evaluator_sha256=manifest["evaluator_sha256"], measurement_status="measured",
                    quality_gate="pass", scores=scores))
        return manifest, obs

    def check(self, manifest, observations):
        return exp.evaluate(manifest, observations, artifact_root=self.root)

    def test_five_pairs(self):
        m, o = self.fixture()
        before = copy.deepcopy((m, o))
        report = self.check(m, o)
        self.assertEqual(report["decision"], "eligible_for_promotion_review")
        self.assertEqual(report["passed_pairs"], 5)
        self.assertAlmostEqual(report["mean_target_gain"], .06)
        self.assertFalse(report["automatic_promotion"])
        self.assertNotIn("media_path", json.dumps(report))
        self.assertEqual((m, o), before)

    def test_canary(self):
        self.assertEqual(self.check(*self.fixture(1))["decision"], "canary_pass_only")

    def test_confounder(self):
        m, o = self.fixture()
        m["candidate_settings"]["steps"] = 9
        with self.assertRaises(ValueError):
            self.check(m, o)

    def test_duplicate_seed(self):
        m, o = self.fixture()
        m["pairs"][1]["random_seed"] = 0
        with self.assertRaises(ValueError):
            self.check(m, o)

    def test_missing_arm(self):
        m, o = self.fixture()
        o["runs"].pop()
        self.assertEqual(self.check(m, o)["decision"], "insufficient_evidence")

    def test_hash_mismatch(self):
        m, o = self.fixture()
        (self.root / o["runs"][0]["media_path"]).write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            self.check(m, o)

    def test_wrong_evaluator(self):
        m, o = self.fixture()
        o["runs"][1]["evaluator_sha256"] = exp.digest("different")
        with self.assertRaises(ValueError):
            self.check(m, o)

    def test_wrong_run_contract(self):
        m, o = self.fixture()
        o["runs"][1]["run_contract_sha256"] = o["runs"][0]["run_contract_sha256"]
        with self.assertRaises(ValueError):
            self.check(m, o)

    def test_regression_veto(self):
        m, o = self.fixture()
        o["runs"][1]["scores"]["subject_consistency"] = .81
        self.assertEqual(self.check(m, o)["decision"], "rejected_quality_veto")

    def test_quality_gate_veto(self):
        m, o = self.fixture()
        o["runs"][1]["quality_gate"] = "fail"
        self.assertEqual(self.check(m, o)["decision"], "rejected_quality_veto")

    def test_floor_veto(self):
        m, o = self.fixture()
        o["runs"][0]["scores"]["anatomy_stability"] = .70
        o["runs"][1]["scores"]["anatomy_stability"] = .70
        self.assertEqual(self.check(m, o)["decision"], "rejected_quality_veto")

    def test_gain_too_small(self):
        m, o = self.fixture()
        o["runs"][1]["scores"]["beat_alignment"] = .84
        self.assertEqual(self.check(m, o)["decision"], "improvement_not_demonstrated")

    def test_duplicate_media(self):
        m, o = self.fixture()
        for field in ("media_path", "media_sha256"):
            o["runs"][1][field] = o["runs"][0][field]
        with self.assertRaises(ValueError):
            self.check(m, o)

    def test_duplicate_arm(self):
        m, o = self.fixture()
        o["runs"].append(o["runs"][0])
        with self.assertRaises(ValueError):
            self.check(m, o)

    def test_inconclusive(self):
        m, o = self.fixture()
        o["runs"][0].update(measurement_status="inconclusive", scores={})
        self.assertEqual(self.check(m, o)["decision"], "insufficient_evidence")

    def test_invalid_scores(self):
        for value in (True, float("nan"), float("inf"), -1, 2, "0.8"):
            with self.subTest(value=value):
                m, o = self.fixture()
                o["runs"][1]["scores"]["beat_alignment"] = value
                with self.assertRaises(ValueError):
                    self.check(m, o)
        m, o = self.fixture()
        del o["runs"][1]["scores"]["anatomy_stability"]
        with self.assertRaises(ValueError):
            self.check(m, o)

    def test_manifest_digest(self):
        m, o = self.fixture()
        m["experiment_id"] = "changed"
        with self.assertRaises(ValueError):
            self.check(m, o)

    def test_cli_new_report_only(self):
        m, o = self.fixture(1)
        mp, op, rp = (self.root / f"{name}.json" for name in ("manifest", "observations", "report"))
        mp.write_text(json.dumps(m))
        op.write_text(json.dumps(o))
        args = ["compare", "--manifest", str(mp), "--observations", str(op), "--report", str(rp)]
        self.assertEqual(exp.main(args), 0)
        before = rp.read_bytes()
        with self.assertRaises(SystemExit):
            exp.main(args)
        self.assertEqual(rp.read_bytes(), before)

    def test_strict_json(self):
        path = self.root / "bad.json"
        for bad in ('{"x":1,"x":2}', '{"x":NaN}'):
            path.write_text(bad)
            with self.assertRaises(ValueError):
                exp.strict_json(path)


if __name__ == "__main__":
    unittest.main()
