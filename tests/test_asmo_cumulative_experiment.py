"""Synthetic CPU fixtures only; policy and media files contain dummy bytes."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from audio_analyze import asmo_adaptive_experiment as core
from audio_analyze import asmo_cumulative_experiment as cumulative


class CumulativeTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def fixture(self,count=3):
        policies=[]
        artifacts=[]
        for i in range(count):
            path=self.root/f"policy{i}.json"
            path.write_bytes(f"synthetic policy {i}".encode())
            policies.append(dict(policy_id=f"p{i}",policy_sha256=core.file_digest(path),
                parent_policy_sha256=policies[-1]["policy_sha256"] if i else None,
                target_task=(None if not i else "knees" if i==1 else "hips"),
                primary_metric=(None if not i else "temporal_consistency" if i==3 else "beat_alignment")))
            artifacts.append(dict(policy_id=f"p{i}",path=path.name))
        contexts=[]
        for split in ("regression","holdout"):
            for task in ("knees","hips"):
                for j in range(5):
                    tag=f"{split}-{task}-{j}"
                    contexts.append(dict(context_id=tag,task_id=task,split=split,random_seed=len(contexts),
                        seed_image_sha256=core.digest("image-"+tag),audio_sha256=core.digest("audio-"+tag),
                        scene_contract_sha256=core.digest("scene-"+tag),render_settings_sha256=core.digest("fixed")))
        m=dict(version=1,experiment_id="synthetic",evaluator_sha256=core.digest("calibration-placeholder"),
               policies=policies,contexts=contexts)
        o=dict(version=1,manifest_sha256=core.digest(m),policy_artifacts=artifacts,runs=[])
        expected=cumulative.expected_keys(policies,contexts)
        for i,p in enumerate(policies):
            for c in contexts:
                tag=(p["policy_id"],c["context_id"])
                if tag not in expected:
                    continue
                file=self.root/(tag[0]+"-"+tag[1]+".mp4")
                file.write_bytes(file.name.encode())
                scores=dict.fromkeys(core.METRICS,.84)
                scores["beat_alignment"]=.80
                if (i>=1 and c["task_id"]=="knees") or (i>=2 and c["task_id"]=="hips"):
                    scores["beat_alignment"]=.86
                if i>=3 and c["task_id"]=="hips":
                    scores["temporal_consistency"]=.90
                o["runs"].append(dict(policy_id=tag[0],context_id=tag[1],run_contract_sha256=cumulative.contract_digest(m,p,c),
                            media_path=file.name,media_sha256=core.file_digest(file),evaluator_sha256=m["evaluator_sha256"],
                            measurement_status="measured",quality_gate="pass",scores=scores))
        return m,o

    def row(self,o,p,c):
        return next(r for r in o["runs"] if r["policy_id"]==p and r["context_id"]==c)

    def evaluate(self,m,o):
        return cumulative.evaluate(m,o,artifact_root=self.root)

    def test_two_sequential_gains_retained_with_final_holdout(self):
        m,o=self.fixture()
        before=copy.deepcopy((m,o))
        r=self.evaluate(m,o)
        self.assertEqual(r["decision"],"eligible_for_cumulative_review")
        self.assertEqual(r["regression_eligible_chain"],["p0","p1","p2"])
        self.assertEqual(r["observed_runs"],50)
        self.assertTrue(all(x["status"]=="eligible_for_review" for x in r["revision_results"]))
        self.assertEqual(r["final_holdout"]["passed_contexts"],10)
        self.assertFalse(r["automatic_promotion"])
        self.assertNotIn("media_path",json.dumps(r))
        self.assertEqual((m,o),before)

    def test_new_skill_does_not_erase_earlier_skill(self):
        m,o=self.fixture()
        self.row(o,"p2","regression-knees-0")["scores"]["beat_alignment"]=.83
        r=self.evaluate(m,o)
        self.assertEqual(r["regression_eligible_chain"],["p0","p1"])
        self.assertEqual(r["revision_results"][1]["status"],"rejected_quality_or_retention")
        self.assertIsNone(r["final_holdout"])

    def test_slow_erosion_caught_by_high_water_not_just_parent(self):
        m,o=self.fixture(4)
        self.row(o,"p2","regression-knees-0")["scores"]["beat_alignment"]=.845
        self.row(o,"p3","regression-knees-0")["scores"]["beat_alignment"]=.83
        r=self.evaluate(m,o)
        self.assertEqual(r["revision_results"][1]["status"],"eligible_for_review")
        final=r["revision_results"][2]
        self.assertEqual(final["status"],"rejected_quality_or_retention")
        comparison=next(c for c in final["contexts"] if c["context_id"]=="regression-knees-0")
        self.assertAlmostEqual(comparison["incremental_deltas"]["beat_alignment"],-.015)
        self.assertAlmostEqual(comparison["delta_from_prior_high_water"]["beat_alignment"],-.03)

    def test_failed_predecessor_blocks_successor(self):
        m,o=self.fixture()
        self.row(o,"p1","regression-knees-0")["scores"]["beat_alignment"]=.83
        r=self.evaluate(m,o)
        self.assertEqual(r["regression_eligible_chain"],["p0"])
        self.assertEqual(r["revision_results"][1]["status"],"blocked_by_predecessor")
        self.assertIsNone(r["final_holdout"])

    def test_holdout_catches_overfit(self):
        m,o=self.fixture()
        self.row(o,"p2","holdout-knees-0")["scores"]["beat_alignment"]=.81
        r=self.evaluate(m,o)
        self.assertEqual(r["decision"],"holdout_target_gain_not_demonstrated")
        self.assertEqual(r["regression_eligible_chain"],["p0","p1","p2"])

    def test_failed_quality_veto_even_if_target_improves(self):
        m,o=self.fixture()
        self.row(o,"p1","regression-hips-0")["quality_gate"]="fail"
        self.assertEqual(self.evaluate(m,o)["revision_results"][0]["status"],"rejected_quality_or_retention")

    def test_missing_and_inconclusive_not_counted_as_passes(self):
        m,o=self.fixture()
        o["runs"].remove(self.row(o,"p1","regression-knees-0"))
        self.assertEqual(self.evaluate(m,o)["revision_results"][0]["status"],"insufficient_evidence")
        m,o=self.fixture()
        self.row(o,"p2","holdout-hips-0").update(measurement_status="inconclusive",scores={})
        self.assertEqual(self.evaluate(m,o)["decision"],"holdout_insufficient_evidence")

    def test_intermediate_holdout_and_contract_mismatch_rejected(self):
        m,o=self.fixture()
        r=copy.deepcopy(self.row(o,"p0","holdout-hips-0"))
        r["policy_id"]="p1"
        o["runs"].pop()
        o["runs"].append(r)
        with self.assertRaisesRegex(ValueError,"intermediate holdout"):
            self.evaluate(m,o)
        m,o=self.fixture()
        o["runs"][0]["run_contract_sha256"]=core.digest("different")
        with self.assertRaisesRegex(ValueError,"Run contract"):
            self.evaluate(m,o)

    def test_policy_snapshot_and_media_integrity(self):
        m,o=self.fixture()
        (self.root/o["policy_artifacts"][1]["path"]).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError,"hash-mismatched"):
            self.evaluate(m,o)
        m,o=self.fixture()
        (self.root/o["runs"][1]["media_path"]).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError,"hash-mismatched"):
            self.evaluate(m,o)

    def test_duplicate_media_evaluator_and_invalid_score_rejected(self):
        m,o=self.fixture()
        o["runs"][1].update(media_path=o["runs"][0]["media_path"],media_sha256=o["runs"][0]["media_sha256"])
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            self.evaluate(m,o)
        m,o=self.fixture()
        o["runs"][1]["evaluator_sha256"]=core.digest("wrong")
        with self.assertRaisesRegex(ValueError,"Evaluator"):
            self.evaluate(m,o)
        m,o=self.fixture()
        o["runs"][1]["scores"]["beat_alignment"]=float("nan")
        with self.assertRaises(ValueError):
            self.evaluate(m,o)

    def test_manifest_chain_panel_and_holdout_validation(self):
        m,o=self.fixture()
        m["policies"][2]["parent_policy_sha256"]=m["policies"][0]["policy_sha256"]
        with self.assertRaisesRegex(ValueError,"predecessor"):
            cumulative.validate_manifest(m)
        m,o=self.fixture()
        m["contexts"][10]["seed_image_sha256"]=m["contexts"][0]["seed_image_sha256"]
        with self.assertRaisesRegex(ValueError,"reuse"):
            cumulative.validate_manifest(m)
        m,o=self.fixture()
        m["contexts"].pop()
        with self.assertRaisesRegex(ValueError,"five contexts"):
            cumulative.validate_manifest(m)

    def test_cli_output_exclusive(self):
        m,o=self.fixture()
        mp,op,rp=[self.root/f"{name}.json" for name in ("manifest","observations","report")]
        mp.write_text(json.dumps(m))
        op.write_text(json.dumps(o))
        args=["compare","--manifest",str(mp),"--observations",str(op),"--report",str(rp)]
        self.assertEqual(cumulative.main(args),0)
        before=rp.read_bytes()
        with self.assertRaises(SystemExit):
            cumulative.main(args)
        self.assertEqual(rp.read_bytes(),before)


if __name__=="__main__":
    unittest.main()
