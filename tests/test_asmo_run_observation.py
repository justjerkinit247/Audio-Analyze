"""CPU contracts for the existing body observer consuming a completed GTRG run."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from contextlib import nullcontext

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from audio_analyze import asmo_body_motion as motion


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


class RunObservationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root/"run"; self.run.mkdir()
        self.model = self.root/"model.task"; self.model.write_bytes(b"MOCK")
        self.export = self.run/"continuous-draft.mp4"; self.export.write_bytes(b"MOCK VIDEO")
        windows = []
        for i in (1,2):
            window = dict(index=i, start=(i-1)*48, end=i*48,count=48)
            windows.append(window)
            scene = self.run/f"scene_{i:03}"; scene.mkdir()
            for name in ("scene.mkv","anchor.png"):
                (scene/name).write_bytes(f"{i}:{name}".encode())
            write(scene/"accepted.json",dict(key="test", window=window,
                quality_status="draft",hashes={n:motion._digest(scene/n) for n in ("scene.mkv","anchor.png")}))
        write(self.run/"manifest.json",dict(key="test", config=dict(windows=windows, fps=24)))
        write(self.run/"status.json",dict(state="complete_draft", completed_scenes=2,quality_status="draft",
            export=dict(path=str(self.export),sha256=motion._digest(self.export), frames=96,fps=24,
                        quality_status="draft",draft_scenes=[1,2])))

    def fake_extract(self, path, model):
        return ([dict(time_seconds=i/24,pose_count=0,landmarks={}) for i in range(48)],(320,576),{})

    def test_completed_run_observes_each_scene_and_retains_draft(self):
        with patch.object(motion,"extract_video",side_effect=self.fake_extract) as mock:
            report=motion.observe_completed_run(self.run,self.model,{"2":{"left_knee_flexion_deg":[.5]}})
        self.assertEqual(mock.call_count,2)
        self.assertEqual(report["retained_frames"],96)
        self.assertEqual(report["scenes"][1]["master_start_seconds"],2)
        self.assertEqual(report["scenes"][1]["quality_status"],"draft")
        self.assertFalse(report["promotion_allowed"])
        self.assertEqual(report["scenes"][1]["observation"]["metrics"]["left_knee_flexion_deg"]["status"],"inconclusive")

    def test_corrupt_scene_rejected_before_inference(self):
        (self.run/"scene_002/scene.mkv").write_bytes(b"CORRUPT")
        with patch.object(motion,"extract_video") as mock, self.assertRaisesRegex(ValueError,"hash mismatch"):
            motion.observe_completed_run(self.run,self.model)
        mock.assert_not_called()

    def test_export_binding_and_incomplete_status(self):
        status=json.loads((self.run/"status.json").read_text())
        status["state"]="rendering";write(self.run/"status.json",status)
        with patch.object(motion,"extract_video") as mock, self.assertRaisesRegex(ValueError,"not complete"):
            motion.observe_completed_run(self.run,self.model)
        mock.assert_not_called()

    def test_clock_mismatch(self):
        bad=self.fake_extract(None,None)
        with patch.object(motion,"extract_video",return_value=(bad[0][:-1],bad[1],{})), self.assertRaisesRegex(ValueError,"clock"):
            motion.observe_completed_run(self.run,self.model)

    def test_quality_cannot_be_silently_upgraded(self):
        status=json.loads((self.run/"status.json").read_text())
        status["quality_status"]="machine_accepted";write(self.run/"status.json",status)
        with patch.object(motion,"extract_video") as mock, self.assertRaisesRegex(ValueError,"quality"):
            motion.observe_completed_run(self.run,self.model)
        mock.assert_not_called()

    def test_later_checkpoint_change_rejected(self):
        def changed(path,model):
            if path.parent.name=="scene_002":
                (self.run/"scene_001/anchor.png").write_bytes(b"changed")
            return self.fake_extract(path,model)
        with patch.object(motion,"extract_video",side_effect=changed), self.assertRaisesRegex(ValueError,"changed"):
            motion.observe_completed_run(self.run,self.model)


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.tmp=Path(temp.name)
        modules=patch.dict(sys.modules,{"server":types.SimpleNamespace(PromptServer=type("PromptServer",(),{})),
            "folder_paths":types.SimpleNamespace(get_output_directory=lambda:str(self.tmp))})
        modules.start();self.addCleanup(modules.stop)
        spec=importlib.util.spec_from_file_location("gtrg_observation_nodes",ROOT/"comfy/custom_nodes/ComfyUI_GTRG_Diagnostics/__init__.py")
        self.n=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.n)
        self.run=self.tmp/"ASMO_1_4"/"pilot";self.run.mkdir(parents=True)
        write(self.run/"manifest.json",{});write(self.run/"status.json",{"state":"rendering"})
        self.repo=self.tmp/"repo";(self.repo/"src/audio_analyze").mkdir(parents=True)
        (self.repo/"src/audio_analyze/asmo_body_motion.py").write_bytes(b"source")
        self.model=self.tmp/"model.task";self.model.write_bytes(b"model")

    def test_reservation_once_even_before_render_complete(self):
        with patch.object(self.n.threading,"Thread") as thread, patch.object(self.n,"_run") as invoke:
            run=self.n._snapshot("pilot")
            first=self.n._schedule_observation(run,self.repo,Path(sys.executable),self.model,None)
            second=self.n._schedule_observation(run,self.repo,Path(sys.executable),self.model,None)
        self.assertIn("scheduled",first);self.assertIn("already reserved",second)
        self.assertEqual(thread.call_count,1);invoke.assert_not_called()

    def test_body_node_schedules_without_gpu_or_direct_inspection(self):
        with patch.object(self.n.threading,"Thread") as thread:
            r=self.n.ASMOBodyMotionObserver().execute({"repo":str(self.repo)},True,sys.executable,str(self.model),"","",self.n._snapshot("pilot"))
        self.assertEqual(r["result"],("",));self.assertEqual(r["ui"]["gtrg_run"],["pilot"]);thread.assert_called_once()

    def test_worker_stops_on_failed_render(self):
        write(self.run/"status.json",{"state":"failed"})
        d=self.run/"asmo_body_observation";d.mkdir()
        with patch.object(self.n,"_run") as invoke:
            self.n._observe_after_run("pilot",d,self.repo,Path(sys.executable),self.model,None,{})
        invoke.assert_not_called()
        self.assertEqual(json.loads((d/"status.json").read_text())["state"],"stopped")

    def test_worker_handoff_uses_exact_run_not_new_render(self):
        write(self.run/"status.json",{"state":"complete_draft"})
        d=self.run/"asmo_body_observation";d.mkdir()
        def fake(args,*unused):
            self.assertIn("--run-directory",args);self.assertIn(self.run,args)
            write(d/"body_motion.json",{"status":"diagnostic_only","promotion_allowed":False})
        with patch.object(self.n,"_run",side_effect=fake) as invoke:
            self.n._observe_after_run("pilot",d,self.repo,Path(sys.executable),self.model,None,{})
        invoke.assert_called_once()
        self.assertEqual(json.loads((d/"status.json").read_text())["state"],"complete")

    def test_timeout_does_not_retry(self):
        d=self.run/"asmo_body_observation";d.mkdir()
        with patch.object(self.n,"_run") as invoke:
            self.n._observe_after_run("pilot",d,self.repo,Path(sys.executable),self.model,None,{},timeout=0)
        invoke.assert_not_called()
        self.assertEqual(json.loads((d/"status.json").read_text())["state"],"timed_out")


class PackageUpgradeTests(unittest.TestCase):
    def test_explicit_nodes_only_upgrade_preserves_workflows_and_backup(self):
        spec=importlib.util.spec_from_file_location("installer",ROOT/"scripts/install_gtrg_diagnostics.py")
        installer=importlib.util.module_from_spec(spec);spec.loader.exec_module(installer)
        with tempfile.TemporaryDirectory() as tmp:
            comfy=Path(tmp)/"ComfyUI";(comfy/"custom_nodes").mkdir(parents=True)
            (comfy/"main.py").touch()
            path=comfy/"custom_nodes"/installer.PACKAGE
            path.mkdir()
            (path/"__init__.py").write_bytes(b"prior")
            wf=comfy/"user/default/workflows/original.json";wf.parent.mkdir(parents=True);wf.write_bytes(b"original")
            fake={"__init__.py":motion._digest(path/"__init__.py")}
            listener=types.SimpleNamespace(connect_ex=lambda address:1,settimeout=lambda timeout:None)
            with patch.object(installer,"PREVIOUS",fake),patch.object(installer.socket,"socket",return_value=nullcontext(listener)):
                dest,target=installer.install(Path(tmp),upgrade=True,nodes_only=True)
            self.assertIsNone(target);self.assertEqual(dest,path)
            self.assertEqual(wf.read_bytes(),b"original")
            backup=list((comfy/"user/gtrg_node_backups").glob("*/__init__.py"))
            self.assertEqual(backup[0].read_bytes(),b"prior")
            self.assertEqual((path/"__init__.py").read_bytes(),(ROOT/"comfy/custom_nodes"/installer.PACKAGE/"__init__.py").read_bytes())

    def test_unknown_package_is_not_overwritten(self):
        spec=importlib.util.spec_from_file_location("installer",ROOT/"scripts/install_gtrg_diagnostics.py")
        installer=importlib.util.module_from_spec(spec);spec.loader.exec_module(installer)
        with tempfile.TemporaryDirectory() as tmp:
            comfy=Path(tmp)/"ComfyUI";(comfy/"custom_nodes").mkdir(parents=True)
            (comfy/"main.py").touch()
            dest=comfy/"custom_nodes"/installer.PACKAGE;dest.mkdir()
            (dest/"__init__.py").write_bytes(b"custom local change")
            with self.assertRaisesRegex(ValueError,"differ"):
                installer.install(Path(tmp),upgrade=True,nodes_only=True)
            self.assertEqual((dest/"__init__.py").read_bytes(),b"custom local change")
