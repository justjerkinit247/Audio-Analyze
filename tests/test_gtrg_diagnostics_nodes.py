import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch

import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setup_env(tmp_path, monkeypatch):
    root = tmp_path / "output"
    monkeypatch["server"] = types.SimpleNamespace(PromptServer=type("PromptServer", (), {}))
    monkeypatch["folder_paths"] = types.SimpleNamespace(get_output_directory=lambda: str(root), base_path=str(tmp_path))
    nodes = load(ROOT / "comfy/custom_nodes/ComfyUI_GTRG_Diagnostics/__init__.py", "diagnostics_test")
    run = root / "ASMO_1_4" / "pilot-01"
    run.mkdir(parents=True)
    (run / "manifest.json").write_text("{}")
    repo = tmp_path / "repo"
    (repo / "src/audio_analyze").mkdir(parents=True)
    return nodes, run, {"repo": str(repo), "python": sys.executable}



class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp_path = Path(temp.name)
        mocked = patch.dict(sys.modules)
        mocked.start()
        self.addCleanup(mocked.stop)
        self.env = setup_env(self.tmp_path, sys.modules)

    def test_status_pending_and_link(self):
        n, run, _ = self.env
        got = n.GTRGRunStatus().execute("", str(run / "status.json"))
        assert got["result"][0]["status"]["state"] == "pending"
        assert got["ui"]["gtrg_run"] == ["pilot-01"]
        (run / "status.json").write_text('{"state":"rendering","completed_scenes":1}')
        assert "rendering" in n.GTRGRunStatus().execute("pilot-01")["ui"]["text"][0]


    def test_status_rejects_invalid(self):
        for name in ["../outside", "bad/name", "missing", "a"*65]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.env[0].GTRGRunStatus().execute(name)


    def test_status_rejects_wrong_file(self):
        n, run, _ = self.env
        with self.assertRaises(ValueError):
            n.GTRGRunStatus().execute("", str(run / "manifest.json"))
        with self.assertRaises(ValueError):
            n.GTRGRunStatus().execute("wrong", str(run / "status.json"))


    def test_verified_export_and_corruption(self):
        n, run, _ = self.env
        video = run / "continuous-draft.mp4"
        video.write_bytes(b"test")
        (run / "status.json").write_text(json.dumps({"state":"complete_draft","export":{
            "path":str(video), "sha256": hashlib.sha256(b"test").hexdigest()}}))
        assert n._verified_video(n._snapshot("pilot-01")) == video.resolve()
        video.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "hash"):
            n._verified_video(n._snapshot("pilot-01"))


    def test_gate_preserves_config_and_stops(self):
        n, _, config = self.env
        def run(args, repo, directory, label, timeout):
            if label == "gpu_wrapper":
                (directory / "gpu.json").write_text('{"status":"passed"}')
        with patch.object(n, "_run", side_effect=run) as mock:
            assert n.GTRGDependencyGate().execute(config)["result"][0] is config
            assert [c.args[3] for c in mock.call_args_list] == ["ollama","gpu_wrapper"]
        with patch.object(n, "_run", side_effect=RuntimeError("unavailable")) as mock:
            with self.assertRaises(RuntimeError):
                n.GTRGDependencyGate().execute(config)
            assert mock.call_count == 1


    def test_disabled_and_pending_do_not_inspect(self):
        n, _, config = self.env
        with patch.object(n, "_run") as mock:
            assert n.ASMOBodyMotionObserver().execute(config,False,"","","bad","")["result"] == ("",)
            assert n.ASMOCumulativeEvaluator().execute(config,False,"","bad","bad")["result"] == ("",)
            assert n.ASMOBodyMotionObserver().execute(config,True,"","","","", n._snapshot("pilot-01"))["result"] == ("",)
            mock.assert_not_called()


    def test_explicit_cpu_calls(self):
        n, run, config = self.env
        f = run / "fixture"; f.write_bytes(b"fixture")
        def call(args, repo, directory, label, timeout):
            Path(args[-1]).write_text('{"decision":"hold"}')
        with patch.object(n, "_run", side_effect=call) as mock:
            out = n.ASMOBodyMotionObserver().execute(config,True,sys.executable,str(f),str(f),"")
            assert Path(out["result"][0]).is_file()
            assert "audio_analyze.asmo_body_motion" in mock.call_args.args[0]
            out = n.ASMOCumulativeEvaluator().execute(config,True,sys.executable,str(f),str(f))
            assert "hold" in out["ui"]["text"][0]
            assert "compare" in mock.call_args.args[0]


    def test_rhythmic_editor_disabled(self):
        n, _, _ = self.env
        node = n.NODE_CLASS_MAPPINGS["GTRGRhythmicEditor"]()
        result = node.execute(
            inputs={},
            enabled=False,
            base_clip_json="",
            overlays_json="[]",
            markers_path="",
            duration=10.0,
            fps=24,
            audio_start=0.0,
            overlay_seconds=1.0,
            fade_seconds=0.25,
            accent_frames=1,
            sensitivity=0.35,
            black_flashes=False,
        )
        assert result["result"] == ("",)

    def test_rhythmic_export_disabled_and_empty(self):
        n, _, _ = self.env
        node = n.GTRGRhythmicExport()
        assert node.execute({}, "", False)["result"] == ("",)
        assert node.execute({}, "", True)["result"] == ("",)

    def test_rhythmic_export_preview_contract(self):
        n, _, config = self.env
        repo = Path(config["repo"])
        module = repo/"src/audio_analyze/gtrg_rhythmic_compositor.py"
        module.write_text("def render_editorial_plan(plan, target):\n"
                          "    assert plan['status'] == 'planned'\n"
                          "    target.write_bytes(b'fixture')\n"
                          "    return dict(path=str(target), frames=48, fps=24)\n")
        plan = self.tmp_path/"plan.json"
        plan.write_text('{"status":"planned"}')
        result = n.GTRGRhythmicExport().execute(config, str(plan), True)
        target = Path(result["result"][0])
        assert target.is_file()
        media = result["ui"]["gtrg_editorial_video"][0]
        assert media["filename"] == "edited.mp4"
        assert media["type"] == "output"
        assert target == (self.tmp_path/"output"/media["subfolder"]/"edited.mp4").resolve()
        assert (target.parent/"editorial_export.json").is_file()
        result2 = n.GTRGRhythmicExport().execute(config, str(plan), True)
        assert result2["result"] != result["result"]

    def test_editor_waits_without_blocking_queue(self):
        n, run, config = self.env
        (run/"manifest.json").write_text('{"key":"fixture"}')
        engine = Path(config["repo"])/"src/audio_analyze/gtrg_rhythmic_editor.py"
        engine.write_text("# no rendering or analysis")
        result = n.GTRGRhythmicEditor().execute(
            config, True, "", "[]", "", 10, 24, 0, 1, .25, 1, .35, False,
            run=n._snapshot("pilot-01"))
        request = json.loads(Path(result["result"][0]).read_text())
        assert request["status"] == "waiting_for_run"
        assert request["run_key"] == "fixture"
        assert request["options"]["overlay_seconds"] == 1
        (engine.parent/"gtrg_rhythmic_compositor.py").write_text("# fixture")
        with patch.object(n.threading, "Thread") as thread:
            export = n.GTRGRhythmicExport().execute(config, result["result"][0], True)
            again = n.GTRGRhythmicExport().execute(config, result["result"][0], True)
            assert thread.call_count == 1
            assert export["result"] == ("",)
            assert export["ui"]["gtrg_editorial_job"] == again["ui"]["gtrg_editorial_job"]
            job = export["ui"]["gtrg_editorial_job"][0]
            assert n._editorial_snapshot(job)["state"] == "waiting"

    def test_editorial_worker_stops_failed_run(self):
        n, run, config = self.env
        (run/"manifest.json").write_text('{"key":"fixture"}')
        (run/"status.json").write_text('{"state":"review_required"}')
        directory = n._editorial_job_directory("a"*32)
        directory.mkdir(parents=True)
        request = {"run_name":"pilot-01", "run_key":"fixture", "options":{}}
        with patch.object(n, "_encode_editorial") as encode:
            n._finish_editorial_after_run(request, Path(config["repo"]), directory, {})
            encode.assert_not_called()
        assert n._editorial_snapshot("a"*32)["state"] == "stopped"

    def test_editorial_worker_completed_run(self):
        n, run, config = self.env
        (run/"manifest.json").write_text('{"key":"fixture"}')
        (run/"status.json").write_text('{"state":"complete_draft"}')
        directory = n._editorial_job_directory("b"*32)
        directory.mkdir(parents=True)
        request = {"run_name":"pilot-01", "run_key":"fixture", "options":{}}
        fake_engine = types.SimpleNamespace(build_checkpoint_editorial_plan=lambda *a, **k: {"status":"planned"})
        def encode(repo, plan, path, dest):
            (dest/"edited.mp4").write_bytes(b"fixture")
            (dest/"editorial_export.json").write_text("{}")
            return {"frames":48,"fps":24}
        with patch.object(n, "_verified_video", return_value=run/"continuous-draft.mp4"), \
                patch.object(n, "_editorial_module", return_value=fake_engine), \
                patch.object(n, "_encode_editorial", side_effect=encode):
            n._finish_editorial_after_run(request, Path(config["repo"]), directory, {})
        snap = n._editorial_snapshot("b"*32)
        assert snap["state"] == "complete"
        assert snap["video"]["filename"] == "edited.mp4"

    def test_editor_wiring(self):
        n, _, _ = self.env
        workflow = json.loads(next((ROOT/"comfy/workflows").glob("*Final LTX 2.3 Native Local Version 1.4.json")).read_text())
        nodes = {x["id"]:x for x in workflow["nodes"]}
        optional = {"GTRGClipDuration", "GTRGRhythmicEditor", "GTRGRhythmicExport"}
        assert optional <= set(n.NODE_CLASS_MAPPINGS)
        required = set(n.NODE_CLASS_MAPPINGS) - optional
        assert required | {"AAOInputs", "AAOContinuous"} <= {
            x["type"] for x in nodes.values()
        }
        for ident, src, slot, dst, inp, typ in workflow["links"]:
            assert nodes[src]["outputs"][slot]["type"] == typ
            assert typ in nodes[dst]["inputs"][inp]["type"].split(",")
            assert ident in nodes[src]["outputs"][slot]["links"]
            assert nodes[dst]["inputs"][inp]["link"] == ident
        for i in (5068,5069):
            assert nodes[i]["widgets_values"][0] is False
        assert nodes[31]["widgets_values"] == ["ltx-2.3-22b-dev-fp8.safetensors",4,24,2,1,"auto","","prompt_only"]


    def test_installer_idempotent_and_non_overwriting(self):
        installer = load(ROOT/"scripts/install_gtrg_diagnostics.py","install_diagnostics_test")
        comfy = self.tmp_path/"ComfyUI"; (comfy/"custom_nodes").mkdir(parents=True)
        (comfy/"main.py").touch()
        package, workflow = installer.install(self.tmp_path)
        assert installer.install(self.tmp_path) == (package, workflow)
        assert workflow.is_file()
        (package/"__init__.py").write_text("local change")
        with self.assertRaisesRegex(ValueError, "differ"):
            installer.install(self.tmp_path)
        assert (package/"__init__.py").read_text() == "local change"
