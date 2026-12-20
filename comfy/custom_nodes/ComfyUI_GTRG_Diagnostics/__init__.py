"""Visible, opt-in GTRG integration; does not replace the rendering adapter."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

WEB_DIRECTORY = "./web"
TERMINAL = {"complete", "complete_draft", "failed", "review_required"}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def _root():
    import folder_paths
    return (Path(folder_paths.get_output_directory()) / "ASMO_1_4").resolve()


def _status_path(name):
    if not NAME.fullmatch(name):
        raise ValueError("Specify an exact existing GTRG run name")
    path = (_root() / name / "status.json").resolve()
    if path.parent.parent != _root() or path.parent.name != name:
        raise ValueError("Run path escapes GTRG output")
    if not (path.parent / "manifest.json").is_file():
        raise ValueError("GTRG run manifest not found")
    return path


def _snapshot(name):
    path = _status_path(name)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"state": "pending"}
    if not isinstance(data, dict):
        raise ValueError("Invalid run status")
    return {"name": name, "status": data, "path": str(path)}


def _summary(run):
    data = run["status"]
    return "\n".join([f'Run: {run["name"]}', f'State: {data.get("state", "unknown")}',
                      f'Completed scenes: {data.get("completed_scenes", 0)}',
                      f'Scene: {data.get("scene", "-")}', str(data.get("error", ""))[:1000]]).strip()


def _result(value, message, **ui):
    return {"ui": {"text": [message], **ui}, "result": (value,)}


def _file(raw, label):
    if not raw:
        raise ValueError(f"{label} required")
    path = Path(raw).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"{label} not found: {path}")
    return path


def _repo(inputs):
    path = Path(inputs["repo"]).resolve()
    if not (path / "src" / "audio_analyze").is_dir():
        raise ValueError("Set the correct Audio-Analyze repository in AAOInputs")
    return path


def _report_dir(repo):
    path = repo / "outputs" / "gtrg_node_diagnostics" / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=False)
    return path


def _run(args, repo, directory, label, timeout):
    env = dict(os.environ, PYTHONPATH=str(repo / "src"))
    with (directory / (label + ".log")).open("xb") as log:
        try:
            subprocess.run([str(arg) for arg in args], cwd=repo, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout)
        except (subprocess.SubprocessError, OSError) as exc:
            raise RuntimeError(f"{label} failed; see {log.name} in {directory}: {exc}") from exc


def _python(inputs, explicit):
    return _file(explicit or inputs.get("python") or inputs.get("python_path"), "Project Python")


def _verified_video(run):
    latest = _snapshot(run["name"])
    data = latest["status"]
    if data.get("state") not in {"complete", "complete_draft"}:
        return None
    export = data.get("export", {})
    path = _file(export.get("path"), "Completed video")
    if path.parent != Path(latest["path"]).parent or path.name not in {"continuous.mp4", "continuous-draft.mp4"}:
        raise ValueError("Unexpected run export path")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    if h.hexdigest() != export.get("sha256"):
        raise ValueError("Export hash mismatch")
    return path


class _Fresh:
    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")


class GTRGDependencyGate(_Fresh):
    CATEGORY = "GTRG/Diagnostics"
    FUNCTION = "execute"
    RETURN_TYPES = ("AAO_CONFIG",)
    RETURN_NAMES = ("inputs",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"inputs": ("AAO_CONFIG",)}}

    def execute(self, inputs):
        import folder_paths
        repo = _repo(inputs)
        directory = _report_dir(repo)
        _run([sys.executable, "-s", "-c",
              "import sys;sys.path.insert(0,sys.argv[1]);from gtrg_local_night_preflight import check_ollama;check_ollama(allow_start=True)",
              repo / "scripts"], repo, directory, "ollama", 180)
        _run([sys.executable, "-s", repo / "scripts/gtrg_gpu_runtime.py",
              "--embedded", sys.executable, "--storage", folder_paths.base_path,
              "--report", directory / "gpu.json"], repo, directory, "gpu_wrapper", 180)
        if json.loads((directory / "gpu.json").read_text(encoding="utf-8")).get("status") != "passed":
            raise RuntimeError("GPU readiness did not pass")
        return _result(inputs, f"Ollama and tiny CUDA readiness passed. Not model validation.\n{directory}")


class GTRGRunStatus(_Fresh):
    CATEGORY = "GTRG/Diagnostics"
    FUNCTION = "execute"
    RETURN_TYPES = ("GTRG_RUN",)
    RETURN_NAMES = ("run",)
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"run_name": ("STRING", {"default": ""})},
                "optional": {"status_path": ("STRING", {"forceInput": True})}}

    def execute(self, run_name, status_path=None):
        if status_path:
            path = Path(status_path).resolve()
            name = path.parent.name
            if path != _status_path(name):
                raise ValueError("Linked status is not a GTRG run status")
            if run_name and run_name != name:
                raise ValueError("Clear manual run name when using a linked run")
        else:
            name = run_name
        if not name:
            return _result(None, "No run selected.")
        run = _snapshot(name)
        return _result(run, _summary(run), gtrg_run=[name])


class ASMOBodyMotionObserver(_Fresh):
    CATEGORY = "GTRG/Diagnostics"
    FUNCTION = "execute"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"inputs": ("AAO_CONFIG",),
                             "enabled": ("BOOLEAN", {"default": False}),
                             "project_python": ("STRING", {"default": ""}),
                             "pose_model": ("STRING", {"default": ""}),
                             "video_path": ("STRING", {"default": ""}),
                             "cues_path": ("STRING", {"default": ""})},
                "optional": {"run": ("GTRG_RUN",)}}

    def execute(self, inputs, enabled, project_python, pose_model, video_path, cues_path, run=None):
        if not enabled:
            return _result("", "Disabled: no clip inspection or inference.")
        if video_path and run:
            raise ValueError("Select either a direct video or a linked run")
        video = _file(video_path, "Video") if video_path else (_verified_video(run) if run else None)
        if video is None:
            return _result("", "No verified completed video yet; evaluate after generation.")
        repo = _repo(inputs)
        python = _python(inputs, project_python)
        model = _file(pose_model, "Local pose .task model")
        directory = _report_dir(repo)
        report = directory / "body_motion.json"
        args = [python, "-m", "audio_analyze.asmo_body_motion", "--video", video,
                "--pose-model", model, "--out", report]
        if cues_path:
            args += ["--cues", _file(cues_path, "Cue JSON")]
        _run(args, repo, directory, "body_motion", 300)
        _file(report, "Observer report")
        return _result(str(report), f"CPU observation saved; no policy promotion.\n{report}")


class ASMOCumulativeEvaluator(_Fresh):
    CATEGORY = "GTRG/Diagnostics"
    FUNCTION = "execute"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"inputs": ("AAO_CONFIG",),
                             "enabled": ("BOOLEAN", {"default": False}),
                             "project_python": ("STRING", {"default": ""}),
                             "manifest": ("STRING", {"default": ""}),
                             "observations": ("STRING", {"default": ""})}}

    def execute(self, inputs, enabled, project_python, manifest, observations):
        if not enabled:
            return _result("", "Disabled: no comparison or learning update.")
        repo = _repo(inputs)
        python = _python(inputs, project_python)
        manifest = _file(manifest, "Experiment manifest")
        observations = _file(observations, "Observations")
        directory = _report_dir(repo)
        report = directory / "cumulative.json"
        _run([python, "-m", "audio_analyze.asmo_cumulative_experiment", "compare",
              "--manifest", manifest, "--observations", observations, "--report", report],
             repo, directory, "cumulative", 300)
        decision = json.loads(report.read_text(encoding="utf-8"))["decision"]
        return _result(str(report), f"Decision: {decision}\n{report}\nNo automatic promotion.")


NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in (
    GTRGDependencyGate, GTRGRunStatus, ASMOBodyMotionObserver, ASMOCumulativeEvaluator)}
NODE_DISPLAY_NAME_MAPPINGS = {
    "GTRGDependencyGate": "GTRG | Dependency Readiness",
    "GTRGRunStatus": "GTRG | Run Status",
    "ASMOBodyMotionObserver": "ASMO | Body Motion Observer (CPU)",
    "ASMOCumulativeEvaluator": "ASMO | Cumulative Learning Evaluation (CPU)",
}


def _register():
    from server import PromptServer
    instance = getattr(PromptServer, "instance", None)
    if instance is None:
        return
    from aiohttp import web

    @instance.routes.get("/gtrg/diagnostics/status")
    async def status(request):
        try:
            run = _snapshot(request.query.get("run", ""))
            return web.json_response({"text": _summary(run), "state": run["status"].get("state")})
        except (OSError, ValueError, TypeError, UnicodeError):
            return web.json_response({"text": "Run status unavailable"}, status=404)


# CPU importers do not necessarily create a service singleton.
_register()
