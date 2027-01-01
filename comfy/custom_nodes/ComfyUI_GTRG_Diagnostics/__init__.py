"""Visible, opt-in GTRG integration; does not replace the rendering adapter."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import uuid

WEB_DIRECTORY = "./web"
TERMINAL = {"complete", "complete_draft", "failed", "review_required"}
OBSERVATION_TERMINAL = {"complete", "failed", "stopped", "timed_out"}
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


def _observation_state(run):
    root = Path(run["path"]).parent
    directory = root / "asmo_body_observation"
    if not directory.exists():
        return None
    if directory.resolve().parent != root or directory.is_symlink():
        return {"state": "failed", "detail": "Observation directory redirected"}
    status = directory / "status.json"
    if not status.is_file():
        return {"state": "scheduled"}
    if status.resolve().parent != directory or status.is_symlink():
        return {"state": "failed", "detail": "Observation status redirected"}
    return json.loads(status.read_text(encoding="utf-8"))


def _summary(run):
    data = run["status"]
    lines = [f'Run: {run["name"]}', f'State: {data.get("state", "unknown")}',
             f'Completed scenes: {data.get("completed_scenes", 0)}',
             f'Scene: {data.get("scene", "-")}', str(data.get("error", ""))[:1000]]
    observation = _observation_state(run)
    if observation:
        lines += ["ASMO CPU observation: " + str(observation.get("state", "unknown")),
                  str(observation.get("detail", ""))[:1000]]
    return "\n".join(lines).strip()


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


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _observation_status(directory, state, detail=""):
    tmp = directory / (uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("x", encoding="utf-8") as f:
            json.dump({"state": state, "detail": detail}, f)
        tmp.replace(directory / "status.json")
    finally:
        tmp.unlink(missing_ok=True)


def _observe_after_run(name, directory, repo, python, model, cues, sealed, timeout=14400):
    """No Comfy queue submission or rendering; wait on the existing coordinator."""
    deadline = time.monotonic() + timeout
    report = directory / "body_motion.json"
    try:
        while True:
            run = _snapshot(name)
            state = run["status"].get("state")
            if state in {"failed", "review_required"}:
                _observation_status(directory, "stopped", f"Render state: {state}. No observation performed.")
                return
            if state in {"complete", "complete_draft"}:
                break
            if time.monotonic() >= deadline:
                _observation_status(directory, "timed_out", "Render did not reach completion; no retry.")
                return
            time.sleep(3)
        if any(_digest(path) != sha for path, sha in sealed.items()):
            raise ValueError("Observer source, pose model or cue input changed while waiting")
        _observation_status(directory, "observing")
        args = [python, "-m", "audio_analyze.asmo_body_motion", "--run-directory",
                Path(run["path"]).parent, "--pose-model", model, "--out", report]
        if cues:
            args += ["--cues", cues]
        _run(args, repo, directory, "body_motion", 300)
        evidence = json.loads(report.read_text(encoding="utf-8"))
        if (evidence.get("status") != "diagnostic_only" or evidence.get("promotion_allowed") is not False
                or any(_digest(path) != sha for path, sha in sealed.items())):
            raise ValueError("Unexpected or changed observation evidence")
        _observation_status(directory, "complete", "Scene observations saved; no policy promotion. " + str(report))
    except Exception as exc:
        _observation_status(directory, "failed", str(exc)[:1000])


def _schedule_observation(run, repo, python, model, cues):
    name = run["name"]
    latest = _snapshot(name)
    if latest["status"].get("state") in {"failed", "review_required"}:
        return "Run failed or requires review; no observation scheduled."
    root = Path(latest["path"]).parent
    directory = root / "asmo_body_observation"
    # A durable per-run reservation also prevents duplicate scheduling on requeue.
    sealed = {p: _digest(p) for p in (repo/"src/audio_analyze/asmo_body_motion.py", model, *([cues] if cues else []))}
    try:
        directory.mkdir(exist_ok=False)
    except FileExistsError:
        return "Observation already reserved for this run; no automatic retry."
    _observation_status(directory, "scheduled")
    try:
        threading.Thread(target=_observe_after_run,
                         args=(name, directory, repo, python, model, cues, sealed),
                         daemon=True, name="GTRG-ASMO-observation").start()
    except Exception as exc:
        _observation_status(directory, "failed", str(exc)[:1000])
        raise
    return "CPU observation scheduled for exact scene checkpoints after render completion."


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
        if not video_path and not run:
            return _result("", "Select a linked run or direct video.")
        if run and not pose_model:
            return _result("", "Set the local pose .task model to schedule observation.")
        repo = _repo(inputs)
        python = _python(inputs, project_python)
        model = _file(pose_model, "Local pose .task model")
        if run:
            cues = _file(cues_path, "Per-scene cue JSON") if cues_path else None
            message = _schedule_observation(run, repo, python, model, cues)
            # Report output must not imply the file already exists.
            return _result("", message, gtrg_run=[run["name"]])
        video = _file(video_path, "Video")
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


class GTRGClipDuration:
    CATEGORY = "GTRG/Timing"
    FUNCTION = "execute"
    RETURN_TYPES = ("FLOAT", "INT")
    RETURN_NAMES = ("duration", "fps")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "seconds": ("FLOAT", {"default": 4.0, "min": 0.5, "max": 120.0, "step": 0.1}),
            "fps": ("INT", {"default": 24, "min": 1, "max": 60}),
        }}

    def execute(self, seconds, fps):
        # Preserve requested timeline duration; the coordinator owns model alignment.
        if not 0.5 <= seconds <= 120 or not 1 <= fps <= 60:
            raise ValueError("Invalid clip duration or frame rate")
        return (float(seconds), int(fps))



def _editorial_module(repo, name):
    import importlib.util
    path = repo / "src/audio_analyze" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _editorial_job_directory(job):
    import folder_paths
    if not re.fullmatch(r"[a-f0-9]{32}", job):
        raise ValueError("Invalid editorial job")
    root = Path(folder_paths.get_output_directory()).resolve()
    directory = (root / "GTRG_Rhythmic" / job).resolve()
    if directory.parent != root / "GTRG_Rhythmic":
        raise ValueError("Editorial job directory redirected")
    return directory


def _editorial_media(directory):
    return {"filename": "edited.mp4", "subfolder": "GTRG_Rhythmic/" + directory.name,
            "type": "output"}


def _encode_editorial(repo, plan, path, directory):
    engine = _editorial_module(repo, "gtrg_rhythmic_compositor")
    target = directory / "edited.mp4"
    result = engine.render_editorial_plan(plan, target)
    if Path(result["path"]).resolve() != target or not target.is_file():
        raise ValueError("Unexpected editorial export path")
    (directory / "editorial_export.json").write_text(
        json.dumps({"plan": str(path), **result}, indent=2, allow_nan=False), encoding="utf-8")
    return result


def _editorial_snapshot(job):
    directory = _editorial_job_directory(job)
    data = json.loads((directory / "status.json").read_text(encoding="utf-8"))
    result = {"state": data["state"], "text": str(data.get("detail", ""))}
    if data["state"] == "complete":
        if not (directory / "edited.mp4").is_file() or not (directory / "editorial_export.json").is_file():
            raise ValueError("Completed editorial artifacts missing")
        result["video"] = _editorial_media(directory)
    return result


def _finish_editorial_after_run(request, repo, directory, sealed, timeout=14400):
    """Never queue rendering or block ComfyUI's coordinator. One attempt only."""
    try:
        deadline = time.monotonic() + timeout
        while True:
            latest = _snapshot(request["run_name"])
            manifest = json.loads((Path(latest["path"]).parent / "manifest.json").read_text(encoding="utf-8"))
            if manifest["key"] != request["run_key"]:
                raise ValueError("Original run identity changed")
            state = latest["status"].get("state")
            if state in {"complete", "complete_draft"}:
                break
            if state not in {"pending", "submitting", "rendering", "assembling"}:
                _observation_status(directory, "stopped", f"Original run state: {state}. No encoding.")
                return
            if time.monotonic() >= deadline:
                _observation_status(directory, "timed_out", "Original run did not complete; no retry.")
                return
            time.sleep(3)

        if any(_digest(path) != digest for path, digest in sealed.items()):
            raise ValueError("Editorial source changed while waiting")
        if _verified_video(latest) is None:
            raise ValueError("Original run export unavailable")
        _observation_status(directory, "encoding", "CPU editorial encoding in progress.")
        engine = _editorial_module(repo, "gtrg_rhythmic_editor")
        plan = engine.build_checkpoint_editorial_plan(
            Path(latest["path"]).parent, repository=repo, **request["options"])
        path = directory / "editorial_plan.json"
        path.write_text(json.dumps(plan, indent=2, allow_nan=False), encoding="utf-8")
        result = _encode_editorial(repo, plan, path, directory)
        _observation_status(directory, "complete", f"Edited reel: {result['frames']} frames | {result['fps']} FPS")
    except Exception as exc:
        _observation_status(directory, "failed", str(exc)[:1000])


def _schedule_editorial(request, repo):
    # Same completed run and same settings reserve exactly one job.
    job = hashlib.sha256(json.dumps(request, sort_keys=True, allow_nan=False).encode()).hexdigest()[:32]
    directory = _editorial_job_directory(job)
    sealed = {p: _digest(p) for p in (
        repo / "src/audio_analyze/gtrg_rhythmic_editor.py",
        repo / "src/audio_analyze/gtrg_rhythmic_compositor.py")}
    try:
        directory.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        return job
    _observation_status(directory, "waiting", "Waiting for original GTRG run to complete.")
    (directory / "request.json").write_text(json.dumps(request, indent=2), encoding="utf-8")
    try:
        threading.Thread(target=_finish_editorial_after_run, args=(request, repo, directory, sealed),
                         daemon=True, name="GTRG-rhythmic-export").start()
    except Exception as exc:
        _observation_status(directory, "failed", str(exc)[:1000])
        raise
    return job


class GTRGRhythmicEditor(_Fresh):
    CATEGORY = "GTRG/Editorial"
    FUNCTION = "execute"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("editorial_plan",)
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "inputs": ("AAO_CONFIG",),
                "enabled": ("BOOLEAN", {"default": False}),
                "base_clip_json": ("STRING", {
                    "default": "",
                    "multiline": True,
                }),
                "overlays_json": ("STRING", {
                    "default": "[]",
                    "multiline": True,
                }),
                "markers_path": ("STRING", {"default": ""}),
                "duration": ("FLOAT", {
                    "default": 10.0,
                    "min": 0.5,
                    "max": 120.0,
                    "step": 0.1,
                }),
                "fps": ("INT", {
                    "default": 24,
                    "min": 1,
                    "max": 60,
                }),
                "audio_start": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "step": 0.001,
                }),
                "overlay_seconds": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.1,
                    "max": 20.0,
                    "step": 0.1,
                }),
                "fade_seconds": ("FLOAT", {
                    "default": 0.25,
                    "min": 0.0,
                    "max": 5.0,
                    "step": 0.05,
                }),
                "accent_frames": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 12,
                }),
                "sensitivity": ("FLOAT", {
                    "default": 0.35,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                }),
                "black_flashes": ("BOOLEAN", {
                    "default": False,
                }),
            },
             "optional": {
                "run": ("GTRG_RUN",),
                "performance_accents": ("BOOLEAN", {"default": False}),
                "accent_seconds": ("FLOAT", {"default": 0.5, "min": 0.04, "max": 5.0, "step": 0.05}),
                "include_beat_grid": ("BOOLEAN", {"default": False}),
            },
        }

    def execute(
        self, inputs, enabled, base_clip_json,
        overlays_json, markers_path, duration, fps,
        audio_start, overlay_seconds, fade_seconds,
        accent_frames, sensitivity, black_flashes, run=None,
        performance_accents=False, accent_seconds=0.5, include_beat_grid=False,
    ):
        if not enabled:
            return _result("", "Rhythmic Editor disabled.")

        import importlib.util

        repo = _repo(inputs)
        module_path = repo / (
            "src/audio_analyze/gtrg_rhythmic_editor.py"
        )

        spec = importlib.util.spec_from_file_location(
            "gtrg_rhythmic_editor", module_path
        )
        engine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)

        options = dict(overlay_seconds=overlay_seconds, fade_seconds=fade_seconds,
                       accent_frames=accent_frames, sensitivity=sensitivity,
                       black_flashes=black_flashes, performance_accents=performance_accents,
                       accent_seconds=accent_seconds, include_beat_grid=include_beat_grid)
        if run is not None:
            if base_clip_json.strip() or overlays_json.strip() not in ("", "[]") or markers_path.strip():
                raise ValueError("Select a linked run or manual metadata, not both")
            latest = _snapshot(run["name"])
            state = latest["status"].get("state")
            if state in {"pending", "submitting", "rendering", "assembling"}:
                manifest = json.loads((Path(latest["path"]).parent / "manifest.json").read_text(encoding="utf-8"))
                request = {"status":"waiting_for_run", "run_name":latest["name"],
                           "run_key":manifest["key"], "options":options}
                report = _report_dir(repo) / "editorial_plan.json"
                report.write_text(json.dumps(request, indent=2, allow_nan=False), encoding="utf-8")
                return _result(str(report), "Editorial request ready; export can wait for generation.")
            if _verified_video(latest) is None:
                raise ValueError("Select a completed or active GTRG run")
            plan = engine.build_checkpoint_editorial_plan(
                Path(latest["path"]).parent, repository=repo, **options)
        else:
            base = json.loads(base_clip_json)
            overlays = json.loads(overlays_json)
            markers = json.loads(
                _file(markers_path, "Audio markers").read_text(encoding="utf-8-sig"))
            plan = engine.build_editorial_plan(
                base_clip=base, overlays=overlays, markers=markers,
                duration=duration, fps=fps, audio_start=audio_start, **options)
        fps = plan["fps"]

        directory = _report_dir(repo)
        report = directory / "editorial_plan.json"

        report.write_text(
            json.dumps(plan, indent=2, allow_nan=False),
            encoding="utf-8",
        )

        tracks = plan["tracks"]

        message = (
            f"Editorial plan: {plan['total_frames']} frames"
            f" | {fps} FPS"
            f" | {len(tracks['V2'])} overlays"
            f" | {len(tracks['V3'])} accents"
            f" | {report}"
        )

        return _result(str(report), message)


class GTRGRhythmicExport(_Fresh):
    """Opt-in CPU export, separate from original GTRG run artifacts."""
    CATEGORY = "GTRG/Editorial"
    FUNCTION = "execute"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "inputs": ("AAO_CONFIG",),
            "editorial_plan": ("STRING", {"forceInput": True}),
            "enabled": ("BOOLEAN", {"default": False}),
        }}

    def execute(self, inputs, editorial_plan, enabled):
        if not enabled:
            return _result("", "Rhythmic export disabled: no encoding.")
        if not editorial_plan:
            return _result("", "No editorial plan available: no encoding.")
        import folder_paths
        import importlib.util

        repo = _repo(inputs)
        path = _file(editorial_plan, "Editorial plan")
        plan = json.loads(path.read_text(encoding="utf-8-sig"))
        if plan.get("status") == "bypassed":
            return _result("", "Editorial plan bypassed: no encoding.")
        if plan.get("status") == "waiting_for_run":
            job = _schedule_editorial(plan, repo)
            return _result("", "Editorial export reserved; waiting for original run.",
                           gtrg_editorial_job=[job])

        root = Path(folder_paths.get_output_directory()).resolve()
        subfolder = "GTRG_Rhythmic/" + uuid.uuid4().hex
        directory = (root / subfolder).resolve()
        if directory.parent.parent != root:
            raise ValueError("Editorial output directory redirected")
        directory.mkdir(parents=True, exist_ok=False)
        target = directory / "edited.mp4"
        result = _encode_editorial(repo, plan, path, directory)
        return _result(str(target), f"Edited reel: {result['frames']} frames | {result['fps']} FPS\n{target}",
                       gtrg_editorial_video=[{"filename": target.name, "subfolder": subfolder,
                                                "type": "output"}])


NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in (
    GTRGDependencyGate, GTRGRunStatus, ASMOBodyMotionObserver, ASMOCumulativeEvaluator, GTRGClipDuration, GTRGRhythmicEditor, GTRGRhythmicExport)}
NODE_DISPLAY_NAME_MAPPINGS = {
    "GTRGRhythmicExport": "GTRG | Rhythmic Export (CPU)",
    "GTRGRhythmicEditor": "GTRG | Rhythmic Editor",
    "GTRGClipDuration": "GTRG | Clip Duration",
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

    @instance.routes.get("/gtrg/diagnostics/editorial")
    async def editorial(request):
        try:
            return web.json_response(_editorial_snapshot(request.query.get("job", "")))
        except (OSError, ValueError, TypeError, KeyError, UnicodeError):
            return web.json_response({"text": "Editorial status unavailable"}, status=404)

    @instance.routes.get("/gtrg/diagnostics/status")
    async def status(request):
        try:
            run = _snapshot(request.query.get("run", ""))
            observation = _observation_state(run)
            return web.json_response({"text": _summary(run), "state": run["status"].get("state"),
                                      "observation_state": observation.get("state") if observation else None})
        except (OSError, ValueError, TypeError, UnicodeError):
            return web.json_response({"text": "Run status unavailable"}, status=404)


# CPU importers do not necessarily create a service singleton.
_register()
