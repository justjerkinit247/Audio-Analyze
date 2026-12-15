"""A short user submission starts a local coordinator. Each child is a normal Comfy job."""
from pathlib import Path
import hashlib
import json
import re
import threading
import time
import urllib.request
import uuid

from .storage import (accepted, assemble, atomic_json, digest, load, save_scene,
                      validate_audio_length, verify_input_hashes)
from .timeline import LTX, request_clock
from .motion import (BASELINE, GUIDED, SEMANTIC, GUIDED_PROFILES, BeatTracks, add_motion_route, cue_times,
                     measured_guide_evidence, reference_downscale, LORA)

HERE = Path(__file__).parent
LOCK = threading.Lock()
ACTIVE = set()



def reserve_run_root(parent, name):
    """Allocate a fresh reel directory, or retain an explicit resume name."""
    name = name.strip()
    auto = not name or name.lower() == "auto" or name.lower().startswith("auto:")
    if auto:
        prefix = name[5:] if name.lower().startswith("auto:") else "gtrg"
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,50}", prefix):
            raise ValueError("Automatic run prefix must be 1-51 letters, digits, underscores or hyphens, starting with a letter or digit")
    elif not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError("Supply auto, auto:<prefix>, or an explicit alphanumeric run name")
    parent = Path(parent).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    if not auto:
        root = parent / name
        if root.is_symlink() or root.resolve() != root:
            raise ValueError("Run directory must not redirect outside its path")
        root.mkdir(exist_ok=True)
        return root
    for _ in range(16):
        root = parent / (prefix + "-" + uuid.uuid4().hex[:12])
        try:
            root.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        return root
    raise RuntimeError("Could not reserve a unique GTRG run directory")


def run_root(directory):
    import folder_paths
    parent = Path(folder_paths.get_output_directory()).resolve()/"ASMO_1_4"
    path = Path(directory).resolve()
    if path.parent != parent or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}",path.name):
        raise ValueError("Invalid continuation run directory")
    return path


def graph(config, root, index):
    recipe = load(HERE/"native_recipe.json")
    fps = config["fps"]
    recipe["plan"] = dict(class_type="AAOContinuationPlan",inputs=dict(directory=str(root),index=index))
    recipe["18"] = dict(class_type="AAOSceneRenderInputs",inputs=dict(plan=["plan",0],clip_index=1,
                        fps=fps,prompt_mode="asmo_motion",motion_override="",max_chars=5000))
    recipe["gate"] = dict(class_type="AAOASMOMotionLoop", inputs=dict(images=["3",0],
                          render_context=["18",7],seed_image=["18",0],max_attempts=config["attempts"]))
    recipe["19"] = dict(class_type="AAOFinishScene",inputs=dict(images=["gate",0],render_context=["gate",1]))
    recipe["save"] = dict(class_type="AAOContinuationSave",inputs=dict(images=["19",0],context=["gate",1],
                          timing=["19",3],directory=str(root),index=index))
    for ident in ("4","20","21"):
        if recipe[ident]["inputs"]["ckpt_name"] != LTX:
            raise ValueError("Incompatible native model or audio/video VAE")
    for ident,port,expected in (("7","length",["18",3]),("24","frames_number",["18",3]),
                                ("24","frame_rate",["18",4]),("5","frame_rate",["18",4]),
                                ("23","latent",["7",0]),("23","image",["6",0]),
                                ("6","image",["18",0]),("25","audio_latent",["24",0]),
                                ("25","video_latent",["23",0])):
        if recipe[ident]["inputs"].get(port) != expected:
            raise ValueError(f"Incompatible native latent or seed connection at {ident}.{port}")
    profile = config.get("motion_profile", BASELINE)
    if profile in GUIDED_PROFILES:
        if config["attempts"] != 1:
            raise ValueError("Guided motion requires exactly one render attempt until retry capture is verified")
        return add_motion_route(recipe,profile)
    if profile != BASELINE:
        raise ValueError("Unknown motion profile")
    return recipe


def guided_capture_preflight(config, root):
    """Exercise the installed gate before any guided scene is submitted."""
    import sys
    import nodes
    from comfy_execution.graph import DynamicPrompt
    recipe = graph(config,root,1)
    missing = sorted({n["class_type"] for n in recipe.values()} - set(nodes.NODE_CLASS_MAPPINGS))
    if missing:
        raise ValueError("Guided runtime is missing registered nodes: "+", ".join(missing))
    gate = nodes.NODE_CLASS_MAPPINGS["AAOASMOMotionLoop"]
    module = sys.modules[gate.__module__]
    plan = dict(config["inputs"],phase4={"motion_profile":config["motion_profile"]})
    receipt = module.capture_recipe(DynamicPrompt(recipe),"gate",plan)["positive_route"]
    if not receipt.get("guide_route"):
        raise ValueError("Installed ASMO gate has not verified the motion guide; install current Phase 4 adapter")
    return receipt


def guided_model_preflight():
    import folder_paths
    path = folder_paths.get_full_path("loras", LORA)
    if not path:
        raise ValueError("Required local IC-LoRA motion-control model is missing")
    return reference_downscale(path)


def rpc(base, path, data=None):
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(base+path, data=body, headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.load(response)


def execution_failure(item):
    """Return a compact failure summary from ComfyUI history, without prompt data."""
    events = item.get("status", {}).get("messages") or []
    for event in reversed(events):
        if not isinstance(event, (list, tuple)) or len(event) != 2:
            continue
        kind, details = event
        if kind not in ("execution_error", "execution_interrupted") or not isinstance(details, dict):
            continue
        summary = {"event": kind}
        for field in ("node_id", "node_type", "exception_type", "exception_message"):
            value = details.get(field)
            if isinstance(value, (str, int)):
                summary[field] = str(value)[:2000]
        return summary
    return {"event": "unknown"}


def coordinate(root, config, key, base):
    status = root/"status.json"
    index = None
    job = None
    failure = None
    try:
        rows = accepted(root,key,config["windows"])
        if len(rows)==len(config["windows"]) and status.exists():
            old = load(status)
            if old.get("state")=="complete" and (root/"continuous.mp4").is_file():
                if old["export"].get("sha256")==digest(root/"continuous.mp4"):
                    return
        for window in config["windows"][len(rows):]:
            index = window["index"]
            job = None
            prompt = graph(config, root, index)
            queue = rpc(base,"/queue")
            jobs = queue["queue_running"] + queue["queue_pending"]
            ids = [j[1] for j in jobs if j[2].get("save",{}).get("inputs",{}).get("directory")==str(root)]
            if ids:
                raise RuntimeError("An earlier scene job is still active. Resume after it ends.")
            atomic_json(status,dict(state="submitting",scene=index))
            job = rpc(base,"/prompt",dict(prompt=prompt,client_id=uuid.uuid4().hex))["prompt_id"]
            atomic_json(status,dict(state="rendering",scene=index,prompt_id=job))
            while True:
                time.sleep(3)
                item = rpc(base,"/history/"+job).get(job)
                if item is None:
                    queue = rpc(base,"/queue")
                    if any(j[1]==job for j in queue["queue_running"]+queue["queue_pending"]):
                        continue
                    # The job can finish between history and queue snapshots.
                    item = rpc(base,"/history/"+job).get(job)
                    if item is None:
                        raise RuntimeError(f"Scene {index} was cancelled or its history was cleared")
                if item["status"]["status_str"] != "success":
                    failure = execution_failure(item)
                    raise RuntimeError(f"Scene {index} failed. See ComfyUI history {job}")
                break
            rows = accepted(root,key,config["windows"])
            if len(rows) != index:
                raise RuntimeError("Child finished without its accepted checkpoint")
        index = None
        job = None
        atomic_json(status,dict(state="assembling"))
        result = assemble(root,rows,config)
        result["sha256"] = digest(root/"continuous.mp4")
        atomic_json(status,dict(state="complete",export=result))
    except Exception as exc:
        details = dict(state="failed",error=str(exc))
        if index is not None:
            details["scene"] = index
        if job is not None:
            details["prompt_id"] = job
        if failure is not None:
            details["execution_failure"] = failure
        atomic_json(status,details)
    finally:
        with LOCK:
            ACTIVE.discard(root)


class Continuous:
    CATEGORY = "Audio Analyze/Local Video"
    FUNCTION = "execute"
    RETURN_TYPES = ("STRING",)
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"inputs":("AAO_CONFIG",),"model":([LTX],),
                "duration":("FLOAT",{"default":4.0,"min":2.0,"max":400.0}),
                "fps":("INT",{"default":24,"min":1,"max":120}),
                "scenes":("INT",{"default":2,"min":1,"max":20}),
                "attempts":("INT",{"default":1,"min":1,"max":4}),
                "run_name":("STRING",{"default":"auto","tooltip":"auto = new reel each queue; auto:prefix = new named reel; exact run ID = resume"})},
                "optional":{"motion_profile":([BASELINE,*GUIDED_PROFILES],{"default":BASELINE})}}

    def execute(self, inputs, model, duration, fps, scenes, attempts, run_name, motion_profile=BASELINE):
        import av
        import folder_paths
        from server import PromptServer
        if len(inputs["seeds"]) != 1:
            raise ValueError("Supply one identity seed")
        if motion_profile not in (BASELINE,*GUIDED_PROFILES) or (motion_profile in GUIDED_PROFILES and attempts != 1):
            raise ValueError("Unknown motion profile or guided motion requires one render attempt")
        root = reserve_run_root(Path(folder_paths.get_output_directory()).resolve()/"ASMO_1_4", run_name)
        run_name = root.name
        print(f"[GTRG] Run directory: {root}", flush=True)
        with av.open(inputs["audio"]) as container:
            if not container.streams.audio:
                raise ValueError("Original soundtrack has no audio stream")
            rate = container.streams.audio[0].codec_context.sample_rate
        windows = request_clock(model,duration,scenes,fps,rate)
        files = [inputs["audio"],*inputs["seeds"]]+([inputs["lyrics"]] if inputs["lyrics"] else [])
        config = dict(version="1.4", strategy="last_frame_auto",model=model,inputs=inputs,
                      input_hashes={p:digest(p) for p in files},fps=fps,rate=rate,attempts=attempts,
                      windows=windows,adapter_hashes={p.name:digest(p) for p in
                      [*HERE.glob("*.py"),HERE/"native_recipe.json",HERE.parent/"asmo_loop.py",
                       HERE.parent/"nodes.py",HERE.parent/"pipeline_worker.py"]})
        if motion_profile == SEMANTIC and any(w["count"]>4*fps for w in windows):
            raise ValueError("Semantic pilot supports at most four seconds per scene")
        config["motion_profile"] = motion_profile
        if motion_profile in GUIDED_PROFILES:
            guided_capture_preflight(config,root)
            config["motion_reference_downscale_factor"] = guided_model_preflight()
        validate_audio_length(inputs["audio"], rate, windows[-1]["audio_end"])
        verify_input_hashes(config["input_hashes"])
        source = Path(inputs["repo"])/"src"/"audio_analyze"
        if not source.is_dir():
            raise ValueError("Audio Analyze source directory is missing")
        config["repository_modules"] = {str(p.relative_to(source)):digest(p) for p in source.rglob("*.py")}
        key = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
        with LOCK:
            if root in ACTIVE:
                raise RuntimeError("This run is already active")
            manifest = root/"manifest.json"
            if manifest.exists() and load(manifest)["key"] != key:
                raise ValueError("Resume configuration changed. Choose another run name.")
            atomic_json(manifest,dict(key=key,config=config))
            ACTIVE.add(root)
        base = f"http://127.0.0.1:{PromptServer.instance.port}"
        threading.Thread(target=coordinate,args=(root,config,key,base),daemon=True).start()
        message = str(root/"status.json")
        return {"ui":{"text":[message]},"result":(message,)}


class Plan:
    CATEGORY = "Audio Analyze/Local Video"
    FUNCTION = "execute"
    RETURN_TYPES = ("AAO_PLAN",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"directory":("STRING",),"index":("INT",{"min":1})}}

    def execute(self,directory,index):
        from ..nodes import planner_core
        root = run_root(directory)
        manifest = load(root/"manifest.json")
        c = manifest["config"]
        rows = accepted(root,manifest["key"],c["windows"])
        if not 1 <= index <= len(c["windows"]) or index != len(rows)+1:
            raise ValueError("Scene order changed")
        w = c["windows"][index-1]
        inputs = c["inputs"].copy()
        verify_input_hashes(c["input_hashes"])
        if rows:
            inputs["seeds"] = [str(root/f"scene_{index-1:03}"/"anchor.png")]
        core = planner_core()
        started = time.time()
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        plan = core.run_worker(inputs,provider="ollama",ollama_model="gemma3:4b",aspect_ratio="9:16",
                               scene_seconds=w["count"]/c["fps"],start_seconds=w["start"]/c["fps"],
                               continuous_grid=True)
        scene = core.select_scene(plan,1)
        for field,frame in (("start",w["start"]),("end",w["end"])):
            if abs(scene["scene"][field]-frame/c["fps"]) > 0.00051:
                raise ValueError("Semantic plan does not cover requested master interval")
        plan["phase4"] = dict(window=w,rate=c["rate"],fps=c["fps"],started=started,root=directory,
                              identity=c["inputs"]["seeds"][0],model=c["model"],
                              history=[dict(index=r["window"]["index"],prompt=r["review"]["positive_sent_to_ltx"],
                                            observation=r["review"].get("gemma_review")) for r in rows])
        plan["phase4"]["motion_profile"] = c.get("motion_profile",BASELINE)
        if c.get("motion_profile",BASELINE) in GUIDED_PROFILES:
            plan["phase4"]["motion_cues"] = cue_times(scene)
        return (plan,)


class Save:
    CATEGORY = Plan.CATEGORY
    FUNCTION = "execute"
    RETURN_TYPES = ()
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":dict(images=("IMAGE",),context=("AAO_RENDER_CONTEXT",),timing=("STRING",),
                                directory=("STRING",),index=("INT",{"min":1})),
                "optional":{"motion_receipt":("STRING",{"forceInput":True})}}

    def execute(self,images,context,timing,directory,index,motion_receipt=None):
        root = run_root(directory)
        meta = context["plan"]["phase4"]
        manifest = load(root/"manifest.json")
        verify_input_hashes(manifest["config"]["input_hashes"])
        windows = manifest["config"]["windows"]
        if not 1 <= index <= len(windows) or directory != meta["root"] or meta["window"] != windows[index-1]:
            raise ValueError("Invalid accepted scene context")
        profile = manifest["config"].get("motion_profile",BASELINE)
        guided = profile in GUIDED_PROFILES
        if guided != (motion_receipt is not None):
            raise ValueError("Motion guide receipt missing or unexpected")
        planned_guide = json.loads(motion_receipt) if guided else None
        if guided and (planned_guide["profile"] != profile or
                       planned_guide["guide_frames"] != meta["window"]["generated"]):
            raise ValueError("Motion guide receipt does not match scene")
        evidence = measured_guide_evidence(planned_guide,context["asmo_review"],
                                           meta["window"],meta["fps"]) if guided else None
        import torch
        peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
        save_scene(root/f"scene_{index:03}",images,meta["fps"],manifest["key"],meta["window"],
                   context["asmo_review"],dict(seconds=time.time()-meta["started"],timing=json.loads(timing),
                   peak_torch_cuda_allocated_bytes=peak,model_reload_seconds=None,
                   source_plan=context["plan"]["plan_path"],identity=meta["identity"],
                   planned_motion_guide=planned_guide,motion_guide_evidence=evidence))
        return ()


NODES = {"AAOContinuous":Continuous,"AAOContinuationPlan":Plan,"AAOContinuationSave":Save,
         "AAOBeatTracks":BeatTracks}
