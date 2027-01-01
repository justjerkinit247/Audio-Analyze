"""A short user submission starts a local coordinator. Each child is a normal Comfy job."""
from pathlib import Path
import hashlib
import copy
import json
import re
import threading
import time
import urllib.request
import uuid

from .storage import (accepted, assemble, atomic_json, digest, load, save_scene,
                      verify_inputs, checkpoint_quality, validate_audio_length)
from .timeline import LTX, LTX_DISTILLED, LTX2, LTX25, ALTERNATE_AV_MODELS, FAST, FAST_DEV, FAST_MODELS, FAST_ENCODER, ROUTED_MODELS, continuous_model_choices, is_auto_model, resolve_auto_model, request_clock
from .motion import (BASELINE, GUIDED, SEMANTIC, GUIDED_PROFILES, BeatTracks, add_motion_route, cue_times,
                     measured_guide_evidence, reference_downscale, LORA)

HERE = Path(__file__).parent
LTX25_UNET = str(Path("distilled") / LTX25)
LTX25_CLIP = "gemma4-12b-with-proj-ltx-2.5-Q2_K.gguf"
LTX25_VIDEO_VAE = "ltx-2.5-video-vae-conv-bf16.safetensors"
LTX25_AUDIO_VAE = "ltx-2.5-audio-vae-bf16.safetensors"
LTX2_ENCODER = "gemma_3_12B_it_fp4_mixed.safetensors"
LOCK = threading.Lock()
ACTIVE = set()



def preflight_model_files(model, folder_paths):
    """Reject missing compatible components before reserving the run."""
    if model == LTX2:
        for kind, name in (("checkpoints", LTX2), ("text_encoders", LTX2_ENCODER)):
            if not folder_paths.get_full_path(kind, name):
                raise ValueError(f"Selected LTX-2 component is missing: {name}")
    elif model in ALTERNATE_AV_MODELS:
        required = (("checkpoints",model),) if model == LTX_DISTILLED else (
            ("unet",LTX25_UNET),("clip",LTX25_CLIP),
            ("vae",LTX25_VIDEO_VAE),("vae",LTX25_AUDIO_VAE))
        for kind,name in required:
            if not folder_paths.get_full_path(kind,name):
                raise ValueError(f"Selected model component is missing: {name}")
    if model in FAST_MODELS:
        if not folder_paths.get_full_path("checkpoints", model):
            raise ValueError(f"Selected LTXV checkpoint is missing: {model}")
        if not folder_paths.get_full_path("text_encoders", FAST_ENCODER):
            raise ValueError(f"Selected LTXV model requires text encoder: {FAST_ENCODER}")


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
    if config.get("auto_model"):
        return compile_auto_scene(config, root, index)
    profile = config.get("motion_profile", BASELINE)
    if profile not in (BASELINE, *GUIDED_PROFILES):
        raise ValueError("Unknown motion profile")
    if "canvas" in config:
        if profile != BASELINE:
            raise ValueError("Select the dedicated LTX 2.3 API for an automatic IC-LoRA guide")
        result = copy.deepcopy(config["canvas"])
        for node in result.values():
            if node["class_type"] == "AAOSceneWindow":
                node["inputs"].update(run_directory=str(root),scene_index=index)
            elif node["class_type"] == "AAOContinuous":
                node["inputs"]["scene_execution"] = True
        return result
    if config.get("model") in (*FAST_MODELS, *ALTERNATE_AV_MODELS):
        raise ValueError("Selected model requires the connected production canvas")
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
    if profile in GUIDED_PROFILES:
        if config["attempts"] != 1:
            raise ValueError("Guided motion requires exactly one render attempt until retry capture is verified")
        return add_motion_route(recipe,profile)
    return recipe



def compile_auto_scene(config, root, index):
    """Build a child render using the selected local components."""
    spec = config["auto_model"]
    if config.get("motion_profile", BASELINE) != BASELINE:
        raise ValueError("Automatic LTX routing supports prompt_only motion")
    base = dict(config, model=LTX)
    base.pop("auto_model")
    recipe = graph(base, root, index)
    family = spec["family"]

    def node(kind, **inputs):
        return dict(class_type=kind, inputs=inputs)

    if family.startswith("ltxv096"):
        recipe["4"] = node("CheckpointLoaderSimple", ckpt_name=spec["model"])
        recipe["20"] = node("CLIPLoader", clip_name=spec["text_encoder"], type="ltxv")
        recipe["9"]["inputs"].update(model=["4", 0], positive=["5", 0], negative=["5", 1],
                                     cfg=1.0 if family.endswith("distilled") else 3.0)
        recipe["10"] = node("LTXVScheduler", steps=8 if family.endswith("distilled") else 20,
                            max_shift=2.05, base_shift=0.95, stretch=True, terminal=0.1,
                            latent=["23", 0])
        recipe["11"]["inputs"]["latent_image"] = ["23", 0]
        recipe["3"]["inputs"]["samples"] = ["11", 0]
    elif family in ("ltx23_dev", "ltx23_distilled", "ltx2_distilled"):
        recipe["4"] = node("CheckpointLoaderSimple", ckpt_name=spec["model"])
        recipe["20"] = node("LTXAVTextEncoderLoader", text_encoder=spec["text_encoder"],
                            ckpt_name=spec["model"], device="default")
        recipe["21"] = node("LTXVAudioVAELoader", ckpt_name=spec["model"])
        recipe["9"]["inputs"].update(model=["4", 0], cfg=1.0)
        if family == "ltx23_dev":
            if spec.get("lora"):
                recipe["22"] = node("LoraLoaderModelOnly", model=["4", 0],
                                    lora_name=spec["lora"], strength_model=0.5)
                recipe["9"]["inputs"]["model"] = ["22", 0]
            else:
                recipe["9"]["inputs"]["cfg"] = 3.0
                recipe["10"] = node("LTXVScheduler", steps=20, max_shift=2.05, base_shift=0.95,
                                    stretch=True, terminal=0.1, latent=["23", 0])
    elif family == "ltx25_distilled":
        model = spec["model"]
        encoder = spec["text_encoder"]
        recipe["4"] = (node("UnetLoaderGGUF", unet_name=model) if model.lower().endswith(".gguf")
                       else node("UNETLoader", unet_name=model, weight_dtype="default"))
        recipe["20"] = (node("CLIPLoaderGGUF", clip_name=encoder, type="ltxv")
                        if encoder.lower().endswith(".gguf")
                        else node("CLIPLoader", clip_name=encoder, type="ltxv"))
        recipe["21"] = node("VAELoader", vae_name=spec["audio_vae"])
        recipe["9"]["inputs"].update(model=["4", 0], cfg=1.0)
        recipe["25"]["inputs"]["video_latent"] = ["23", 0]
        recipe["8"]["inputs"]["sampler_name"] = "euler_ancestral"
        recipe["video_vae"] = node("VAELoader", vae_name=spec["video_vae"])
    else:
        raise ValueError("Unsupported automatic LTX family")
    if spec.get("video_vae") and family != "ltx25_distilled":
        recipe["video_vae"] = node("VAELoader", vae_name=spec["video_vae"])
    if "video_vae" in recipe:
        recipe["23"]["inputs"]["vae"] = ["video_vae", 0]
        recipe["3"]["inputs"]["vae"] = ["video_vae", 0]
    if spec.get("audio_vae") and family != "ltx25_distilled":
        recipe["21"] = node("VAELoader", vae_name=spec["audio_vae"])

    # Submit only ancestors of the checkpoint saver. Unused model loaders must
    # never be validated or loaded by ComfyUI.
    needed = {}
    def visit(ident):
        if ident in needed:
            return
        needed[ident] = recipe[ident]
        for value in recipe[ident]["inputs"].values():
            if isinstance(value, list):
                visit(value[0])
    visit("save")
    return needed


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
    # A loaded GTX 1070 can leave the local HTTP loop unresponsive during
    # offloading. Retry only reads. Retrying a submission could start two jobs.
    for attempt in range(12):
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                return json.load(response)
        except (TimeoutError, urllib.error.URLError) as exc:
            if data is not None or isinstance(exc, urllib.error.HTTPError) or attempt==11:
                raise
            time.sleep(3)


def completion_state(quality_status):
    """Return an unambiguous terminal state for the exported quality class."""
    if quality_status == "machine_accepted":
        return "complete"
    if quality_status == "draft":
        return "complete_draft"
    raise ValueError(f"Unknown export quality status: {quality_status}")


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


def coordinate(root, config, key, base, client_id=None):
    status = root/"status.json"
    index = None
    job = None
    failure = None
    try:
        verify_inputs(config)
        rows = accepted(root,key,config["windows"])
        pending = root/"review_pending.json"
        if pending.exists() and load(pending)["scene"] <= len(rows):
            pending.unlink()  # checkpoint committed before interruption
        if len(rows)==len(config["windows"]) and status.exists():
            old = load(status)
            old_export = old.get("export", {})
            old_path = Path(old_export.get("path", root/"continuous.mp4"))
            if "quality_status" in old_export:
                expected_state = completion_state(old_export["quality_status"])
                if (old.get("state")==expected_state and old_path.parent == root and old_path.is_file()
                        and old_export.get("sha256")==digest(old_path)):
                    return
        for window in config["windows"][len(rows):]:
            index = window["index"]
            job = None
            pending = root/"review_pending.json"
            if pending.exists() and load(pending)["scene"]==index:
                atomic_json(status,dict(state="review_required",**load(pending)))
                return
            prompt = graph(config, root, index)
            queue = rpc(base,"/queue")
            jobs = queue["queue_running"] + queue["queue_pending"]
            ids = [j[1] for j in jobs if any(n.get("inputs",{}).get("run_directory",n.get("inputs",{}).get("directory"))==str(root)
                                             for n in j[2].values())]
            if ids:
                raise RuntimeError("An earlier scene job is still active. Resume after it ends.")
            verify_inputs(config)
            atomic_json(status,dict(state="submitting",scene=index,completed_scenes=len(rows)))
            submission = dict(prompt=prompt,client_id=client_id or uuid.uuid4().hex)
            if (root/"editor-workflow.json").is_file():
                submission["extra_data"] = {"extra_pnginfo":{"workflow":load(root/"editor-workflow.json")}}
            job = rpc(base,"/prompt",submission)["prompt_id"]
            atomic_json(status,dict(state="rendering",scene=index,prompt_id=job,completed_scenes=len(rows)))
            while True:
                time.sleep(3)
                item = rpc(base,"/history/"+job).get(job)
                if item is None:
                    queue = rpc(base,"/queue")
                    if any(j[1]==job for j in queue["queue_running"]+queue["queue_pending"]):
                        continue
                    # The job can finish between the history and queue snapshots.
                    item = rpc(base,"/history/"+job).get(job)
                    if item is None:
                        raise RuntimeError(f"Scene {index} was cancelled or its history was cleared")
                if item["status"]["status_str"] != "success":
                    if len(accepted(root,key,config["windows"])) == index:
                        break  # A post-checkpoint failure must not discard completed work.
                    pending = root/"review_pending.json"
                    if pending.exists() and load(pending)["scene"]==index:
                        atomic_json(status,dict(state="review_required",prompt_id=job,**load(pending)))
                        return
                    failure = execution_failure(item)
                    raise RuntimeError(f"Scene {index} failed. See ComfyUI history {job}")
                break
            rows = accepted(root,key,config["windows"])
            if len(rows) != index:
                raise RuntimeError("Child finished without its usable checkpoint")
        index = None
        job = None
        atomic_json(status,dict(state="assembling"))
        result = Export.finish(root,rows,config)
        result["sha256"] = digest(result["path"])
        quality_status = result["quality_status"]
        atomic_json(status,dict(state=completion_state(quality_status),quality_status=quality_status,
                                machine_verified=quality_status=="machine_accepted",
                                completed_scenes=len(rows),export=result))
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
        return {"required":{"inputs":("AAO_CONFIG",),"model":(continuous_model_choices(),),
                "duration":("FLOAT",{"default":4.0,"min":2.0,"max":400.0,"tooltip":"Total video duration across all scenes, in seconds."}),
                "fps":("INT",{"default":24,"min":1,"max":120}),
                "scenes":("INT",{"default":2,"min":1,"max":20}),
                "attempts":("INT",{"default":1,"min":1,"max":4}),
                "run_name":("STRING",{"default":"auto","tooltip":"auto = new reel each queue; auto:prefix = new named reel; exact run ID = resume"})},
                "optional":{"output_path":("STRING",{"forceInput":True,"lazy":True}),
                            "scene_execution":("BOOLEAN",{"forceInput":True}),
                            "resume_accepted_from":("STRING",{"default":"","tooltip":"Optional existing run name. Copy its verified accepted scenes with provenance when the inputs and timing match."}),
                            "motion_profile":([BASELINE,*GUIDED_PROFILES],{"default":BASELINE})},
                "hidden":{"prompt":"PROMPT","unique_id":"UNIQUE_ID","extra_pnginfo":"EXTRA_PNGINFO"}}

    def check_lazy_status(self, scene_execution=False, output_path=None, **kwargs):
        return ["output_path"] if scene_execution and output_path is None else []

    def execute(self, inputs, model, duration, fps, scenes, attempts, run_name,
                output_path=None, scene_execution=False, prompt=None, unique_id=None, extra_pnginfo=None,
                resume_accepted_from="", motion_profile=BASELINE):
        if scene_execution:
            if not output_path:
                raise ValueError("Missing scene checkpoint")
            return {"ui":{"text":[output_path]},"result":(output_path,)}
        auto_model = None
        if is_auto_model(model):
            import folder_paths
            auto_model = resolve_auto_model(model, folder_paths)
            if motion_profile != BASELINE:
                raise ValueError("Automatic LTX routing supports prompt_only motion")
            model = auto_model["clock_model"]
        elif model not in ROUTED_MODELS:
            raise ValueError("Select a supported LTX model in AAOContinuous")
        import av
        import folder_paths
        from server import PromptServer
        if not inputs["seeds"]:
            raise ValueError("Supply at least one seed")
        if motion_profile not in (BASELINE,*GUIDED_PROFILES):
            raise ValueError("Unknown motion profile")
        if motion_profile in GUIDED_PROFILES:
            if model != LTX or attempts != 1:
                raise ValueError("Automatic IC-LoRA guides require LTX 2.3 and exactly one attempt")
            if prompt and "output_path" in prompt[unique_id]["inputs"]:
                raise ValueError("Use the dedicated LTX 2.3 automatic guide API, not a custom canvas")
        if auto_model is None:
            preflight_model_files(model, folder_paths)
        # GTRG_FOLDER_SEEDS_V14: one independent scene per supplied image.
        multi_seed = len(inputs["seeds"]) > 1
        if multi_seed:
            if len(inputs["seeds"]) > 20:
                raise ValueError("Version 1.4 supports at most 20 scenes per reel; split the folder into runs, no images were silently omitted")
            if scenes < 1:
                raise ValueError("Scene count must be positive")
            seconds_per_scene = duration / scenes
            scenes = len(inputs["seeds"])
            duration = seconds_per_scene * scenes
            print(f"[GTRG] Folder/list mode: {scenes} seeds, {seconds_per_scene:g}s each, {duration:g}s total", flush=True)
        root = reserve_run_root(Path(folder_paths.get_output_directory()).resolve()/"ASMO_1_4", run_name)
        run_name = root.name
        print(f"[GTRG] Run directory: {root}", flush=True)
        with av.open(inputs["audio"]) as container:
            if not container.streams.audio:
                raise ValueError("Original soundtrack has no audio stream")
            rate = container.streams.audio[0].codec_context.sample_rate
        windows = request_clock(model,duration,scenes,fps,rate,overlap=0 if multi_seed else 1)
        validate_audio_length(inputs["audio"], rate, windows[-1]["audio_end"])
        from PIL import Image
        for seed in inputs["seeds"]:
            with Image.open(seed) as image:
                image.verify()
        files = [inputs["audio"],*inputs["seeds"]]+([inputs["lyrics"]] if inputs["lyrics"] else [])
        files += [str(Path(p).with_suffix(".asmo.json")) for p in inputs["seeds"] if Path(p).with_suffix(".asmo.json").is_file()]
        config = dict(version="1.4", strategy="one_seed_per_scene" if multi_seed else "last_frame_auto",model=model,inputs=inputs,
                      input_hashes={p:digest(p) for p in files},fps=fps,rate=rate,attempts=attempts,
                      windows=windows,adapter_hashes={p.name:digest(p) for p in
                      [*HERE.glob("*.py"),HERE/"native_recipe.json",HERE.parent/"asmo_loop.py",
                       HERE.parent/"nodes.py",HERE.parent/"pipeline_worker.py"]})
        if auto_model is not None:
            config["auto_model"] = auto_model
        config["motion_profile"] = motion_profile
        if motion_profile == SEMANTIC and any(w["count"] > 4*fps for w in windows):
            raise ValueError("Semantic pilot supports at most four seconds per scene")
        verify_inputs(config)
        if motion_profile in GUIDED_PROFILES:
            guided_capture_preflight(config,root)
            config["motion_reference_downscale_factor"] = guided_model_preflight()
        source = Path(inputs["repo"])/"src"/"audio_analyze"
        if not source.is_dir():
            raise ValueError("Audio Analyze source directory is missing")
        config["repository_modules"] = {str(p.relative_to(source)):digest(p) for p in source.rglob("*.py")}
        if auto_model is None and prompt and "output_path" in prompt[unique_id]["inputs"]:
            config["canvas"] = capture_selected_canvas(prompt, unique_id, model)
            config["canvas"][unique_id]["inputs"]["run_name"] = run_name
            from comfy_execution.graph import DynamicPrompt
            from ..asmo_loop import capture_recipe
            canvas = config["canvas"]
            prepare_ic_lora_canvas(canvas, folder_paths)
            gate = next(ident for ident, node in canvas.items()
                        if node["class_type"] == "AAOASMOMotionLoop")
            capture_recipe(DynamicPrompt(canvas), gate, inputs)

        if auto_model is None and model in (*FAST_MODELS, *ALTERNATE_AV_MODELS) and "canvas" not in config:
            raise ValueError("Open the full Version 1.4 FAST production workflow")
        if auto_model is not None:
            child = compile_auto_scene(config, root, 1)
            import nodes
            missing = sorted({n["class_type"] for n in child.values()} - set(nodes.NODE_CLASS_MAPPINGS))
            if missing:
                raise ValueError("Missing ComfyUI nodes for selected LTX model: " + ", ".join(missing))
        if model in FAST_MODELS and auto_model is None:
            config["render_size"] = fast_render_size(config["canvas"])
            orch = HERE.parent.parent/"ComfyUI_AudioAnalyze_Orchestration"
            config["orchestration_hashes"] = {p.name:digest(p) for p in orch.glob("*.py")}
        key = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
        with LOCK:
            if root in ACTIVE:
                raise RuntimeError("This run is already active")
            manifest = root/"manifest.json"
            if manifest.exists() and load(manifest)["key"] != key:
                raise ValueError("Resume configuration changed. Choose another run name.")
            atomic_json(manifest,dict(key=key,config=config))
            if resume_accepted_from:
                from .operator_review import recover_approved
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}",resume_accepted_from) or resume_accepted_from==run_name:
                    raise ValueError("Choose a different source run name for recovery")
                recover_approved(run_root(root.parent/resume_accepted_from),root,config,key)
            if extra_pnginfo and extra_pnginfo.get("workflow"):
                atomic_json(root/"editor-workflow.json",extra_pnginfo["workflow"])
            ACTIVE.add(root)
        base = f"http://127.0.0.1:{PromptServer.instance.port}"
        threading.Thread(target=coordinate,args=(root,config,key,base,PromptServer.instance.client_id),daemon=True).start()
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
        return self.build(*self.resolve(directory,index))

    @staticmethod
    def resolve(directory,index):
        root = run_root(directory)
        manifest = load(root/"manifest.json")
        c = manifest["config"]
        rows = accepted(root,manifest["key"],c["windows"])
        if index != len(rows)+1:
            raise ValueError("Scene order changed")
        w = c["windows"][index-1]
        inputs = c["inputs"].copy()
        if any(digest(p)!=v for p,v in c["input_hashes"].items()):
            raise ValueError("Original inputs changed during run")
        if c["strategy"] == "one_seed_per_scene":
            inputs["seeds"] = [c["inputs"]["seeds"][index-1]]
            inputs.pop("continuation_identity", None)
        elif rows:
            inputs["seeds"] = [str(root/f"scene_{index-1:03}"/"anchor.png")]
            inputs["continuation_identity"] = c["inputs"]["seeds"][0]
        return directory,index,c,w,inputs,rows

    @staticmethod
    def build(directory,index,c,w,inputs,rows):
        from ..nodes import planner_core
        core = planner_core()
        started = time.time()
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        options = dict(provider="ollama",ollama_model="gemma3:4b",aspect_ratio="9:16",
                       scene_seconds=w["count"]/c["fps"],start_seconds=w["start"]/c["fps"],continuous_grid=True)
        if c.get("render_size"):
            options["render_size"] = c["render_size"]
        plan = core.run_worker(inputs, **options)
        scene = core.select_scene(plan,1)
        for field,frame in (("start",w["start"]),("end",w["end"])):
            if abs(scene["scene"][field]-frame/c["fps"]) > 0.00051:
                raise ValueError("Semantic plan does not cover requested master interval")
        plan["phase4"] = dict(window=w,rate=c["rate"],fps=c["fps"],started=started,root=directory,
                              identity=c["inputs"]["seeds"][index-1 if c["strategy"] == "one_seed_per_scene" else 0],model=c["model"],
                              history=[dict(index=r["window"]["index"],prompt=r["review"]["positive_sent_to_ltx"],
                                            observation=r["review"].get("gemma_review")) for r in rows] if c["strategy"] != "one_seed_per_scene" else [])
        plan["phase4"]["motion_profile"] = c.get("motion_profile",BASELINE)
        if c.get("motion_profile",BASELINE) in GUIDED_PROFILES:
            plan["phase4"]["motion_cues"] = cue_times(scene)
        if c.get("render_size"):
            plan["phase4"]["render_size"] = c["render_size"]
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
        verify_inputs(manifest["config"])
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


class Window:
    CATEGORY = Plan.CATEGORY
    FUNCTION = "execute"
    RETURN_TYPES = ("AAO_WINDOW","INT","INT")
    RETURN_NAMES = ("scene_window","master_fps","attempt_limit")
    DESCRIPTION = "Read the master timeline and verified checkpoints. Multiple seeds use one original image per scene; one seed uses the previous usable checkpoint frame thereafter."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"inputs":("AAO_CONFIG",)}, "optional":{
            "run_directory":("STRING",{"forceInput":True}), "scene_index":("INT",{"forceInput":True})}}

    def execute(self,inputs,run_directory=None,scene_index=None):
        ticket = Plan.resolve(run_directory,scene_index)
        config = ticket[2]
        if json.dumps(inputs,sort_keys=True) != json.dumps(config["inputs"],sort_keys=True):
            raise ValueError("Canvas inputs differ from the master timeline")
        return {"ui":{"text":[json.dumps(dict(window=ticket[3],seed=ticket[4]["seeds"][0],
                                              original_identity=config["inputs"]["seeds"][scene_index-1 if config["strategy"] == "one_seed_per_scene" else 0]),indent=2)]},
                "result":(ticket,config["fps"],config["attempts"])}


class ScenePlan:
    CATEGORY = Plan.CATEGORY
    FUNCTION = "execute"
    RETURN_TYPES = Plan.RETURN_TYPES
    DESCRIPTION = "Runs the existing audio analysis, onset and beat detection, seed analysis, optional lyric timing and local Gemma semantic planner for this window."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"window":("AAO_WINDOW",)}}

    def execute(self,window):
        result = Plan.build(*window)
        scene = result[0]["plan"]["results"][0]
        fields = ("scene","seed_image_analysis","audio_timing","tap_sync","gemma_final_prompt_synthesis")
        evidence = {k:scene[k] for k in fields if k in scene}
        evidence["source_plan"] = result[0]["plan_path"]
        evidence["lyrics"] = window[4].get("lyrics")
        return {"ui":{"text":[json.dumps(evidence,indent=2,ensure_ascii=False)]},"result":result}


class Checkpoint:
    CATEGORY = Plan.CATEGORY
    FUNCTION = "execute"
    RETURN_TYPES = ("AAO_CHECKPOINT",)
    DESCRIPTION = "Persist reviewed trimmed frames with their quality class and save the exact final frame as the next seed."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",),"context":("AAO_RENDER_CONTEXT",),
                            "timing":("STRING",),"window":("AAO_WINDOW",)}}

    def execute(self,images,context,timing,window):
        directory,index = window[:2]
        Save().execute(images,context,timing,directory,index)
        return ((directory,index),)


class Export:
    CATEGORY = Plan.CATEGORY
    FUNCTION = "execute"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("output_path",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"checkpoint":("AAO_CHECKPOINT",)}}

    @staticmethod
    def finish(root,rows,config):
        receipt = root/"export.json"
        signature = [r["hashes"]["scene.mkv"] for r in rows]
        verify_inputs(config)
        if receipt.exists():
            old = load(receipt)
            target = Path(old["result"].get("path",root/"continuous.mp4"))
            expected = [r["window"]["index"] for r in rows if checkpoint_quality(r["review"]) != "machine_accepted"]
            if (old["sources"]==signature and old["result"].get("draft_scenes")==expected
                    and target.parent == root and target.is_file() and digest(target)==old["result"]["sha256"]):
                return old["result"]
        result = assemble(root,rows,config)
        result["sha256"] = digest(result["path"])
        atomic_json(receipt,dict(sources=signature,result=result))
        return result

    def execute(self,checkpoint):
        directory,index = checkpoint
        root = run_root(directory)
        manifest = load(root/"manifest.json")
        config = manifest["config"]
        if index != len(config["windows"]):
            return (str(root/f"scene_{index:03}"/"accepted.json"),)
        rows = accepted(root,manifest["key"],config["windows"])
        return (self.finish(root,rows,config)["path"],)


def prepare_ic_lora_canvas(canvas, folder_paths):
    """Align the connected IC-LoRA child before submission; never edit the export size.

    The seed/track canvas and the video latent must share a 32*reference_factor
    pixel grid. Read the selected LoRA header, not its (possibly stale) widget.
    """
    guides = [n for n in canvas.values() if n["class_type"] == "LTXAddVideoICLoRAGuide"]
    if not guides:
        return
    if len(guides) != 1:
        raise ValueError("Expected one connected IC-LoRA guide")

    def linked(args, port, kind, slot=0):
        link = args.get(port)
        if (not isinstance(link, list) or len(link) != 2 or link[1] != slot
                or canvas.get(link[0], {}).get("class_type") != kind):
            raise ValueError(f"IC-LoRA preflight: expected {kind} at {port}")
        return canvas[link[0]]["inputs"]

    def dimensions(args):
        size = (args.get("width"), args.get("height"))
        if any(type(v) is not int or v <= 0 for v in size):
            raise ValueError("IC-LoRA preflight requires fixed positive dimensions")
        return size

    guide = guides[0]["inputs"]
    lora = linked(guide, "latent_downscale_factor", "LTXICLoRALoaderModelOnly", 1)
    path = folder_paths.get_full_path("loras", lora["lora_name"])
    if not path:
        raise ValueError("IC-LoRA preflight: selected motion-control LoRA is missing")
    factor = reference_downscale(path)
    grid = 32 * int(factor)
    image_latent = linked(guide, "latent", "LTXVImgToVideoInplace")
    latent = linked(image_latent, "latent", "EmptyLTXVLatentVideo")
    preprocess = linked(image_latent, "image", "LTXVPreprocess")
    seed = linked(preprocess, "image", "ImageScale")
    draw = linked(guide, "image", "LTXVDrawTracks")
    tracks_link = draw.get("tracks")
    tracks_node = canvas.get(tracks_link[0], {}) if isinstance(tracks_link, list) and len(tracks_link) == 2 else {}
    track_kind = tracks_node.get("class_type")
    if track_kind == "ASMOAutomaticTrajectoryV1":
        tracks = linked(draw, "tracks", track_kind)
        if linked(tracks, "image", "ImageScale") is not seed:
            raise ValueError("IC-LoRA preflight: ASMO seed canvas differs from render seed")
    elif track_kind == "AAOBeatTracks":
        tracks = linked(draw, "tracks", track_kind)
    else:
        raise ValueError("IC-LoRA preflight: unsupported track source")

    # Require the existing decoded-image output scaler before changing render
    # dimensions. Its dimensions, crop, and downstream links remain untouched.
    gates = [n["inputs"] for n in canvas.values() if n["class_type"] == "AAOASMOMotionLoop"]
    if len(gates) != 1:
        raise ValueError("IC-LoRA preflight: expected one ASMO gate")
    output = linked(gates[0], "images", "ImageScale")
    linked(output, "image", "VAEDecodeTiled")
    if output is seed:
        raise ValueError("IC-LoRA preflight: seed and output scalers must differ")
    dimensions(output)
    sizes = [dimensions(latent), dimensions(seed), dimensions(draw)]
    if track_kind == "AAOBeatTracks":
        sizes.append(dimensions(tracks))
    # Preserve requested internal detail and round up only as needed. A larger
    # requested seed/guide canvas is not silently reduced to the output size.
    width, height = tuple(((max(axis) + grid - 1) // grid) * grid for axis in zip(*sizes))
    if track_kind == "AAOBeatTracks" and (width, height) != (320, 576):
        raise ValueError("IC-LoRA preflight: dedicated beat tracks require 320x576")
    for args in (latent, seed, draw):
        args.update(width=width, height=height)
    if track_kind == "AAOBeatTracks":
        tracks.update(width=width, height=height)


def fast_render_size(canvas):
    """Use the actual fixed canvas dimensions for every image analysis and render."""
    latent, = [n["inputs"] for n in canvas.values() if n["class_type"] == "EmptyLTXVLatentVideo"]
    width,height = latent["width"],latent["height"]
    if (type(width) is not int or type(height) is not int or min(width,height)<32 or
            width%32 or height%32 or width*16 != height*9):
        raise ValueError("FAST needs fixed 9:16 dimensions divisible by 32")
    for node in canvas.values():
        if node["class_type"] == "ImageScale":
            args = node["inputs"]
            if (args.get("width"),args.get("height")) != (width,height):
                raise ValueError("ImageScale dimensions must match the master video latent")
    return [width,height]


def compile_alternate_av(prompt, controller, model):
    """Compile a prompt-only joint A/V child, retaining timing and export nodes."""
    if model not in ALTERNATE_AV_MODELS:
        raise ValueError("Unknown alternate A/V profile")
    graph = copy.deepcopy(prompt)
    if graph[controller]["inputs"].get("motion_profile", BASELINE) != BASELINE:
        raise ValueError("Alternate A/V model selection requires prompt_only")
    connected = {}
    def visit(ident):
        if ident in connected:
            return
        node = graph[ident]
        connected[ident] = node
        for value in node["inputs"].values():
            if isinstance(value,list):
                visit(value[0])
    visit(controller)
    def one(kind):
        ids = [i for i,n in connected.items() if n["class_type"]==kind]
        if len(ids)!=1:
            raise ValueError(f"Expected one connected {kind} for alternate A/V profile")
        return ids[0]
    def args(kind):
        return connected[one(kind)]["inputs"]
    # Already compiled child: validate without re-compiling.
    if model == LTX25 and any(n["class_type"]=="UnetLoaderGGUF" for n in connected.values()):
        return graph
    ckpt,enc,audio = (one(k) for k in ("CheckpointLoaderSimple","LTXAVTextEncoderLoader","LTXVAudioVAELoader"))
    for ident in (ckpt,enc,audio):
        if connected[ident]["inputs"].get("ckpt_name") not in (LTX,LTX_DISTILLED,LTX2):
            raise ValueError("Select a compatible LTX A/V production canvas")
    cond = one("LTXVConditioning")
    latent = one("LTXVImgToVideoInplace")
    concat = one("LTXVConcatAVLatent")
    separated = one("LTXVSeparateAVLatent")
    # Both alternate checkpoints are already distilled, and prompt_only
    # must not execute the old motion guide/IC-LoRA branch.
    args("CFGGuider").update(model=[ckpt,0],positive=[cond,0],negative=[cond,1],cfg=1.0)
    args("LTXVConcatAVLatent")["video_latent"]=[latent,0]
    args("SamplerCustomAdvanced")["latent_image"]=[concat,0]
    args("VAEDecodeTiled")["samples"]=[separated,0]
    if model in (LTX_DISTILLED, LTX2):
        for ident in (ckpt,enc,audio):
            connected[ident]["inputs"]["ckpt_name"]=model
        if model == LTX2:
            connected[enc]["inputs"]["text_encoder"] = LTX2_ENCODER
        return graph
    graph[ckpt]={"class_type":"UnetLoaderGGUF","inputs":{"unet_name":LTX25_UNET}}
    graph[enc]={"class_type":"CLIPLoaderGGUF","inputs":{"clip_name":LTX25_CLIP,"type":"ltxv"}}
    graph[audio]={"class_type":"VAELoader","inputs":{"vae_name":LTX25_AUDIO_VAE}}
    # Reuse the old distillation LoRA node ID if present; otherwise allocate
    # a unique unused ID. All original editor nodes remain untouched.
    old=[i for i,n in connected.items() if n["class_type"]=="LoraLoaderModelOnly"]
    vae=old[0] if len(old)==1 else str(max([int(i) for i in graph if i.isdigit()]+[0])+1)
    graph[vae]={"class_type":"VAELoader","inputs":{"vae_name":LTX25_VIDEO_VAE}}
    args("LTXVImgToVideoInplace")["vae"]=[vae,0]
    args("VAEDecodeTiled")["vae"]=[vae,0]
    args("KSamplerSelect")["sampler_name"]="euler_ancestral"
    return graph


def verify_alternate_av_canvas(canvas, model):
    """Reject stale 22B-only guides and mismatched model/encoder/VAE connections."""
    kinds={n["class_type"] for n in canvas.values()}
    forbidden={"LoraLoaderModelOnly","LTXICLoRALoaderModelOnly","LTXAddVideoICLoRAGuide",
               "LTXVCropGuides","ASMOAutomaticTrajectoryV1","LTXVDrawTracks"}
    if kinds & forbidden:
        raise ValueError("Prompt-only alternate A/V cannot use 2.3 guide or distillation LoRAs")
    def one(kind):
        ids=[i for i,n in canvas.items() if n["class_type"]==kind]
        if len(ids)!=1:
            raise ValueError(f"Expected one {kind} in alternate A/V child")
        return ids[0]
    def require(target,port,source,slot=0):
        if canvas[one(target)]["inputs"].get(port)!=[one(source),slot]:
            raise ValueError(f"Alternate A/V connection mismatch: {target}.{port}")
    for target,port,source,slot in (
        ("CFGGuider","positive","LTXVConditioning",0),("CFGGuider","negative","LTXVConditioning",1),
        ("LTXVImgToVideoInplace","latent","EmptyLTXVLatentVideo",0),
        ("LTXVImgToVideoInplace","image","LTXVPreprocess",0),
        ("LTXVConcatAVLatent","video_latent","LTXVImgToVideoInplace",0),
        ("LTXVConcatAVLatent","audio_latent","LTXVEmptyLatentAudio",0),
        ("LTXVEmptyLatentAudio","frames_number","AAOSceneRenderInputs",3),
        ("LTXVEmptyLatentAudio","frame_rate","AAOSceneRenderInputs",4),
        ("SamplerCustomAdvanced","latent_image","LTXVConcatAVLatent",0),
        ("LTXVSeparateAVLatent","av_latent","SamplerCustomAdvanced",0),
        ("VAEDecodeTiled","samples","LTXVSeparateAVLatent",0)):
        require(target,port,source,slot)
    if model in (LTX_DISTILLED, LTX2):
        require("CFGGuider","model","CheckpointLoaderSimple")
        require("LTXVImgToVideoInplace","vae","CheckpointLoaderSimple",2)
        require("VAEDecodeTiled","vae","CheckpointLoaderSimple",2)
        require("LTXVEmptyLatentAudio","audio_vae","LTXVAudioVAELoader")
        encoder=one("LTXAVTextEncoderLoader")
        for kind in ("CheckpointLoaderSimple","LTXAVTextEncoderLoader","LTXVAudioVAELoader"):
            if canvas[one(kind)]["inputs"].get("ckpt_name")!=model:
                raise ValueError("Alternate FP8 checkpoint mismatch")
        if model == LTX2 and canvas[encoder]["inputs"].get("text_encoder") != LTX2_ENCODER:
            raise ValueError("Wrong LTX-2 text encoder")
    else:
        require("CFGGuider","model","UnetLoaderGGUF")
        if canvas[one("UnetLoaderGGUF")]["inputs"]["unet_name"].replace(chr(92),"/")!=LTX25_UNET.replace(chr(92),"/"):
            raise ValueError("Wrong LTX 2.5 UNET")
        encoder=one("CLIPLoaderGGUF")
        if canvas[encoder]["inputs"]!={"clip_name":LTX25_CLIP,"type":"ltxv"}:
            raise ValueError("Wrong LTX 2.5 text encoder")
        vaes={n["inputs"]["vae_name"]:i for i,n in canvas.items() if n["class_type"]=="VAELoader"}
        if set(vaes)!={LTX25_VIDEO_VAE,LTX25_AUDIO_VAE}:
            raise ValueError("Wrong LTX 2.5 VAE pair")
        for target,port,name in (("LTXVImgToVideoInplace","vae",LTX25_VIDEO_VAE),
                                 ("VAEDecodeTiled","vae",LTX25_VIDEO_VAE),
                                 ("LTXVEmptyLatentAudio","audio_vae",LTX25_AUDIO_VAE)):
            if canvas[one(target)]["inputs"].get(port)!=[vaes[name],0]:
                raise ValueError("Wrong LTX 2.5 VAE connection")
    text_nodes=[n for n in canvas.values() if n["class_type"]=="CLIPTextEncode"]
    if len(text_nodes)!=2 or any(n["inputs"].get("clip")!=[encoder,0] for n in text_nodes):
        raise ValueError("Alternate A/V text encoder connection mismatch")
    # The decoder still must feed the actual checkpoint/export chain.
    for kind,port,origin in (("AAOASMOMotionLoop","images","VAEDecodeTiled"),
                             ("LTXVPreprocess","image","AAOSceneRenderInputs")):
        link=canvas[one(kind)]["inputs"][port]
        if canvas[link[0]]["class_type"]=="ImageScale" and link[1]==0:
            link=canvas[link[0]]["inputs"]["image"]
        if link!=[one(origin),0]:
            raise ValueError("Alternate A/V image route disconnected")


def capture_selected_canvas(prompt, controller, model):
    """Compile the chosen renderer from the existing production canvas.

    The editor is never mutated. Only the child prompt is rewritten; the model
    and compiled graph are both included in the existing resume fingerprint.
    """
    candidate = copy.deepcopy(prompt)
    control = candidate[controller]["inputs"]
    if control.get("model") != model:
        raise ValueError("Controller and selected checkpoint disagree")
    # The outer readiness gate runs in the parent; the child consumes its
    # verified source inputs directly, just as the recovered production adapter.
    source = control.get("inputs")
    if isinstance(source, list) and candidate[source[0]]["class_type"] == "GTRGDependencyGate":
        gate = candidate[source[0]]["inputs"]
        link = gate.get("inputs")
        if (source[1] != 0 or set(gate) != {"inputs"} or not isinstance(link, list)
                or link[1] != 0 or candidate[link[0]]["class_type"] != "AAOInputs"):
            raise ValueError("Readiness gate is not connected to the original inputs")
        for ident, node in candidate.items():
            if ident == controller:
                continue
            if any(isinstance(value,list) and value[0]==source[0]
                   for value in node["inputs"].values()):
                raise ValueError("Readiness gate has an unexpected child connection")
        windows = [n for n in candidate.values() if n.get("class_type") == "AAOSceneWindow"]
        if len(windows) != 1 or windows[0]["inputs"].get("inputs") != link:
            raise ValueError("Readiness gate and scene window must use the same source config")
        control["inputs"] = link
    if model in ALTERNATE_AV_MODELS:
        return capture_canvas(compile_alternate_av(candidate, controller, model), controller, model)
    if model not in FAST_MODELS:
        return capture_canvas(candidate, controller, model)
    # Traverse only the active child ancestry, not unrelated or disabled nodes.
    reachable = {}
    def visit(ident):
        if ident in reachable:
            return
        node = candidate[ident]
        reachable[ident] = node
        for value in node["inputs"].values():
            if isinstance(value, list):
                visit(value[0])
    visit(controller)
    def one(kind):
        ids = [i for i, n in reachable.items() if n["class_type"] == kind]
        if len(ids) != 1:
            raise ValueError(f"Expected one connected {kind} for model selection")
        return ids[0]
    def args(kind):
        return reachable[one(kind)]["inputs"]
    if not any(n["class_type"] == "LTXAVTextEncoderLoader" for n in reachable.values()):
        return capture_canvas(candidate, controller, model)
    # Replace the joint A/V branch by a video-only LTXV 2B branch.
    # Keep controller, audio timing, checkpoints, prompt, ASMO gate and export.
    ckpt = one("CheckpointLoaderSimple")
    if reachable[ckpt]["inputs"]["ckpt_name"] not in (LTX, LTX2, *FAST_MODELS):
        raise ValueError("Unrecognized source checkpoint")
    reachable[ckpt]["inputs"]["ckpt_name"] = model
    enc = one("LTXAVTextEncoderLoader")
    for kind in ("LTXAVTextEncoderLoader", "LTXVAudioVAELoader"):
        if args(kind).get("ckpt_name") not in (LTX, LTX2, *FAST_MODELS):
            raise ValueError("Unrecognized joint A/V loader checkpoint")
    candidate[enc] = {"class_type":"CLIPLoader", "inputs":{
        "clip_name":FAST_ENCODER, "type":"ltxv"}}
    texts = [n["inputs"] for n in reachable.values() if n["class_type"] == "CLIPTextEncode"]
    if len(texts) != 2:
        raise ValueError("Expected positive and negative text encoders")
    for inputs in texts:
        inputs["clip"] = [enc, 0]
    latent = one("LTXVImgToVideoInplace")
    cond = one("LTXVConditioning")
    args("CFGGuider").update(model=[ckpt,0], positive=[cond,0], negative=[cond,1],
                             cfg=1.0 if model == FAST else 3.0)
    sampler = one("SamplerCustomAdvanced")
    schedule = one("ManualSigmas")
    candidate[schedule] = {"class_type":"LTXVScheduler", "inputs": {
        "steps":8 if model == FAST else 20, "max_shift":2.05, "base_shift":0.95,
        "stretch":True, "terminal":0.1, "latent":[latent,0]}}
    args("SamplerCustomAdvanced").update(latent_image=[latent,0], sigmas=[schedule,0])
    args("VAEDecodeTiled").update(samples=[sampler,0], vae=[ckpt,2])
    args("LTXVImgToVideoInplace").update(vae=[ckpt,2])
    dims = args("EmptyLTXVLatentVideo")
    width,height = dims["width"],dims["height"]
    # The restored 22B canvas has 320x576 internal and 288x512 output.
    # Use its explicit portrait output dimensions for the video-only route.
    if (type(width) is not int or type(height) is not int or
            width % 32 or height % 32 or width * 16 != height * 9):
        scales = [n["inputs"] for n in reachable.values() if n["class_type"] == "ImageScale"
                  and n["inputs"].get("image") == [one("VAEDecodeTiled"),0]]
        if len(scales) != 1:
            raise ValueError("Select fixed 9:16 render dimensions divisible by 32")
        width,height = scales[0]["width"],scales[0]["height"]
    dims.update(width=width,height=height)
    for node in reachable.values():
        if node["class_type"] == "ImageScale":
            node["inputs"].update(width=width,height=height)
    return capture_canvas(candidate, controller, model)


def capture_canvas(prompt, controller, model):
    """Capture the connected production graph, preserving IDs for Comfy execution highlights."""
    allowed = {n["class_type"] for n in load(HERE/"native_recipe.json").values()}
    allowed.update({"AAOInputs","AAOSceneWindow","AAOWindowPlan","AAOValidatePlan",
                    "AAOSceneRenderInputs","AAOASMOMotionLoop","AAOFinishScene",
                    "AAOCheckpointAccepted","AAOExportContinuous","AAOContinuous"})
    allowed.update({"ImageScale", "ASMOAutomaticTrajectoryV1", "LTXVDrawTracks",
                    "LTXICLoRALoaderModelOnly", "LTXAddVideoICLoRAGuide", "LTXVCropGuides"})
    allowed.update({"CLIPLoader", "LTXVScheduler","ManualSigmas","LTXVAddGuide","LTXVCropGuides","ASMODynamicRGBGuide"})
    if model == LTX25:
        allowed.update({"UnetLoaderGGUF","CLIPLoaderGGUF","VAELoader"})
    captured = {}
    def visit(ident,active):
        if ident in active:
            raise ValueError("Cycle in scene graph")
        if ident in captured:
            return
        node = prompt[ident]
        kind,inputs = node["class_type"],node["inputs"]
        if kind not in allowed:
            raise ValueError(f"Unsupported node in the native render path: {kind}")
        if "ckpt_name" in inputs and inputs["ckpt_name"] != model:
            raise ValueError("All native loaders must use the selected model")
        for val in inputs.values():
            if isinstance(val,list):
                visit(val[0],active|{ident})
        captured[ident] = dict(class_type=kind,inputs=copy.deepcopy(inputs))
    visit(controller,set())
    def one(kind):
        ids = [k for k,n in captured.items() if n["class_type"]==kind]
        if len(ids)!=1:
            raise ValueError(f"Expected one connected {kind}")
        return ids[0]
    def require(target,port,source,slot):
        if captured[one(target)]["inputs"].get(port)!=[one(source),slot]:
            raise ValueError(f"Required connection: {source} to {target}.{port}")
    for target,port,source,slot in (
        ("AAOContinuous","output_path","AAOExportContinuous",0),
        ("AAOExportContinuous","checkpoint","AAOCheckpointAccepted",0),
        ("AAOCheckpointAccepted","images","AAOFinishScene",0),
        ("AAOCheckpointAccepted","timing","AAOFinishScene",3),
        ("AAOCheckpointAccepted","context","AAOASMOMotionLoop",1),
        ("AAOFinishScene","images","AAOASMOMotionLoop",0),
        ("AAOFinishScene","render_context","AAOASMOMotionLoop",1),

        ("AAOASMOMotionLoop","max_attempts","AAOSceneWindow",2),
        ("AAOSceneRenderInputs","fps","AAOSceneWindow",1),
        ("EmptyLTXVLatentVideo","length","AAOSceneRenderInputs",3),
        ("LTXVConditioning","frame_rate","AAOSceneRenderInputs",4),

        ):
        require(target,port,source,slot)

    if model in ALTERNATE_AV_MODELS:
        verify_alternate_av_canvas(captured, model)
        return captured

    guided = model in FAST_MODELS and any(
        n["class_type"] == "ASMODynamicRGBGuide"
        for n in captured.values()
    )

    if guided:
        for target,port,source,slot in (
            ("AAOASMOMotionLoop","images","VAEDecodeTiled",0),
            ("AAOASMOMotionLoop","render_context","AAOSceneRenderInputs",7),
            ("AAOASMOMotionLoop","seed_image","AAOSceneRenderInputs",0),
            ("ASMODynamicRGBGuide","image","AAOSceneRenderInputs",0),
            ("ASMODynamicRGBGuide","render_context","AAOSceneRenderInputs",7),
            ("ASMODynamicRGBGuide","frames","AAOSceneRenderInputs",3),
            ("ASMODynamicRGBGuide","fps","AAOSceneRenderInputs",4),
            ("LTXVImgToVideoInplace","image","ASMODynamicRGBGuide",1),
            ("LTXVImgToVideoInplace","latent","EmptyLTXVLatentVideo",0),
            ("LTXVImgToVideoInplace","vae","CheckpointLoaderSimple",2),
            ("LTXVAddGuide","image","ASMODynamicRGBGuide",0),
            ("LTXVAddGuide","latent","LTXVImgToVideoInplace",0),
            ("LTXVAddGuide","positive","LTXVConditioning",0),
            ("LTXVAddGuide","negative","LTXVConditioning",1),
            ("LTXVAddGuide","vae","CheckpointLoaderSimple",2),
            ("CFGGuider","model","CheckpointLoaderSimple",0),
            ("CFGGuider","positive","LTXVAddGuide",0),
            ("CFGGuider","negative","LTXVAddGuide",1),
            ("SamplerCustomAdvanced","latent_image","LTXVAddGuide",2),
            ("SamplerCustomAdvanced","sigmas","ManualSigmas",0),
            ("LTXVCropGuides","positive","LTXVAddGuide",0),
            ("LTXVCropGuides","negative","LTXVAddGuide",1),
            ("VAEDecodeTiled","samples","LTXVCropGuides",2),
            ("VAEDecodeTiled","vae","CheckpointLoaderSimple",2)):
            require(target,port,source,slot)

        crop = captured[one("LTXVCropGuides")]["inputs"]["latent"]
        if crop[0] != one("SamplerCustomAdvanced"):
            raise ValueError("Guide crop is disconnected.")

        encoder = captured[one("CLIPLoader")]["inputs"]
        if encoder.get("clip_name") != FAST_ENCODER or encoder.get("type") != "ltxv":
            raise ValueError("Incorrect LTX 2B text encoder.")

        return captured

    require("LTXVImgToVideoInplace","image","LTXVPreprocess",0)

    if model in FAST_MODELS:
        forbidden = {"LTXAVTextEncoderLoader", "LTXVAudioVAELoader", "LTXVEmptyLatentAudio",
                     "LTXVConcatAVLatent", "LTXVSeparateAVLatent", "LoraLoaderModelOnly",
                     "LTXICLoRALoaderModelOnly", "LTXAddVideoICLoRAGuide", "LTXVCropGuides",
                     "ASMOAutomaticTrajectoryV1", "LTXVDrawTracks"}
        if any(n["class_type"] in forbidden for n in captured.values()):
            raise ValueError("FAST cannot use the LTX 2.3 joint A/V or IC-LoRA render path")
        if captured[one("CLIPLoader")]["inputs"].get("clip_name") != FAST_ENCODER or captured[one("CLIPLoader")]["inputs"].get("type") != "ltxv":
            raise ValueError("FAST requires the installed LTXV T5 XXL encoder")
        for target,port,source,slot in (
            ("CFGGuider","model","CheckpointLoaderSimple",0),
            ("CFGGuider","positive","LTXVConditioning",0),
            ("CFGGuider","negative","LTXVConditioning",1),
            ("LTXVImgToVideoInplace","latent","EmptyLTXVLatentVideo",0),
            ("LTXVImgToVideoInplace","vae","CheckpointLoaderSimple",2),
            ("LTXVScheduler","latent","LTXVImgToVideoInplace",0),
            ("SamplerCustomAdvanced","latent_image","LTXVImgToVideoInplace",0),
            ("SamplerCustomAdvanced","sigmas","LTXVScheduler",0),
            ("VAEDecodeTiled","samples","SamplerCustomAdvanced",0),
            ("VAEDecodeTiled","vae","CheckpointLoaderSimple",2)):
            require(target,port,source,slot)
        for node in captured.values():
            if node["class_type"] == "CLIPTextEncode" and node["inputs"].get("clip") != [one("CLIPLoader"),0]:
                raise ValueError("FAST text encoding must use the LTXV T5 encoder")
    else:
        require("LTXVEmptyLatentAudio","frames_number","AAOSceneRenderInputs",3)
        require("LTXVEmptyLatentAudio","frame_rate","AAOSceneRenderInputs",4)
    def require_image_source(target, source):
        connection = captured[one(target)]["inputs"]["images" if target == "AAOASMOMotionLoop" else "image"]
        if captured[connection[0]]["class_type"] == "ImageScale" and connection[1] == 0:
            connection = captured[connection[0]]["inputs"]["image"]
        if connection != [one(source), 0]:
            raise ValueError(f"Required image source: {source} to {target}")
    require_image_source("AAOASMOMotionLoop", "VAEDecodeTiled")
    require_image_source("LTXVPreprocess", "AAOSceneRenderInputs")
    return captured


NODES = {"AAOContinuous":Continuous,"AAOContinuationPlan":Plan,"AAOContinuationSave":Save,
         "AAOSceneWindow":Window,"AAOWindowPlan":ScenePlan,"AAOCheckpointAccepted":Checkpoint,
         "AAOExportContinuous":Export,"AAOBeatTracks":BeatTracks}
