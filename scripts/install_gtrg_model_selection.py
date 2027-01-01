"""Install model selection into the recognized recovered Windows adapter only.

No models, graphs, package dependencies, or other adapter files are changed.
Dry run by default; an explicit --apply requires the local server to be closed.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
FILES = ("continuation.py", "timeline.py")
RECOVERED = {
    "continuation.py": "98b087aac1390133848aacb696c459b96288a6d9c9c044852c04558de272e1df",
    "timeline.py": "484c1cb0a750e38411732db364ae4ef52b0d72ac3573476aba01bd597883724c",
}

def digest(data):
    return hashlib.sha256(data).hexdigest()

def function_source(source, name):
    nodes = [n for n in ast.parse(source).body
             if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(nodes) != 1:
        raise ValueError(f"Missing unique source function {name}")
    return ast.get_source_segment(source, nodes[0]) + "\n\n"

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected recovered adapter contract: {old}")
    return text.replace(old, new, 1)

def compile_previous_update(original, repo=ROOT):
    """Only an exact recognized workstation pair is eligible for modification."""
    if {name:digest(original[name]) for name in FILES} != RECOVERED:
        raise ValueError("Installed adapter differs from the audited recovered pair; no files changed")
    source = (repo/"comfy/phase4/continuation.py").read_text(encoding="utf-8")
    continuation = original["continuation.py"].decode("utf-8").replace("\r\n","\n")
    timeline = original["timeline.py"].decode("utf-8").replace("\r\n","\n")
    def edit(old,new):
        nonlocal continuation
        continuation=replace_once(continuation,old,new)
    edit("LTX, LTX25, FAST, FAST_ENCODER, request_clock",
         "LTX, LTX25, LTX_DISTILLED, LTX2, ALTERNATE_AV_MODELS, FAST, FAST_DEV, FAST_MODELS, FAST_ENCODER, ROUTED_MODELS, request_clock")
    edit("([LTX, FAST, LTX25],)", "([*ROUTED_MODELS],)")
    continuation = continuation.replace('config.get("model") == FAST', 'config.get("model") in FAST_MODELS')
    continuation = continuation.replace("model == FAST", "model in FAST_MODELS")
    edit("        # GTRG_FOLDER_SEEDS_V14:",
         "        if model not in ROUTED_MODELS:\n"
         "            raise ValueError(\"Select a supported LTX model in AAOContinuous\")\n"
         "        preflight_model_files(model, folder_paths)\n        # GTRG_FOLDER_SEEDS_V14:")
    edit('config["canvas"] = capture_canvas(prompt, unique_id, model)',
         'config["canvas"] = (capture_selected_canvas(prompt, unique_id, model)\n'
         '                                if model in FAST_MODELS or (model in ALTERNATE_AV_MODELS and motion_profile == BASELINE)\n'
         '                                else capture_canvas(prompt, unique_id, model))')
    edit('if config.get("model") == LTX25 and (profile not in GUIDED_PROFILES or config.get("attempts") != 1):',
         'if config.get("model") == LTX25 and profile != BASELINE and (profile not in GUIDED_PROFILES or config.get("attempts") != 1):')
    edit('            if profile != GUIDED:\n                raise ValueError("Connected LTX 2.5 requires the beat-accent guided profile")\n            verify_ltx25_canvas(config["canvas"])',
         '            if profile == BASELINE:\n                verify_alternate_av_canvas(config["canvas"], LTX25)\n            elif profile == GUIDED:\n                verify_ltx25_canvas(config["canvas"])\n            else:\n                raise ValueError("Unsupported connected LTX 2.5 motion profile")')
    edit('if config.get("model") in FAST_MODELS:\n        raise ValueError("FAST requires the connected Version 1.4 FAST production canvas")',
         'if config.get("model") in (*FAST_MODELS, LTX_DISTILLED) or (config.get("model") == LTX25 and profile == BASELINE):\n        raise ValueError("Selected model requires the connected production canvas")')
    edit('            if motion_profile not in GUIDED_PROFILES or attempts != 1:\n                raise ValueError("LTX 2.5 pilot requires an automatic guide and exactly one attempt")',
         '            if motion_profile != BASELINE and (motion_profile not in GUIDED_PROFILES or attempts != 1):\n                raise ValueError("LTX 2.5 guided mode requires exactly one attempt")')
    edit('and motion_profile != GUIDED:\n                raise ValueError("Connected LTX 2.5 requires the beat-accent guided profile")',
         'and motion_profile not in (BASELINE, GUIDED):\n                raise ValueError("Connected LTX 2.5 requires prompt_only or beat-accent guided profile")')
    edit('if model in FAST_MODELS and "canvas" not in config:',
         'if (model in (*FAST_MODELS,LTX_DISTILLED,LTX2) or (model == LTX25 and motion_profile == BASELINE)) and "canvas" not in config:')
    edit('    if model == LTX25:\n        verify_ltx25_canvas(captured)\n        return captured',
         '    if model in ALTERNATE_AV_MODELS:\n        if model == LTX25 and captured[controller]["inputs"].get("motion_profile") == GUIDED:\n            verify_ltx25_canvas(captured)\n        else:\n            verify_alternate_av_canvas(captured,model)\n        return captured')
    edit('            canvas = config["canvas"]\n            gate = next',
         '            canvas = config["canvas"]\n            prepare_ic_lora_canvas(canvas, folder_paths)\n            gate = next')
    helper = 'LTX2_ENCODER = "gemma_3_12B_it_fp4_mixed.safetensors"\n\n' + "".join(function_source(source,name) for name in (
        "preflight_model_files","prepare_ic_lora_canvas","compile_alternate_av","verify_alternate_av_canvas","capture_selected_canvas"))
    edit("def capture_canvas(prompt, controller, model):",helper+"def capture_canvas(prompt, controller, model):")
    timeline = replace_once(timeline, "from dataclasses import dataclass", "from dataclasses import dataclass, replace")
    timeline = replace_once(timeline, 'FAST_ENCODER =',
        'FAST_DEV = "ltxv-2b-0.9.6-dev-04-25.safetensors"\nFAST_MODELS = (FAST, FAST_DEV)\n'
        'LTX_DISTILLED = "ltx-2.3-22b-distilled-fp8.safetensors"\n'
        'LTX2 = "ltx-2-19b-distilled.safetensors"\n'
        'ALTERNATE_AV_MODELS = (LTX_DISTILLED, LTX2, LTX25)\n'
        'ROUTED_MODELS = (*FAST_MODELS, LTX2, LTX, LTX_DISTILLED, LTX25)\nFAST_ENCODER =')
    timeline = replace_once(timeline, "def nearest(value):",
        "PROFILES[FAST_DEV] = replace(PROFILES[FAST], checkpoint=FAST_DEV)\n"
        "PROFILES[LTX_DISTILLED] = replace(PROFILES[LTX], checkpoint=LTX_DISTILLED)\n"
        "PROFILES[LTX2] = replace(PROFILES[FAST], checkpoint=LTX2, audio_conditioning="
        "'empty joint audio latent; original soundtrack for export', audio_vae='native checkpoint')\n\n\ndef nearest(value):")
    changed = {"continuation.py":continuation, "timeline.py":timeline}
    for name,text in changed.items():
        compile(text,name,"exec")
    return {name:text.encode("utf-8") for name,text in changed.items()}



def compile_update(original, repo=ROOT):
    """Extend the audited routed adapter with local LTX component resolution."""
    previous = compile_previous_update(original, repo)
    continuation = previous["continuation.py"].decode("utf-8")
    timeline = previous["timeline.py"].decode("utf-8")
    source = (repo/"comfy/phase4/continuation.py").read_text(encoding="utf-8")
    timeline_source = (repo/"comfy/phase4/timeline.py").read_text(encoding="utf-8")
    marker = "# Local LTX model discovery and component resolution."
    if timeline_source.count(marker) != 1:
        raise ValueError("Missing local LTX model discovery source")
    timeline += "\n\n" + marker + timeline_source.split(marker, 1)[1]
    continuation = replace_once(continuation, "ROUTED_MODELS, request_clock",
        "ROUTED_MODELS, continuous_model_choices, is_auto_model, resolve_auto_model, request_clock")
    continuation = replace_once(continuation, "([*ROUTED_MODELS],)", "(continuous_model_choices(),)")
    continuation = replace_once(continuation,
        '        if model not in ROUTED_MODELS:\n            raise ValueError("Select a supported LTX model in AAOContinuous")\n        preflight_model_files(model, folder_paths)',
        '        auto_model = None\n'
        '        if is_auto_model(model):\n'
        '            auto_model = resolve_auto_model(model, folder_paths)\n'
        '            if motion_profile != BASELINE:\n'
        '                raise ValueError("Automatic LTX routing supports prompt_only motion")\n'
        '            model = auto_model["clock_model"]\n'
        '        elif model not in ROUTED_MODELS:\n'
        '            raise ValueError("Select a supported LTX model in AAOContinuous")\n'
        '        if auto_model is None:\n'
        '            preflight_model_files(model, folder_paths)')
    continuation = replace_once(continuation, '        config["motion_profile"] = motion_profile',
        '        if auto_model is not None:\n            config["auto_model"] = auto_model\n'
        '        config["motion_profile"] = motion_profile')
    continuation = replace_once(continuation,
        '        if prompt and "output_path" in prompt[unique_id]["inputs"]:',
        '        if auto_model is None and prompt and "output_path" in prompt[unique_id]["inputs"]:')
    # The legacy compiler may use a different spelling for the canvas guard.
    old_guard = 'if (model in (*FAST_MODELS,LTX_DISTILLED,LTX2) or (model == LTX25 and motion_profile == BASELINE)) and "canvas" not in config:'
    continuation = replace_once(continuation, old_guard, 'if auto_model is None and ' + old_guard[3:])
    continuation = replace_once(continuation,
        '        if model in FAST_MODELS:\n            config["render_size"]',
        '        if auto_model is None and model in FAST_MODELS:\n            config["render_size"]')
    continuation = replace_once(continuation, 'def graph(config, root, index):',
        'def graph(config, root, index):\n    if config.get("auto_model"):\n        return compile_auto_scene(config, root, index)')
    continuation = replace_once(continuation, 'def capture_canvas(prompt, controller, model):',
        function_source(source, "compile_auto_scene") + 'def capture_canvas(prompt, controller, model):')
    continuation = replace_once(continuation, '        key = hashlib.sha256',
        '        if auto_model is not None:\n'
        '            child = compile_auto_scene(config, root, 1)\n'
        '            import nodes\n'
        '            missing = sorted({n["class_type"] for n in child.values()} - set(nodes.NODE_CLASS_MAPPINGS))\n'
        '            if missing:\n'
        '                raise ValueError("Missing ComfyUI nodes for selected LTX model: " + ", ".join(missing))\n'
        '        key = hashlib.sha256')
    changed = {"continuation.py": continuation, "timeline.py": timeline}
    for name, value in changed.items():
        compile(value, name, "exec")
    return {name: value.encode("utf-8") for name, value in changed.items()}


def matches_previous_receipt(backup, installed):
    """Recognize an unchanged previous installation using its backup and receipt."""
    try:
        receipt = json.loads((backup/"receipt.json").read_text(encoding="utf-8"))
        before = {name:digest((backup/name).read_bytes()) for name in FILES}
        after = {name:digest(installed[name]) for name in FILES}
        return (receipt.get("status") == "installed" and receipt.get("before") == before
                and receipt.get("after") == after
                and b"def prepare_ic_lora_canvas(" in installed["continuation.py"]
                and b"ROUTED_MODELS" not in installed["continuation.py"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def install(portable, *, apply=False, repo=ROOT):
    comfy = Path(portable).resolve()/"ComfyUI"
    adapter = comfy/"custom_nodes/ComfyUI_AudioAnalyze_RenderBridge/phase4"
    if not (comfy/"main.py").is_file() or not adapter.is_dir():
        raise ValueError("Supply the existing ComfyUI portable directory")
    original = {name:(adapter/name).read_bytes() for name in FILES}
    # Recognize reruns by rebuilding the exact saved original and comparing bytes.
    backups = comfy/"user/gtrg_node_backups"
    previous_pair = {
        "continuation.py":"b0f176cc6accff85fc4947673b3d0cf80fc398a297401c0f608b345110274588",
        "timeline.py":"6a300e55a600eaaa6295d245ff9924970daf3f4655b68b5658fdb880f6ee50a6",
    }
    previous_017_pair = {
        "continuation.py":"ec07a98bc680fabe9e5f22f5a92e72249ae98c085bc87454882370afef45a2cc",
        "timeline.py":"84756a706ac5002e6c56aec7d41166f1f0855d0201daaf8929de93048365005b",
    }
    baseline = None
    previous_routed = False
    for backup in backups.glob("model-selection-*"):
        if not all((backup/name).is_file() for name in FILES):
            continue
        saved = {name:(backup/name).read_bytes() for name in FILES}
        if {name:digest(saved[name]) for name in FILES} == RECOVERED:
            baseline = saved
            current = compile_update(saved,repo)
            if original == current:
                return {"status":"already_installed","backup":str(backup)}
            prior = compile_previous_update(saved, repo)
            older = dict(prior)
            older["timeline.py"] = older["timeline.py"].replace(
                b"ROUTED_MODELS = (*FAST_MODELS, LTX2, LTX, LTX_DISTILLED, LTX25)",
                b"ROUTED_MODELS = (*FAST_MODELS, LTX2)")
            older["continuation.py"] = older["continuation.py"].replace(
                b"Select a supported LTX model in AAOContinuous",
                b"Select an LTX Video 2B or original LTX-2 19B model")
            previous_routed = previous_routed or original == prior or original == older
    prior_receipt = any(matches_previous_receipt(backup, original)
                        for backup in backups.glob("model-selection-*") if backup.is_dir())
    if baseline is not None and ({name:digest(original[name]) for name in FILES} in (previous_pair, previous_017_pair)
                                 or prior_receipt or previous_routed):
        changed = compile_update(baseline,repo)
    else:
        changed = compile_update(original,repo)
    result = {"status":"ready","files":list(FILES),
              "before":{name:digest(original[name]) for name in FILES},
              "after":{name:digest(changed[name]) for name in FILES}}
    if not apply:
        return result
    with socket.socket() as sock:
        sock.settimeout(.5)
        if sock.connect_ex(("127.0.0.1",8188)) == 0:
            raise ValueError("Close idle ComfyUI before applying the adapter update")
    backup = backups/("model-selection-"+uuid.uuid4().hex)
    backup.mkdir(parents=True)
    for name in FILES:
        (backup/name).write_bytes(original[name])
    # Stage both before replacing, then verify the source did not change.
    with tempfile.TemporaryDirectory(dir=adapter) as stage:
        stage = Path(stage)
        for name in FILES:
            (stage/name).write_bytes(changed[name])
        if any((adapter/name).read_bytes()!=original[name] for name in FILES):
            raise ValueError("Adapter changed during preparation; no replacement performed")
        replaced = []
        try:
            for name in FILES:
                os.replace(stage/name,adapter/name)
                replaced.append(name)
        except OSError:
            for name in replaced:
                shutil.copyfile(backup/name,adapter/name)
            raise
    result.update(status="installed",backup=str(backup))
    (backup/"receipt.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable",type=Path,required=True)
    parser.add_argument("--apply",action="store_true")
    args = parser.parse_args()
    print(json.dumps(install(args.portable,apply=args.apply),indent=2))

