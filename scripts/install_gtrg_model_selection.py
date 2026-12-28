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

def compile_update(original, repo=ROOT):
    """Only an exact recognized workstation pair is eligible for modification."""
    if {name:digest(original[name]) for name in FILES} != RECOVERED:
        raise ValueError("Installed adapter differs from the audited recovered pair; no files changed")
    source = (repo/"comfy/phase4/continuation.py").read_text(encoding="utf-8")
    continuation = original["continuation.py"].decode("utf-8").replace("\r\n","\n")
    timeline = original["timeline.py"].decode("utf-8").replace("\r\n","\n")
    continuation = replace_once(continuation, "LTX, LTX25, FAST, FAST_ENCODER, request_clock",
                                "LTX, LTX25, FAST, FAST_DEV, FAST_MODELS, FAST_ENCODER, request_clock")
    continuation = replace_once(continuation, "([LTX, FAST, LTX25],)", "([LTX, *FAST_MODELS, LTX25],)")
    continuation = continuation.replace('config.get("model") == FAST', 'config.get("model") in FAST_MODELS')
    continuation = continuation.replace("model == FAST", "model in FAST_MODELS")
    continuation = replace_once(continuation, "        # GTRG_FOLDER_SEEDS_V14:",
                                "        preflight_model_files(model, folder_paths)\n        # GTRG_FOLDER_SEEDS_V14:")
    # Only the selected 2B path uses the compiler; the recovered 22B/2.5 route is unchanged.
    continuation = replace_once(continuation, 'config["canvas"] = capture_canvas(prompt, unique_id, model)',
                                'config["canvas"] = (capture_selected_canvas(prompt, unique_id, model)\n'
                                '                                if model in FAST_MODELS else capture_canvas(prompt, unique_id, model))')
    helper = function_source(source,"capture_selected_canvas")
    # Preserve recovered readiness invariant even though the compiler strips the wrapper.
    needle = '        control["inputs"] = link'
    helper = replace_once(helper, needle,
                         '        windows = [n for n in candidate.values() if n.get("class_type") == "AAOSceneWindow"]\n'
                         '        if len(windows) != 1 or windows[0]["inputs"].get("inputs") != link:\n'
                         '            raise ValueError("Readiness gate and scene window must use the same source config")\n'
                         + needle)
    continuation = replace_once(continuation, "def capture_canvas(prompt, controller, model):",
                                function_source(source,"preflight_model_files") + helper +
                                "def capture_canvas(prompt, controller, model):")
    timeline = replace_once(timeline, "from dataclasses import dataclass", "from dataclasses import dataclass, replace")
    timeline = replace_once(timeline, 'FAST_ENCODER =', 'FAST_DEV = "ltxv-2b-0.9.6-dev-04-25.safetensors"\n'
                            'FAST_MODELS = (FAST, FAST_DEV)\nFAST_ENCODER =')
    timeline = replace_once(timeline, "def nearest(value):",
                            "PROFILES[FAST_DEV] = replace(PROFILES[FAST], checkpoint=FAST_DEV)\n\n\ndef nearest(value):")
    changed = {"continuation.py":continuation, "timeline.py":timeline}
    for name, text in changed.items():
        compile(text, name, "exec")
    return {name:text.encode("utf-8") for name,text in changed.items()}

def install(portable, *, apply=False, repo=ROOT):
    comfy = Path(portable).resolve()/"ComfyUI"
    adapter = comfy/"custom_nodes/ComfyUI_AudioAnalyze_RenderBridge/phase4"
    if not (comfy/"main.py").is_file() or not adapter.is_dir():
        raise ValueError("Supply the existing ComfyUI portable directory")
    original = {name:(adapter/name).read_bytes() for name in FILES}
    # Recognize reruns by rebuilding the exact saved original and comparing bytes.
    backups = comfy/"user/gtrg_node_backups"
    for backup in backups.glob("model-selection-*"):
        if not all((backup/name).is_file() for name in FILES):
            continue
        saved = {name:(backup/name).read_bytes() for name in FILES}
        if {name:digest(saved[name]) for name in FILES} == RECOVERED:
            if original == compile_update(saved,repo):
                return {"status":"already_installed","backup":str(backup)}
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

