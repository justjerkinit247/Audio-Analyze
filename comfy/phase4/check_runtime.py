"""Read-only CPU integration check using the portable ComfyUI interpreter."""
import argparse
import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def operator_graph(api, overrides=None):
    parent = json.loads(api.read_text(encoding="utf-8-sig"))
    inputs = [n["inputs"] for n in parent.values() if n["class_type"] == "AAOInputs"]
    if len(inputs) != 1:
        raise ValueError("Expected exactly one AAOInputs node")
    inputs[0].update({k:v for k,v in (overrides or {}).items() if v is not None})
    missing = [k for k in ("audio_path","seed_paths","repo_path","python_path") if not inputs[0].get(k)]
    if missing:
        raise ValueError("Offline runtime check needs local fixture paths: " + ", ".join(missing))
    return parent


def ensure_offline_routes(prompt_server_class, route_factory):
    """Support import-time route registration without starting a real server."""
    if getattr(prompt_server_class, "instance", None) is None:
        prompt_server_class.instance = SimpleNamespace(routes=route_factory())
    return prompt_server_class.instance


async def check(comfy_path, packages, api, overrides=None):
    parent = operator_graph(api, overrides)
    sys.path.insert(0,str(comfy_path))
    sys.argv[1:] = ["--cpu"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import nodes
    import execution
    from comfy_execution.graph import DynamicPrompt
    from server import PromptServer
    from aiohttp import web
    # ComfyUI normally creates PromptServer before importing custom nodes.
    # This offline check needs only a route table; never bind ports, launch a
    # queue worker, or construct a second server/asset database.
    ensure_offline_routes(PromptServer, web.RouteTableDef)
    for name in ("nodes_custom_sampler","nodes_lt","nodes_lt_audio","nodes_video"):
        assert await nodes.load_custom_node(str(comfy_path/"comfy_extras"/(name+".py")))
    for name in ("ComfyUI_AudioAnalyze_Orchestration","ComfyUI_AudioAnalyze_RenderBridge"):
        assert await nodes.load_custom_node(str(packages/name))
    registered = nodes.NODE_CLASS_MAPPINGS
    graph_module = sys.modules[registered["AAOContinuous"].__module__]
    for n in parent.values():
        if n["class_type"]=="AAOInputs":
            config = registered["AAOInputs"]().execute(**n["inputs"])[0]
    operator = [n["inputs"] for n in parent.values() if n["class_type"]=="AAOContinuous"]
    if len(operator) != 1:
        raise ValueError("Expected exactly one AAOContinuous node")
    profile = operator[0].get("motion_profile",graph_module.BASELINE)
    if profile in graph_module.GUIDED_PROFILES:
        package = packages/"ComfyUI-LTXVideo"
        if not package.is_dir() or not await nodes.load_custom_node(str(package)):
            raise RuntimeError("Guided check requires installed ComfyUI-LTXVideo")
    recipe = graph_module.graph({"fps":operator[0]["fps"],"attempts":operator[0]["attempts"],
                                 "motion_profile":profile},Path("fixture"),1 if operator[0]["scenes"] == 1 else 2)
    for title,g in (("operator",parent),("scene",recipe)):
        valid, reason, outputs, errors = await execution.validate_prompt("offline",g,None)
        if not valid or errors:
            raise RuntimeError((title,reason,errors))
        print(f"{title} validated: {len(g)} nodes, targets {outputs}")
    loop = sys.modules[registered["AAOASMOMotionLoop"].__module__]
    capture_plan = dict(config,phase4={"motion_profile":profile}) if profile in graph_module.GUIDED_PROFILES else config
    render = loop.capture_recipe(DynamicPrompt(recipe),"gate",capture_plan)
    if profile == graph_module.BASELINE:
        retry = loop.retry_graph(dict(recipe=render,attempt=2,context={},seed_image=None),2)
        print(f"native positive route and {len(retry['expand'])} retry expansion nodes verified")
    else:
        if not render["positive_route"].get("guide_route"):
            raise RuntimeError("Installed gate did not audit the guided conditioning path")
        factor = graph_module.guided_model_preflight()
        print(f"Guided prompt and conditioning capture checked; reference downscale={factor:g}; retry expansion intentionally disabled")
    import torch
    from comfy_extras.nodes_audio import load
    from unittest.mock import patch
    sound, rate = load(config["audio"])
    settings = operator[0]
    fps = settings["fps"]
    windows = graph_module.request_clock(settings["model"],settings["duration"],settings["scenes"],fps,rate)
    if sound.shape[-1] < windows[-1]["audio_end"]:
        raise ValueError("Source audio is shorter than the requested multi-scene run")
    finish = registered["AAOFinishScene"]()
    finish_module = sys.modules[type(finish).__module__]
    for w in windows:
        meta = dict(fps=fps,rate=rate,window=w)
        scene = dict(phase4=meta,source_audio_path=config["audio"])
        context = dict(plan=dict(phase4=meta),clip_index=1,fps=fps)
        batch = torch.arange(w["generated"])[:,None,None,None].expand(-1,2,2,3)
        with patch.object(finish_module,"checked_scene",return_value=scene):
            frames,audio,_,_ = finish.execute(batch,context)
            context["asmo_review"] = {"decision":"accept"}
            again,_,_,_ = finish.execute(frames,context)
        assert torch.equal(frames,again) and len(frames)==w["count"]
        assert frames[-1,0,0,0].item()==w["leading"]+w["count"]-1
        assert torch.equal(audio["waveform"][0],sound[:,w["audio_start"]:w["audio_end"]])
    print(f"Both native FinishScene passes preserve all {windows[-1]['end']} requested frames over {len(windows)} scenes and match original decoded audio sample-for-sample")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comfy_path",type=Path)
    parser.add_argument("packages_path",type=Path)
    parser.add_argument("api_path",type=Path)
    for field in ("audio_path","seed_paths","repo_path","python_path","lyrics_path"):
        parser.add_argument("--"+field.replace("_","-"),dest=field)
    args = parser.parse_args()
    overrides = {field:getattr(args,field) for field in
                 ("audio_path","seed_paths","repo_path","python_path","lyrics_path")}
    asyncio.run(check(args.comfy_path.resolve(),args.packages_path.resolve(),
                      args.api_path.resolve(),overrides))

