"""Guarded, explicitly authorized local night submission; never automatically retries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import urllib.request
import uuid

from gtrg_gpu_runtime import run_gpu_gate, VERSION
from gtrg_local_night_preflight import ROOT, digest, identify_adapter, locate_portable, check_ollama, OLLAMA_MODEL
from gtrg_run_provenance import adapter_fingerprints, checkout_identity

BASE="http://127.0.0.1:8188"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise RuntimeError("Unexpected local server redirect")


def rpc(path,body=None):
    data=None if body is None else json.dumps(body,allow_nan=False).encode()
    request=urllib.request.Request(BASE+path,data=data,
                                   headers={"Content-Type":"application/json"} if data else {},
                                   method="POST" if data else "GET")
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect)
    with opener.open(request,timeout=20) as response:
        return json.load(response)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _exclusive(path,value):
    serialized=json.dumps(value,indent=2,allow_nan=False)+"\n"
    with path.open("x",encoding="utf-8") as output:
        output.write(serialized)


def validate_prepared(prepared,portable):
    graph_path=prepared/"local_night_api.json"
    receipt=_read(prepared/"preflight_pass.json")
    gpu_path=prepared/"gpu_runtime.json"
    if receipt.get("status")!="passed" or not receipt.get("gpu_runtime_sha256"):
        raise ValueError("Legacy or failed preflight; prepare again with the GPU runtime gate")
    if receipt.get("ollama_readiness_model") != OLLAMA_MODEL:
        raise ValueError("Preparation lacks the required Ollama readiness check; prepare again")
    if digest(graph_path)!=receipt.get("graph_sha256") or digest(gpu_path)!=receipt["gpu_runtime_sha256"]:
        raise ValueError("Prepared graph or GPU receipt changed")
    gpu=_read(gpu_path)
    if gpu.get("status")!="passed" or gpu.get("version")!=VERSION or gpu.get("smoke_test")!="elementwise_and_matrix_float32" or gpu.get("failures")!=[]:
        raise ValueError("GPU receipt not passed")
    graph=_read(graph_path)
    inputs,=[n["inputs"] for n in graph.values() if n["class_type"]=="AAOInputs"]
    if Path(inputs["repo_path"]).resolve()!=ROOT.resolve():
        raise ValueError("Prepared repository path differs")
    if digest(Path(inputs["audio_path"]))!=receipt.get("soundtrack_sha256") or digest(Path(inputs["seed_paths"]))!=receipt.get("seed_sha256"):
        raise ValueError("Prepared input changed")
    bridge=portable/"ComfyUI/custom_nodes/ComfyUI_AudioAnalyze_RenderBridge"
    if identify_adapter(bridge)!=receipt.get("adapter"):
        raise ValueError("Installed continuation adapter changed")
    provenance=_read(prepared/"preparation_provenance.json")
    if adapter_fingerprints(ROOT,bridge,receipt["adapter"])!=provenance.get("adapter",{}).get("verified_source_files"):
        raise ValueError("Adapter source fingerprint changed")
    old=provenance.get("source_checkout",{}).get("commit")
    if old and checkout_identity(ROOT).get("commit")!=old:
        raise ValueError("Repository changed after preflight; prepare again")
    return graph,gpu


def _queue_idle(call):
    state=call("/queue")
    for key in ("queue_running","queue_pending"):
        if not isinstance(state.get(key),list) or state[key]:
            raise RuntimeError("ComfyUI queue not verifiably idle; no render submitted")


def _server_matches(stats,receipt):
    system=stats.get("system",{})
    devices=stats.get("devices",[])
    if system.get("pytorch_version")!=receipt.get("torch_version"):
        raise RuntimeError("Live ComfyUI PyTorch differs from probed environment")
    if not str(system.get("python_version","")).startswith(receipt["python_version"]):
        raise RuntimeError("Live ComfyUI Python differs from probed environment")
    if not isinstance(devices,list) or len(devices)!=1:
        raise RuntimeError("Expected one live ComfyUI CUDA device")
    device=devices[0]
    if (device.get("type")!="cuda" or device.get("index")!=0
            or receipt["device_name"].casefold() not in str(device.get("name","")).casefold()):
        raise RuntimeError("Live ComfyUI device differs from probed CUDA device")


def submit(prepared,portable,*,call=rpc,gate=run_gpu_gate,validate=validate_prepared,ollama_check=check_ollama):
    prepared=Path(prepared).resolve()
    portable=Path(portable).resolve()
    attempt=prepared/"submit_attempt.json"
    if attempt.exists():
        raise RuntimeError("Submission already attempted; inspect ComfyUI queue/history before taking further action")
    graph,original=validate(prepared,portable)
    _queue_idle(call)
    ollama_check()
    _server_matches(call("/system_stats"),original)
    fresh=gate(portable/"python_embeded/python.exe",portable/"ComfyUI",prepared/"submit_gpu_runtime.json")
    for key in ("torch_version","torch_cuda","python_version","device_name","capability","compiled_arches"):
        if fresh.get(key)!=original.get(key):
            raise RuntimeError(f"Runtime changed after preflight: {key}")
    # Recheck source/graph and queue after the small native probe.
    graph_again,_=validate(prepared,portable)
    if graph_again!=graph:
        raise RuntimeError("Prepared graph changed during submit checks")
    _server_matches(call("/system_stats"),fresh)
    _queue_idle(call)
    ollama_check()
    client_id=str(uuid.uuid4())
    # Exclusive marker before POST: an ambiguous timeout or crash must never
    # cause another submit automatically. Queue checks are not a server lock.
    _exclusive(attempt,{"state":"submitting","client_id":client_id})
    response=call("/prompt",{"prompt":graph,"client_id":client_id})
    prompt=response.get("prompt_id")
    if not isinstance(prompt,str) or not prompt:
        raise RuntimeError("No prompt ID; inspect server queue/history, do not resubmit")
    _exclusive(prepared/"submitted.json",{"prompt_id":prompt,"client_id":client_id})
    return prompt


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared",type=Path,required=True)
    parser.add_argument("--portable",type=Path)
    parser.add_argument("--live",action="store_true",help="Authorize one local render controller submission")
    args=parser.parse_args(argv)
    if not args.live:
        parser.error("Use --live only when the local render is authorized")
    try:
        print("Submitted prompt:",submit(args.prepared,args.portable or locate_portable()),flush=True)
    except (OSError,ValueError,RuntimeError,KeyError,TypeError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
