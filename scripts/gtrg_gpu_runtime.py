"""Local NVIDIA Windows portable runtime gate; no model loading or video rendering."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

VERSION = 1
MIB = 1024**2


def windows_resources(storage):
    """Read current physical memory and commit headroom, not pagefile size."""
    if os.name != "nt":
        raise ValueError("Windows portable GPU gate requires Windows")
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length",ctypes.c_uint32),("memory_load",ctypes.c_uint32),
                    ("total_phys",ctypes.c_uint64),("avail_phys",ctypes.c_uint64),
                    ("total_pagefile",ctypes.c_uint64),("avail_pagefile",ctypes.c_uint64),
                    ("total_virtual",ctypes.c_uint64),("avail_virtual",ctypes.c_uint64),
                    ("avail_extended_virtual",ctypes.c_uint64)]
    data=MemoryStatus()
    data.length=ctypes.sizeof(MemoryStatus)
    query=ctypes.WinDLL("kernel32",use_last_error=True).GlobalMemoryStatusEx
    query.argtypes=[ctypes.POINTER(MemoryStatus)]
    query.restype=ctypes.c_int
    if not query(ctypes.byref(data)):
        raise OSError(ctypes.get_last_error(),"GlobalMemoryStatusEx failed")
    return dict(ram_total_bytes=int(data.total_phys),ram_available_bytes=int(data.avail_phys),
                commit_headroom_bytes=int(data.avail_pagefile),commit_limit_bytes=int(data.total_pagefile),
                storage_free_bytes=shutil.disk_usage(storage).free)


def native_arch_supported(capability,arches):
    """Conservative native cubin requirement; PTX-only is not accepted here."""
    major,minor=capability
    for arch in arches:
        match=re.fullmatch(r"sm_([0-9]{2,3})",arch) if isinstance(arch,str) else None
        if match and divmod(int(match.group(1)),10)[0]==major and int(match.group(1))%10<=minor:
            return True
    return False


def probe(torch,resources,*,embedded_root):
    report=dict(version=VERSION,status="failed",failures=[],warnings=[],
                resources=resources,scope="tiny CUDA computation; not model or production memory validation")
    failures=report["failures"]
    warnings=report["warnings"]
    # Minimal diagnostic floors, deliberately not an estimate of LTX model requirements.
    for key,minimum in (("ram_available_bytes",512*MIB),("commit_headroom_bytes",1024*MIB),
                        ("storage_free_bytes",1024*MIB)):
        value=resources.get(key)
        if type(value) is not int or value<minimum:
            failures.append(f"Insufficient or unknown {key} for safe probe")
    if type(resources.get("ram_available_bytes")) is int and resources["ram_available_bytes"]<4096*MIB:
        warnings.append("Less than 4 GiB available physical RAM; large CPU-offloaded models may fail")
    if type(resources.get("commit_headroom_bytes")) is int and resources["commit_headroom_bytes"]<8192*MIB:
        warnings.append("Less than 8 GiB commit headroom; this is not a render capacity estimate")
    if failures:
        return report
    runtime=getattr(torch.version,"cuda",None)
    report.update(torch_version=str(torch.__version__),torch_cuda=runtime,python_version=sys.version.split()[0])
    location=Path(torch.__file__).resolve()
    if not location.is_relative_to(Path(embedded_root).resolve()):
        failures.append("PyTorch was imported outside the selected embedded Python environment")
        return report
    match=re.fullmatch(r"([0-9]+)\.([0-9]+)(?:\.[0-9]+)?",runtime) if isinstance(runtime,str) else None
    if not match:
        failures.append("NVIDIA PyTorch CUDA runtime unavailable or unknown")
        return report
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        failures.append("Expected exactly one visible CUDA GPU; configure a single GPU before this pilot")
        return report
    capability=torch.cuda.get_device_capability(0)
    arches=torch.cuda.get_arch_list()
    report.update(device_name=torch.cuda.get_device_name(0),capability=list(capability),compiled_arches=list(arches))
    if tuple(capability)<(7,5) and int(match.group(1))>=13:
        failures.append("CUDA 13+ runtime is unsupported by this pre-Turing GPU architecture; use a compatible build (ComfyUI legacy cu126 for GTX 10 series)")
    if not native_arch_supported(capability,arches):
        failures.append("PyTorch does not list a compatible native GPU architecture")
    if tuple(capability)<(7,5) and runtime!="12.6" and not failures:
        warnings.append("Legacy GPU is not using ComfyUI's recommended cu126 build")
    if failures:
        return report
    free,total=torch.cuda.mem_get_info(0)
    report.update(vram_free_bytes=int(free),vram_total_bytes=int(total))
    if free<256*MIB:
        failures.append("Less than 256 MiB free VRAM; tiny probe is not safe")
        return report
    if free<1024*MIB:
        warnings.append("Less than 1 GiB free VRAM; render may fail")
    # Tiny allocation and elementwise plus matrix operation. No model loads.
    with torch.inference_mode():
        x=torch.arange(16,device="cuda:0",dtype=torch.float32)
        y=torch.ones((8,8),device="cuda:0",dtype=torch.float32)
        result=((x+1)*2).sum()
        mat=(y@y).sum()
        torch.cuda.synchronize(0)
        if result.item()!=272.0 or mat.item()!=512.0:
            failures.append("CUDA computation produced unexpected numeric results")
    if not failures:
        report.update(status="passed",smoke_test="elementwise_and_matrix_float32")
    return report


def _exclusive_json(path,report):
    serialized=json.dumps(report,indent=2,allow_nan=False)+"\n"
    with Path(path).open("x",encoding="utf-8") as stream:
        stream.write(serialized)


def run_gpu_gate(embedded,storage,report_path,*,timeout=90):
    """Isolate native torch crash/timeout from the caller; only accept successful exit and receipt."""
    embedded=Path(embedded).resolve()
    report_path=Path(report_path)
    log=report_path.with_suffix(".log")
    if report_path.exists() or log.exists():
        raise ValueError("GPU gate already attempted here; prepare a new run")
    env=dict(os.environ,PYTHONFAULTHANDLER="1")
    command=[str(embedded),"-s","-u",str(Path(__file__).resolve()),"--child",
             "--storage",str(Path(storage).resolve()),"--report",str(report_path.resolve())]
    with log.open("x",encoding="utf-8") as stream:
        try:
            result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,env=env,timeout=timeout)
        except (OSError,subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"GPU runtime probe failed or timed out; see {log}") from exc
    if result.returncode!=0:
        detail=""
        try:
            receipt=json.loads(report_path.read_text(encoding="utf-8"))
            detail="; ".join(receipt.get("failures",[]))
        except (OSError,ValueError,TypeError):
            pass
        raise RuntimeError(f"GPU runtime gate stopped (exit {result.returncode}, hex 0x{result.returncode & 0xffffffff:08X}); {detail}; see {log}")
    try:
        receipt=json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError,ValueError) as exc:
        raise RuntimeError("GPU probe did not produce a valid receipt") from exc
    if receipt.get("version")!=VERSION or receipt.get("status")!="passed" or receipt.get("smoke_test")!="elementwise_and_matrix_float32" or receipt.get("failures")!=[]:
        raise RuntimeError("GPU probe did not produce a passing receipt")
    return receipt


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child",action="store_true",help=argparse.SUPPRESS)
    parser.add_argument("--embedded",type=Path,help="Selected ComfyUI embedded python.exe")
    parser.add_argument("--storage",type=Path,required=True)
    parser.add_argument("--report",type=Path,required=True)
    args=parser.parse_args(argv)
    if not args.child:
        if not args.embedded:
            parser.error("--embedded is required")
        try:
            print(json.dumps(run_gpu_gate(args.embedded,args.storage,args.report),indent=2))
            return 0
        except (ValueError,OSError,RuntimeError) as exc:
            print(f"GPU gate stopped: {exc}",file=sys.stderr)
            return 1
    try:
        resources=windows_resources(args.storage)
        import torch
        report=probe(torch,resources,embedded_root=Path(sys.executable).resolve().parent)
    except Exception as exc:
        report=dict(version=VERSION,status="failed",failures=[f"{type(exc).__name__}: {exc}"])
    _exclusive_json(args.report,report)
    print(json.dumps(report,indent=2),flush=True)
    return 0 if report["status"]=="passed" else 1


if __name__=="__main__":
    raise SystemExit(main())
