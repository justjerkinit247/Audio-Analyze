"""Prepare and check a local model pilot or 3-scene continuation run; never submit a render."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from gtrg_ltx_cloud_canary import ROOT, digest, ffmpeg_path, make_excerpt, write
from gtrg_run_provenance import adapter_fingerprints, capture_preparation, declared_comfy_version
from gtrg_gpu_runtime import run_gpu_gate


# Current phase-4 worker's default. Model selection requires a separately
# verified worker binding, not merely changing this readiness check.
OLLAMA_MODEL = "gemma3:4b"
OLLAMA_URL = "http://127.0.0.1:11434"


def check_ollama(*, allow_start=False):
    """Reuse the existing live-run startup implementation, never pulling a model."""
    sys.path.insert(0, str(ROOT / "src"))
    from audio_analyze.ollama_startup import ensure_ollama
    ensure_ollama(OLLAMA_URL, OLLAMA_MODEL, allow_download=False,
                  allow_restart=False, allow_start=allow_start)


def locate_portable():
    home = Path.home()
    for p in (home / "Downloads/ComfyUI-Setup/ComfyUI_windows_portable",
              home / "Downloads/ComfyUI_windows_portable",
              home / "Documents/ComfyUI_windows_portable"):
        if (p / "python_embeded/python.exe").is_file() and (p / "ComfyUI").is_dir():
            return p
    raise ValueError("Portable ComfyUI not found; use --portable with its full folder path")


def identify_adapter(bridge, repo=ROOT):
    """Recognize only the original repo contract or the exact audited workstation snapshot."""
    recorded = json.loads((repo / "comfy/phase4/recovered_adapter_manifest.json").read_text(encoding="utf-8"))
    expected = recorded["files"]
    installed_files = {p.relative_to(bridge).as_posix() for p in (bridge/"phase4").glob("*")
                       if p.is_file() and p.suffix in (".py", ".json")}
    expected_phase = {name for name in expected if name.startswith("phase4/")}
    if installed_files == expected_phase and all((bridge/name).is_file() and digest(bridge/name)==sha
                                                  for name,sha in expected.items()):
        return "recovered_workstation_20261220"
    originals = {"phase4/"+name for name in ("continuation.py","storage.py","timeline.py",
                 "motion.py","semantic_motion.py","native_recipe.json")}
    if originals.issubset(installed_files) and installed_files.issubset(
            {p.relative_to(repo/"comfy").as_posix() for p in (repo/"comfy/phase4").glob("*")
             if p.is_file() and p.suffix in (".py",".json")}) and all(
            (repo/"comfy"/name).is_file() and digest(bridge/name)==digest(repo/"comfy"/name)
            for name in originals):
        return "repository_adapter"
    differences = [name for name,sha in expected.items()
                   if not (bridge/name).is_file() or digest(bridge/name)!=sha]
    raise ValueError("Unrecognized installed adapter; do not render. Snapshot differences: " +
                     ", ".join(differences or sorted(installed_files ^ expected_phase)))


def run_settings(pilot=False):
    """Fixed diagnostic and production presets; both permit only one attempt."""
    return dict(duration=2 if pilot else 12, scenes=1 if pilot else 3, fps=24,
                attempts=1, run_name="auto:RuntimePilot" if pilot else "auto:NightRun",
                motion_profile="prompt_only")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, help="jobs.json from successful cloud canary")
    parser.add_argument("--portable", type=Path)
    parser.add_argument("--pilot", action="store_true", help="Prepare one 2-second LTX 2.3 scene, no submission")
    args = parser.parse_args()
    if args.jobs:
        jobs = args.jobs.resolve()
    else:
        candidates = list((ROOT / "outputs/ltx_cloud_canary").glob("*/jobs.json"))
        if not candidates:
            raise ValueError("No cloud canary found")
        jobs = max(candidates, key=lambda p: p.stat().st_mtime_ns)
    record = json.loads(jobs.read_text(encoding="utf-8"))
    if set(record["arms"]) != {"baseline", "candidate"} or any(
            e["status"] != "downloaded" or digest(Path(e["media_path"])) != e["media_sha256"]
            for e in record["arms"].values()):
        raise ValueError("Cloud canary incomplete or altered; inspect before the local run")
    # Verify the actual learning loop finished for both downloaded arms.
    for arm in record["arms"]:
        summary = jobs.parent / arm / "state/active/feedback/intelligence_loop_summary.json"
        if json.loads(summary.read_text(encoding="utf-8"))["status"] != "complete":
            raise ValueError(f"Cloud feedback incomplete: {arm}")
    image = Path(record["source_image"])
    if digest(image) != record["seed_image_sha256"]:
        raise ValueError("Original seed changed")
    portable = (args.portable or locate_portable()).resolve()
    embedded = portable / "python_embeded/python.exe"
    comfy = portable / "ComfyUI"
    packages = comfy / "custom_nodes"
    if not embedded.is_file() or not packages.is_dir():
        raise ValueError("Invalid portable install")
    bridge = packages / "ComfyUI_AudioAnalyze_RenderBridge"
    adapter = identify_adapter(bridge)
    print(f"Recognized adapter: {adapter}", flush=True)
    preset = run_settings(args.pilot)
    run = jobs.parent / (("pilot_preflight_" if args.pilot else "night_preflight_") + uuid.uuid4().hex[:8])
    run.mkdir()
    print(f"Checking required local Ollama model {OLLAMA_MODEL} (no download or restart).", flush=True)
    check_ollama(allow_start=True)
    gpu_receipt=run/"gpu_runtime.json"
    print("Checking actual embedded PyTorch/CUDA runtime and tiny GPU computation (no render).",flush=True)
    run_gpu_gate(embedded,comfy,gpu_receipt)
    soundtrack = run / "local_soundtrack.wav"
    make_excerpt(ffmpeg_path(), Path(record["source_audio"]), soundtrack, record["source_start"], preset["duration"])
    template = ROOT / "comfy/workflows/GTRG ASMO Final LTX 2.3 Native Local Version 1.4 API.json"
    graph = json.loads(template.read_text(encoding="utf-8-sig"))
    inputs, = [n["inputs"] for n in graph.values() if n["class_type"] == "AAOInputs"]
    inputs.update(audio_path=str(soundtrack), seed_paths=str(image), repo_path=str(ROOT),
                  python_path=sys.executable, lyrics_path="")
    settings, = [n["inputs"] for n in graph.values() if n["class_type"] == "AAOContinuous"]
    settings.update(preset)
    operator = run / "local_night_api.json"
    write(operator, graph)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    print("Checking installed ComfyUI graph and requested scene frame/audio intervals (CPU only).", flush=True)
    subprocess.run([str(embedded), str(ROOT / "comfy/phase4/check_runtime.py"), str(comfy),
                    str(packages), str(operator)], cwd=ROOT, env=env, check=True)
    print("Checking checkpoint, anchor, resume and synthetic export contracts (CPU only).", flush=True)
    subprocess.run([str(embedded), "-c", "import av, imageio_ffmpeg, numpy, torch, PIL"],
                   cwd=ROOT, env=env, check=True)
    if adapter == "recovered_workstation_20261220":
        subprocess.run([str(embedded), str(ROOT/"comfy/phase4/check_recovered_continuation.py"),
                        str(bridge)], cwd=ROOT, env=env, check=True)
    else:
        subprocess.run([str(embedded), "-m", "unittest", "discover", "-s", "tests",
                        "-p", "test_phase4_continuation.py", "-v"], cwd=ROOT, env=env, check=True)
    if identify_adapter(bridge) != adapter:
        raise ValueError("Adapter changed during preflight")
    hashes = {"graph_sha256": digest(operator), "soundtrack_sha256": digest(soundtrack),
              "seed_sha256": digest(image)}
    capture_preparation(ROOT, run, phase="local_cpu_preflight_passed", model=settings["model"],
                        parameters={"purpose": "runtime_pilot" if args.pilot else "continuation",
                                    "ollama_readiness_model": OLLAMA_MODEL,
                                    "seconds": settings["duration"], "fps": settings["fps"],
                                    "scenes": settings["scenes"], "attempts": settings["attempts"],
                                    "motion_profile": settings["motion_profile"]},
                        adapter={"profile": adapter, "verified_source_files": adapter_fingerprints(ROOT, bridge, adapter)},
                        comfy_version=declared_comfy_version(comfy), artifacts=hashes)
    write(run/"preflight_pass.json", {"status":"passed","adapter":adapter,
                                      "gpu_runtime_sha256":digest(gpu_receipt),
                                      "ollama_readiness_model":OLLAMA_MODEL, **hashes})
    print(f"Preflight complete. No render submitted. Prepared API graph: {operator}", flush=True)
    print(f'Submit through the guarded command only: python scripts/gtrg_local_night_submit.py --prepared "{run}" --live')
    print(f"Soundtrack: {soundtrack}\nSeed: {image}\nProject Python: {sys.executable}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Preflight stopped: {exc}", file=sys.stderr)
        sys.exit(1)
