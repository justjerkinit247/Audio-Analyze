"""Prepare and CPU-check a 3-scene local continuation run; never submit a render."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from gtrg_ltx_cloud_canary import ROOT, digest, ffmpeg_path, make_excerpt, write


def locate_portable():
    home = Path.home()
    for p in (home / "Downloads/ComfyUI-Setup/ComfyUI_windows_portable",
              home / "Downloads/ComfyUI_windows_portable",
              home / "Documents/ComfyUI_windows_portable"):
        if (p / "python_embeded/python.exe").is_file() and (p / "ComfyUI").is_dir():
            return p
    raise ValueError("Portable ComfyUI not found; use --portable with its full folder path")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, help="jobs.json from successful cloud canary")
    parser.add_argument("--portable", type=Path)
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
    installed = packages / "ComfyUI_AudioAnalyze_RenderBridge/phase4"
    for name in ("continuation.py", "storage.py", "timeline.py", "motion.py",
                 "semantic_motion.py", "native_recipe.json"):
        if not (installed / name).is_file() or digest(installed / name) != digest(ROOT / "comfy/phase4" / name):
            raise ValueError(f"Installed continuation adapter differs from repo: {name}. Do not render until reconciled.")
    run = jobs.parent / ("night_preflight_" + uuid.uuid4().hex[:8])
    run.mkdir()
    soundtrack = run / "local_soundtrack.wav"
    make_excerpt(ffmpeg_path(), Path(record["source_audio"]), soundtrack, record["source_start"], 12)
    template = ROOT / "comfy/workflows/GTRG ASMO Final LTX 2.3 Native Local Version 1.4 API.json"
    graph = json.loads(template.read_text(encoding="utf-8-sig"))
    inputs, = [n["inputs"] for n in graph.values() if n["class_type"] == "AAOInputs"]
    inputs.update(audio_path=str(soundtrack), seed_paths=str(image), repo_path=str(ROOT),
                  python_path=sys.executable, lyrics_path="")
    settings, = [n["inputs"] for n in graph.values() if n["class_type"] == "AAOContinuous"]
    settings.update(duration=12, scenes=3, fps=24, attempts=1, run_name="auto:NightRun",
                    motion_profile="prompt_only")
    operator = run / "local_night_api.json"
    write(operator, graph)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    print("Checking installed ComfyUI graph and all three scene frame/audio intervals (CPU only).", flush=True)
    subprocess.run([str(embedded), str(ROOT / "comfy/phase4/check_runtime.py"), str(comfy),
                    str(packages), str(operator)], cwd=ROOT, env=env, check=True)
    print("Checking checkpoint, anchor, resume and synthetic export contracts (CPU only).", flush=True)
    subprocess.run([str(embedded), "-c", "import av, imageio_ffmpeg, numpy, torch, PIL"],
                   cwd=ROOT, env=env, check=True)
    subprocess.run([str(embedded), "-m", "unittest", "discover", "-s", "tests",
                    "-p", "test_phase4_continuation.py", "-v"], cwd=ROOT, env=env, check=True)
    print(f"Preflight complete. No render submitted. Prepared API graph: {operator}", flush=True)
    print("Use the editor workflow with the same soundtrack, seed, project Python, 12s total, 3 scenes, 24 FPS, 1 attempt.")
    print(f"Soundtrack: {soundtrack}\nSeed: {image}\nProject Python: {sys.executable}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Preflight stopped: {exc}", file=sys.stderr)
        sys.exit(1)
