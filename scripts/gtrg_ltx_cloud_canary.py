"""Two-job LTX audio-to-video canary. Local credentials; no learned-state writes."""
from __future__ import annotations

import argparse
import base64
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave

from gtrg_run_provenance import capture_preparation

ROOT = Path(__file__).resolve().parents[1]
ENDPOINT = "https://api.ltx.io/v2/audio-to-video"
MODEL = "ltx-2-5-fast"
RESOLUTION = "720x1280"
FPS = 24
SECONDS = 6
BASE_PROMPT = ("One full-body performer in the supplied image performs a natural rhythmic dance "
               "to this soundtrack. Keep the whole body and feet visible, maintain the original "
               "identity, outfit and background, and use a stationary camera in a single "
               "continuous shot. Keep anatomy and movement natural.")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise RuntimeError("Unexpected API redirect; no credential forwarding")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def picker(title, types):
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    try:
        value = filedialog.askopenfilename(title=title, filetypes=types)
    finally:
        root.destroy()
    if not value:
        raise ValueError("File selection cancelled")
    return Path(value).resolve()


def ffmpeg_path():
    path = shutil.which("ffmpeg")
    if not path:
        import imageio_ffmpeg
        path = imageio_ffmpeg.get_ffmpeg_exe()
    return path


def make_excerpt(ffmpeg, audio, output, start, seconds=SECONDS):
    subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-ss", str(start), "-i", str(audio),
                    "-t", str(seconds), "-map", "0:a:0", "-ac", "2", "-ar", "48000",
                    "-c:a", "pcm_s16le", str(output)], check=True)
    with wave.open(str(output), "rb") as f:
        if f.getnframes() != seconds * f.getframerate():
            raise ValueError("Source audio is shorter than the selected interval")


def data_uri(path, mime, limit):
    if not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise ValueError(f"Missing or oversized input: {path.name}")
    return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def payloads(image_uri, audio_uri, base, beat_times):
    times = sorted({round(float(t), 2) for t in beat_times if 0 < float(t) < SECONDS})
    if len(times) < 2:
        raise ValueError("At least two detected beat timestamps required; choose a rhythmic excerpt")
    candidate = (base + "\nTiming intervention: place distinct, natural weight-shift accents "
                 "on these soundtrack-relative beat times in seconds: " +
                 ", ".join(f"{t:.2f}" for t in times) + ". Connect the accents smoothly.")
    if len(candidate) > 5000 or not base.strip():
        raise ValueError("Prompt must fit the API character limit")
    common = dict(image_uri=image_uri, audio_uri=audio_uri, model=MODEL,
                  resolution=RESOLUTION, fps=FPS)
    return {arm: dict(common, prompt=prompt)
            for arm, prompt in (("baseline", base), ("candidate", candidate))}


def api(key, url, payload=None, request_id=None):
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    body = None
    if payload is not None:
        body = json.dumps(payload).encode()
        if len(body) >= 32_000_000:
            raise ValueError("Combined request exceeds the API body size limit")
        headers["Idempotency-Key"] = request_id
    request = urllib.request.Request(url, data=body, headers=headers,
                                     method="POST" if body else "GET")
    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"LTX returned HTTP {exc.code}; no automatic retry") from None


def submit_pair(key, requests, run, ledger, api_call=api):
    for arm, payload in requests.items():
        entry = ledger["arms"][arm]
        entry["status"] = "submitting"
        write(run / "jobs.json", ledger)
        response = api_call(key, ENDPOINT, payload, entry["idempotency_key"])
        job = response.get("id")
        if not isinstance(job, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", job):
            raise RuntimeError("Missing or invalid job ID; inspect LTX console before another submit")
        entry.update(job_id=job, status="submitted")
        write(run / "jobs.json", ledger)
        print(f"{arm}: submitted job {job}", flush=True)


def download(url, destination, ffmpeg):
    if not isinstance(url, str) or urllib.parse.urlparse(url).scheme != "https":
        raise ValueError("Expected HTTPS video URL")
    # Do not attach the API authorization header to storage downloads.
    with urllib.request.urlopen(url, timeout=90) as response, destination.open("xb") as out:
        if urllib.parse.urlparse(response.geturl()).scheme != "https":
            raise ValueError("Insecure download redirect")
        shutil.copyfileobj(response, out)
    subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", str(destination),
                    "-map", "0:v:0", "-f", "null", "-"], check=True)


def collect(key, run, ledger, ffmpeg):
    deadline = time.monotonic() + 900
    while True:
        pending = [(a, e) for a, e in ledger["arms"].items()
                   if e["status"] not in ("downloaded", "failed")]
        if not pending:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError("Cloud jobs still pending; inspect saved job IDs, do not resubmit")
        for arm, entry in pending:
            response = api(key, ENDPOINT + "/" + entry["job_id"])
            status = response.get("status")
            if status in ("pending", "processing"):
                entry["status"] = status
            elif status == "failed":
                entry["status"] = "failed"
            elif status == "completed":
                dest = run / (arm + ".mp4")
                download(response["result"]["video_url"], dest, ffmpeg)
                entry.update(status="downloaded", media_path=str(dest), media_sha256=digest(dest))
            else:
                raise RuntimeError("Unknown LTX status")
            write(run / "jobs.json", ledger)
            print(f"{arm}: {entry['status']}", flush=True)
        time.sleep(6)


def analyze_return(run, arm, entry, prompt, audio):
    from src.audio_analyze.ltx_run_state import rotate_for_new_live_session, ingest_scene_result
    from src.audio_analyze.ltx_intelligence_loop import run_intelligence_loop
    state = run / arm / "state"
    rotate_for_new_live_session(state)
    result = run / arm / "result.json"
    record = dict(clip_index=1, status="complete", model=MODEL, resolution=RESOLUTION,
                  scene={"start": 0, "end": SECONDS, "duration": SECONDS},
                  source_audio_path=str(audio), downloaded_mp4=entry["media_path"],
                  media_sha256=entry["media_sha256"], ltx_job_id=entry["job_id"], prompt_text=prompt)
    write(result, record)
    ingest_scene_result(state, result)
    plan = run / arm / "plan.json"
    write(plan, {"results": [record]})
    run_intelligence_loop(plan, state, run / arm / "next_plan.json", audio=audio,
                          update_policy=False, update_memory=False, require_audio=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Authorize exactly two paid jobs, about $1.08 total")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--prompt", default=BASE_PROMPT)
    args = parser.parse_args()
    if not 0 <= args.start < 86400:
        parser.error("Invalid audio start")
    sys.path.insert(0, str(ROOT))
    from src.audio_analyze.audio_analysis_upgrade import analyze_beat_grid
    from src.audio_analyze.ltx_intelligence_loop import run_intelligence_loop  # preflight import
    image = (args.image or picker("Choose one full-body subject seed", [("Images", "*.png *.jpg *.jpeg *.webp")])).resolve()
    audio = (args.audio or picker("Choose soundtrack", [("Audio", "*.wav *.mp3 *.flac *.m4a *.ogg")])).resolve()
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".webp": "image/webp"}.get(image.suffix.lower())
    if not mime:
        parser.error("Select a PNG, JPEG or WebP seed")
    ffmpeg = ffmpeg_path()
    run = ROOT / "outputs" / "ltx_cloud_canary" / uuid.uuid4().hex[:12]
    run.mkdir(parents=True, exist_ok=False)
    excerpt = run / "excerpt.wav"
    make_excerpt(ffmpeg, audio, excerpt, args.start)
    beats = analyze_beat_grid(excerpt)
    requests = payloads(data_uri(image, mime, 15_000_000),
                        data_uri(excerpt, "audio/wav", 15_000_000),
                        args.prompt, beats["beat_times"])
    # Verify both bodies fit before any paid submit.
    if any(len(json.dumps(p).encode()) >= 32_000_000 for p in requests.values()):
        raise ValueError("Combined request exceeds API body limit")
    ledger = dict(model=MODEL, resolution=RESOLUTION, fps=FPS, seconds=SECONDS,
                  source_image=str(image), source_audio=str(audio), source_start=args.start,
                  seed_image_sha256=digest(image), audio_sha256=digest(excerpt),
                  random_seed_control="not_documented", promotion_allowed=False,
                  arms={a: dict(prompt=p["prompt"], status="planned", idempotency_key=str(uuid.uuid4()))
                        for a, p in requests.items()})
    capture_preparation(ROOT, run, phase="cloud_canary_prepared", model=MODEL,
                        parameters={"resolution": RESOLUTION, "fps": FPS, "seconds": SECONDS,
                                    "persistent_learning": False, "local_gemma_preparation": False},
                        artifacts={"seed_image": ledger["seed_image_sha256"],
                                   "audio_excerpt": ledger["audio_sha256"]})
    write(run / "jobs.json", ledger)
    write(run / "audio_analysis.json", beats)
    print(f"Run directory: {run}\nTwo six-second jobs: estimated $1.08 total.", flush=True)
    if not args.live:
        print("Dry preparation only. No uploads or API calls.")
        return
    key = os.environ.get("LTX_API_KEY") or getpass.getpass("LTX API key (input hidden): ")
    if not key.strip():
        raise ValueError("No LTX API key supplied")
    submit_pair(key, requests, run, ledger)
    collect(key, run, ledger, ffmpeg)
    for arm, entry in ledger["arms"].items():
        if entry["status"] == "downloaded":
            analyze_return(run, arm, entry, requests[arm]["prompt"], excerpt)
    print(f"Results: {run}\nReview clips; no automatic promotion or quality score fabricated.")
    if any(e["status"] != "downloaded" for e in ledger["arms"].values()):
        raise RuntimeError("Incomplete canary; review saved job statuses")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError, ImportError, subprocess.SubprocessError) as exc:
        print(f"Canary stopped: {exc}", file=sys.stderr)
        sys.exit(1)
