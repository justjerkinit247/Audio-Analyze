"""CPU-only compositor for the GTRG editorial-plan contract."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import uuid


def _ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _integer(value, label):
    if type(value) is not int:
        raise ValueError(f"{label} must be an integer")
    return value


def build_command(plan, output, ffmpeg):
    """Compile a frame-indexed plan; never open or decode media here."""
    if plan.get("schema_version") != 1 or plan.get("status") != "planned":
        raise ValueError("Expected an enabled version-1 editorial plan")
    fps = _integer(plan["fps"], "fps")
    total = _integer(plan["total_frames"], "total_frames")
    if not 1 <= fps <= 60 or total < 1:
        raise ValueError("Invalid timeline")
    tracks = plan["tracks"]
    if len(tracks["V1"]) != 1 or len(tracks["A1"]) != 1:
        raise ValueError("Expected one base video and one master soundtrack")
    if plan.get("audio_policy") != "locked_original_soundtrack" or not plan.get("audio_path"):
        raise ValueError("Missing locked original soundtrack")
    base, master = tracks["V1"][0], tracks["A1"][0]
    if any(r["start"] != 0 or r["end"] != total for r in (base, master)):
        raise ValueError("Base and audio must cover the master timeline")
    audio_start = float(master["source_start_seconds"])
    import math
    if not math.isfinite(audio_start) or audio_start < 0 or audio_start != float(plan["audio_start_seconds"]):
        raise ValueError("Invalid master audio offset")

    def interval(row, source=False):
        start = _integer(row["start"], "start")
        end = _integer(row["end"], "end")
        if not 0 <= start < end <= total:
            raise ValueError("Invalid editorial interval")
        if source:
            first = _integer(row["source_start"], "source_start")
            last = _integer(row["source_end"], "source_end")
            if first < 0 or last-first != end-start or not row.get("source"):
                raise ValueError("Invalid source interval")
        return start, end

    interval(base, True)
    output = str(output)
    args = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
            "-filter_complex_threads", "1", "-i", str(base["source"]),
            "-i", str(plan["audio_path"])]
    graph = [f"[0:v]fps={fps},trim=start_frame={base['source_start']}:end_frame={base['source_end']},settb=1/{fps},setpts=N[base]"]
    current = "base"
    index = 2
    max_inputs = len(tracks["V2"]) + sum(r.get("effect") == "performance_accent" for r in tracks["V3"])
    if max_inputs > 120:
        raise ValueError("Too many overlay inputs for a single low-memory edit")

    def add_overlay(row):
        nonlocal current, index, args
        start, end = interval(row, True)
        length = end-start
        fade_in = _integer(row.get("fade_in_frames", 0), "fade_in_frames")
        fade_out = _integer(row.get("fade_out_frames", 0), "fade_out_frames")
        if min(fade_in, fade_out) < 0 or fade_in+fade_out >= length:
            raise ValueError("Invalid overlay fade")
        args += ["-threads", "1", "-i", str(row["source"])]
        filters = (f"[{index}:v]fps={fps},trim=start_frame={row['source_start']}:end_frame={row['source_end']},"
                   f"settb=1/{fps},setpts=N,format=yuva420p")
        if fade_in:
            filters += f",fade=t=in:s=0:n={fade_in}:alpha=1"
        if fade_out:
            filters += f",fade=t=out:s={length-fade_out}:n={fade_out}:alpha=1"
        graph.append(filters + f",setpts=PTS+{start}[over{index}]")
        # Checkpoint clips share the base geometry. Overlay is explicitly timed
        # and never freezes its last frame over the rest of the reel.
        graph.append(f"[{current}][over{index}]overlay=eof_action=pass:repeatlast=0:"
                     f"enable='gte(t,{start}/{fps})*lt(t,{end}/{fps})'[mix{index}]")
        current = f"mix{index}"
        index += 1

    previous_end = 0
    for row in tracks["V2"]:
        start, end = interval(row)
        if start < previous_end:
            raise ValueError("Overlapping V2 intervals are not supported")
        previous_end = end
        add_overlay(row)
    previous_end = 0
    for i, row in enumerate(tracks["V3"]):
        start, end = interval(row)
        if start < previous_end:
            raise ValueError("Overlapping V3 intervals are not supported")
        previous_end = end
        if row.get("effect") == "performance_accent":
            add_overlay(row)
        elif row.get("effect") == "black_flash":
            label = f"flash{i}"
            graph.append(f"[{current}]drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:"
                         f"enable='gte(t,{start}/{fps})*lt(t,{end}/{fps})'[{label}]")
            current = label
        else:
            raise ValueError("Unsupported V3 effect")
    graph.append(f"[{current}]trim=end_frame={total},settb=1/{fps},setpts=N,format=yuv420p[vout]")
    graph.append(f"[1:a]atrim=start={audio_start:.12f}:duration={total/fps:.12f},asetpts=PTS-STARTPTS[aout]")
    return args + ["-filter_complex", ";".join(graph), "-map", "[vout]", "-map", "[aout]",
                   "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "10",
                   "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                   "-frames:v", str(total), "-movflags", "+faststart",
                   "-progress", "pipe:1", "-nostats", output]


def render_editorial_plan(plan, output, *, ffmpeg=None):
    """Encode a new MP4, never overwriting an existing export or source."""
    target = Path(output).resolve()
    if target.suffix.lower() != ".mp4" or target.exists():
        raise ValueError("Choose a new MP4 output filename")
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_name(f".{target.stem}-{uuid.uuid4().hex}.pending.mp4")
    try:
        command = build_command(plan, pending, ffmpeg or _ffmpeg())
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode:
            raise RuntimeError(f"FFmpeg editorial export failed: {result.stderr[-3000:]}")
        frames = [int(line.split("=", 1)[1]) for line in result.stdout.splitlines()
                  if line.startswith("frame=")]
        if not frames or frames[-1] != plan["total_frames"] or not pending.is_file() or pending.stat().st_size == 0:
            raise RuntimeError("Editorial export did not produce the master frame count")
        # Atomic publication without overwriting a concurrently created output.
        if os.name == "nt":
            os.rename(pending, target)  # Windows rename refuses an existing target.
        else:
            os.link(pending, target)
    finally:
        pending.unlink(missing_ok=True)
    return {"path": str(target), "frames": frames[-1], "fps": plan["fps"],
            "audio_policy": plan["audio_policy"], "status": "encoded",
            "audio_timestamps_verified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8-sig"))
    print(json.dumps(render_editorial_plan(plan, args.out), indent=2))


if __name__ == "__main__":
    main()

