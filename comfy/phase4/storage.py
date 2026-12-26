import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid
from fractions import Fraction


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_input_hashes(hashes):
    """Compatibility entry point for callers that already captured input hashes."""
    for path, expected in hashes.items():
        if digest(path) != expected:
            raise ValueError(f"Original input changed during run: {path}")


def validate_audio_length(path, expected_rate, samples):
    """Decode only as far as necessary to reject a short source before rendering."""
    import av
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError("Original soundtrack has no audio stream")
        stream = container.streams.audio[0]
        if stream.codec_context.sample_rate != expected_rate:
            raise ValueError("Soundtrack sample rate changed")
        available = 0
        for frame in container.decode(stream):
            available += frame.samples
            if available >= samples:
                return
    raise ValueError(f"Original soundtrack is too short: {available} samples available, {samples} required")



def atomic_json(path, value):
    tmp = path.with_name(uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("x", encoding="utf-8") as out:
            json.dump(value, out, indent=2, ensure_ascii=False, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audio_window(path, first, end, expected_rate):
    import av
    import torch
    from comfy_extras.nodes_audio import f32_pcm
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        rate = stream.codec_context.sample_rate
        if rate != expected_rate:
            raise ValueError("Soundtrack sample rate changed")
        parts = []
        cursor = 0
        for frame in container.decode(stream):
            next_cursor = cursor + frame.samples
            if next_cursor > first:
                buf = torch.from_numpy(frame.to_ndarray())
                if not frame.format.is_planar:
                    buf = buf.reshape(-1,stream.channels).T
                parts.append(f32_pcm(buf[:,max(0,first-cursor):end-cursor]))
            cursor = next_cursor
            if cursor >= end:
                break
        if cursor < end:
            raise ValueError("Original soundtrack ends before scene")
        return torch.cat(parts,dim=1),rate


def checkpoint_quality(review):
    """A stored checkpoint is not necessarily a machine-accepted result."""
    verdict = review.get("verdict") or {}
    decision = review.get("decision")
    if decision == "draft" and review.get("continuation_source") == "native_render_only":
        if (review.get("asmo_mode") != "native" or verdict.get("decision") != "not_reviewed"
                or review.get("motion_sync_verified") is not False):
            raise ValueError("Native render checkpoint lacks explicit unreviewed provenance")
        return "draft"
    if decision == "draft":
        if (review.get("continuation_source") not in
                ("production_2b_editorial_tolerance", "revision_unavailable", "unattended_editorial") or
                verdict.get("decision") not in ("retry", "inconclusive")):
            raise ValueError("Draft checkpoint lacks valid editorial provenance")
        return "draft"
    if decision != "accept":
        raise ValueError("Checkpoint has no usable disposition")
    if review.get("acceptance_source") in ("production_2b_editorial_tolerance", "explicit_operator_review"):
        return "draft"  # legacy operator/editorial acceptance is not machine verification
    beat = (verdict.get("review_policy") == "local_gemma_every_candidate" and
            verdict.get("beat_screen_version") == 1 and verdict.get("beat_screen_passed") is True)
    narrative = (verdict.get("review_policy") == "narrative_frame_evidence_v1" and
                 verdict.get("narrative_timing_version") == 1 and verdict.get("narrative_timing_passed") is True and
                 verdict.get("narrative_review", {}).get("decision") == "pass")
    if (verdict.get("decision") == "accept" and verdict.get("quality_gate_version") == 2 and
            verdict.get("quality_passed") is True and (beat or narrative)):
        return "machine_accepted"
    # Historical media may be playable without sufficient current certification.
    return "draft"


def verify_inputs(config):
    verify_input_hashes(config["input_hashes"])


def accepted(root, key, windows):
    """Legacy name: returns ordered, hash-verified usable checkpoints, including drafts."""
    rows = []
    for window in windows:
        receipt = root / f"scene_{window['index']:03}/accepted.json"
        if not receipt.exists():
            continue
        row = load(receipt)
        if (row["key"] != key or row["window"] != window or
                window["index"] != len(rows)+1):
            raise ValueError("Checkpoint belongs to another run or is out of sequence")
        for name in ("scene.mkv", "anchor.png"):
            if digest(receipt.parent/name) != row["hashes"][name]:
                raise ValueError(f"Corrupt accepted artifact: {receipt.parent/name}")
        quality = checkpoint_quality(row["review"])
        if row.get("quality_status", quality) != quality:
            raise ValueError("Checkpoint quality status differs from recorded review")
        rows.append(dict(row, quality_status=quality))
    return rows


def save_scene(directory, images, fps, key, window, review, details):
    import av
    import numpy as np
    from PIL import Image
    quality = checkpoint_quality(review)
    if images.ndim != 4 or images.shape[-1] != 3 or len(images) != window["count"]:
        raise ValueError("A complete RGB checkpoint batch is required")
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/"accepted.json").exists():
        raise ValueError("Scene already checkpointed")
    tmp = directory/"pending.mkv"
    with av.open(str(tmp), "w") as container:
        stream = container.add_stream("ffv1", rate=fps)
        stream.height, stream.width = images.shape[1:3]
        stream.pix_fmt = "bgr0"
        previous = None
        repeated = 0
        differences = []
        for image in images:
            pixels = image.detach().cpu().numpy()
            if not np.isfinite(pixels).all():
                raise ValueError("Non-finite image data cannot be checkpointed")
            rgb = (np.clip(pixels, 0, 1)*255).round().astype(np.uint8)
            sample = rgb[::8,::8].astype(np.float32)
            if previous is None:
                first = sample
            else:
                change = float(np.abs(sample-previous).mean())
                repeated += int(change == 0)
                differences.append(change)
            previous = sample
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    tmp.replace(directory/"scene.mkv")
    Image.fromarray(rgb).save(directory/"pending.png")
    (directory/"pending.png").replace(directory/"anchor.png")
    observations = dict(repeated_sampled_frames=repeated,
                        mean_adjacent_rgb_change=float(np.mean(differences)) if differences else None)
    if window["index"] > 1:
        anchor = directory.parent/f"scene_{window['index']-1:03}"/"anchor.png"
        with Image.open(anchor) as prior:
            before = np.asarray(prior.convert("RGB"))[::8,::8].astype(np.float32)
        observations["boundary_mean_rgb_change"] = float(np.abs(first-before).mean())
        observations["boundary_mean_brightness_change"] = float(first.mean()-before.mean())
    # Verify the actual lossless stream before publishing its receipt.
    count = 0
    with av.open(str(directory/"scene.mkv")) as container:
        for frame in container.decode(video=0):
            if frame.pts is None or abs(frame.pts*frame.time_base-Fraction(count,fps)) > Fraction(1,2000):
                raise ValueError("Checkpoint frame timestamps differ from master timeline")
            decoded = frame.to_ndarray(format="rgb24")
            count += 1
    if count != window["count"] or not np.array_equal(decoded, rgb):
        raise ValueError("Lossless checkpoint count or final frame differs from input")
    atomic_json(directory/"accepted.json", dict(key=key, window=window, review=review, quality_status=quality,
                observations=observations, hashes={name:digest(directory/name) for name in ("scene.mkv","anchor.png")}, **details))


def assemble(root, rows, config):
    import av
    import imageio_ffmpeg
    if len(rows) != len(config["windows"]):
        raise ValueError("Incomplete run")
    verify_inputs(config)
    fps, rate = config["fps"], config["rate"]
    concat = root/"scenes.txt"
    concat.write_text("".join(f"file 'scene_{r['window']['index']:03}/scene.mkv'\n" for r in rows), encoding="ascii")
    samples = rows[-1]["window"]["audio_end"]
    tmp = root/"export.pending.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v","error","-y","-f","concat","-safe","1",
                    "-i",concat.name,"-i",config["inputs"]["audio"],"-map","0:v:0","-map","1:a:0",
                    "-vf",f"setpts=N/({fps}*TB)","-r",str(fps),"-c:v","libx264","-pix_fmt","yuv420p",
                    "-af",f"atrim=end_sample={samples},asetpts=PTS-STARTPTS","-c:a","aac",
                    "-movie_timescale",str(rate),"-movflags","+faststart",tmp.name], cwd=root, check=True)
    with av.open(str(tmp)) as container:
        video, audio = container.streams.video[0], container.streams.audio[0]
        times = [f.pts*f.time_base for f in container.decode(video)]
        if len(times) != rows[-1]["window"]["end"] or any(t != Fraction(i,fps) for i,t in enumerate(times)):
            raise ValueError("Export frame count or presentation timestamps differ from master timeline")
        if audio.start_time != 0 or audio.duration*audio.time_base != Fraction(samples,rate):
            raise ValueError("Export soundtrack timing differs from master timeline")
    verify_inputs(config)
    drafts = [r["window"]["index"] for r in rows if checkpoint_quality(r["review"]) != "machine_accepted"]
    quality = "draft" if drafts else "machine_accepted"
    target = root/("continuous-draft.mp4" if drafts else "continuous.mp4")
    tmp.replace(target)
    return dict(frames=len(times), samples=samples, rate=rate, fps=fps, path=str(target),
                quality_status=quality, draft_scenes=drafts, motion_sync_verified=False)
