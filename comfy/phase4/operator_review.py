"""Checkpoint an explicitly approved retained take without changing ASMO's verdict."""
import json
from pathlib import Path
from fractions import Fraction

from .storage import accepted, atomic_json, digest, load, save_scene


def recover_approved(source, target, config, key):
    """Explicitly carry verified completed media into a repaired run."""
    import shutil
    previous = load(source/"manifest.json")
    for field in ("windows","fps","rate","model","strategy","input_hashes"):
        if previous["config"][field] != config[field]:
            raise ValueError(f"Cannot recover approved media: {field} changed")
    rows = accepted(source,previous["key"],config["windows"])
    if not rows:
        raise ValueError("Source run has no verified accepted scenes")
    existing = accepted(target,key,config["windows"])
    for i,row in enumerate(rows):
        name = f"scene_{i+1:03}"
        if i<len(existing):
            if existing[i]["hashes"]!=row["hashes"]:
                raise ValueError("Conflicting accepted media")
            continue
        dest = target/name
        dest.mkdir(exist_ok=True)
        for file,sha in row["hashes"].items():
            if file not in ("scene.mkv","anchor.png"):
                raise ValueError("Unknown checkpoint artifact")
            shutil.copyfile(source/name/file,dest/file)
            if digest(dest/file)!=sha:
                raise ValueError("Checkpoint copy failed verification")
        atomic_json(dest/"accepted.json",dict(row,key=key,recovered_from=str(source/name),
                    original_configuration=previous["key"]))


def publish(plan, candidate, frames, report=None):
    import os
    import shutil
    import av
    meta = plan["phase4"]
    root = Path(meta["root"])
    index = meta["window"]["index"]
    sha = digest(candidate)
    directory = root/"candidates"/f"scene_{index:03}"/sha
    directory.mkdir(parents=True,exist_ok=True)
    preview = directory/"preview.mp4"
    if not preview.exists():
        temporary = directory/"preview.pending.mp4"
        shutil.copyfile(candidate,temporary)
        if digest(temporary) != sha:
            raise ValueError("Candidate changed during publication")
        temporary.replace(preview)
    if digest(preview) != sha:
        raise ValueError("Published candidate hash mismatch")
    original = directory/"decoded.mkv"
    if report is None:
        with av.open(str(directory/"pending.mkv"),"w") as out:
            stream = out.add_stream("ffv1",rate=meta["fps"])
            stream.height,stream.width = frames.shape[1:3]
            stream.pix_fmt = "bgr0"
            for frame in frames:
                rgb = frame.detach().cpu().clamp(0,1).mul(255).round().byte().numpy()
                out.mux(stream.encode(av.VideoFrame.from_ndarray(rgb,format="rgb24")))
            out.mux(stream.encode())
        (directory/"pending.mkv").replace(original)
    record = dict(scene=index,key=load(root/"manifest.json")["key"],sha256=sha,
                  preview=preview.relative_to(root).as_posix(),summary=str(candidate.parent.parent/"candidate_summary.json"),
                  decision=report["decision"] if report else "evaluating")
    if report:
        record.update(reasons=report["verdict"]["reasons"],lossless_sha256=digest(original))
    atomic_json(directory/"candidate.json",record)
    if record["decision"]=="review_required":
        atomic_json(root/"review_pending.json",record)


def approve_candidate(root, summary_path, candidate_hash, child_history=None):
    import av
    import numpy as np
    import torch
    from PIL import Image

    manifest = load(root / "manifest.json")
    config = manifest["config"]
    lossless = None
    if child_history:
        child = child_history["prompt"][2]["plan"]["inputs"]
        if Path(child["directory"]).resolve() != root.resolve():
            raise ValueError("Candidate job ran in a different project")
        errors = [e for kind,e in child_history["status"]["messages"] if kind == "execution_error"]
        if not any(str(summary_path) in e["exception_message"] for e in errors):
            raise ValueError("Candidate summary is not referenced by this job")
        index = child["index"]
    else:
        pending = load(root/"review_pending.json")
        if (pending["key"]!=manifest["key"] or pending["sha256"]!=candidate_hash
                or pending["summary"]!=str(summary_path)):
            raise ValueError("The displayed candidate changed")
        index = pending["scene"]
        lossless = root/"candidates"/f"scene_{index:03}"/candidate_hash/"decoded.mkv"
        if digest(lossless)!=pending["lossless_sha256"]:
            raise ValueError("Lossless candidate changed")
    rows = accepted(root,manifest["key"],config["windows"])
    if index != len(rows)+1:
        raise ValueError("Candidate is not the first incomplete scene")
    window = config["windows"][index-1]
    entry, = [c for c in load(summary_path)["candidates"] if c["candidate_sha256"]==candidate_hash]
    path = Path(entry["candidate"])
    report = load(path.parent/"review.json")
    if (entry["decision"]!="review_required" or report["decision"]!="review_required"
            or digest(path)!=candidate_hash or report["render_prompt_receipt"]["candidate_sha256"]!=candidate_hash):
        raise ValueError("Review or candidate differs from the operator's selection")
    frames = []
    with av.open(str(lossless or path)) as container:
        for i,frame in enumerate(container.decode(video=0)):
            tolerance = Fraction(1,2000) if lossless else 0
            if i >= window["count"] or abs(frame.pts*frame.time_base-Fraction(i,config["fps"]))>tolerance:
                raise ValueError("Candidate has unexpected frame timestamps")
            frames.append(frame.to_ndarray(format="rgb24"))
    if len(frames)!=window["count"]:
        raise ValueError("Incomplete candidate")
    decision = dict(report, decision="accept", acceptance_source="explicit_operator_review",
                    automatic_decision=report["decision"], approved_sha256=candidate_hash)
    directory = root/f"scene_{index:03}"
    details = dict(source_candidate=str(path), source_review=str(path.parent/"review.json"),
                   recovery_source="lossless trimmed candidate" if lossless else "decoded retained H.264 candidate",
                   identity=config["inputs"]["seeds"][index-1 if config["strategy"] == "one_seed_per_scene" else 0])
    save_scene(directory,torch.from_numpy(np.stack(frames)).float()/255,config["fps"],
               manifest["key"],window,decision,details)
    with Image.open(directory/"anchor.png") as img:
        if not np.array_equal(np.asarray(img),frames[-1]):
            raise ValueError("Anchor differs from final approved frame")
    return directory
