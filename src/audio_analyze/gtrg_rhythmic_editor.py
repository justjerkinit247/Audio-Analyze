'''GTRG metadata-only rhythmic editorial planner.'''

from fractions import Fraction


def frame_at(seconds, fps):
    value = Fraction(str(seconds)) * fps
    if value < 0:
        raise ValueError("Negative timeline position")
    return int(value + Fraction(1, 2))


def build_editorial_plan(
    base_clip,
    overlays,
    markers,
    duration,
    fps=24,
    audio_start=0.0,
    overlay_seconds=1.0,
    fade_seconds=0.25,
    accent_frames=1,
    sensitivity=0.35,
    black_flashes=False,
    enabled=True,
    performance_accents=False,
    accent_seconds=0.5,
    include_beat_grid=False,
):
    if not isinstance(fps, int) or not 1 <= fps <= 60:
        raise ValueError("Invalid FPS")
    if not 0 <= sensitivity <= 1:
        raise ValueError("Invalid sensitivity")
    if min(duration, overlay_seconds, accent_seconds) <= 0:
        raise ValueError("Invalid duration")
    if min(audio_start, fade_seconds) < 0:
        raise ValueError("Invalid timing")
    if not isinstance(accent_frames, int) or accent_frames < 1:
        raise ValueError("Invalid accent frame count")

    total = frame_at(duration, fps)
    overlay_length = max(1, frame_at(overlay_seconds, fps))
    fade = frame_at(fade_seconds, fps)

    if total < 1:
        raise ValueError("Empty timeline")

    if int(base_clip["frames"]) < total:
        raise ValueError("Base performance is too short")

    plan = {
        "schema_version": 1,
        "status": "planned" if enabled else "bypassed",
        "fps": fps,
        "total_frames": total,
        "duration_seconds": total / fps,
        "audio_start_seconds": audio_start,
        "audio_path": markers.get("audio_path"),
        "audio_policy": "locked_original_soundtrack",
        "frame_tolerance": 1,
        "tracks": {
            "V1": [{
                "source": base_clip["path"],
                "start": 0,
                "end": total,
                "source_start": 0,
                "source_end": total,
            }],
            "V2": [],
            "V3": [],
            "A1": [{
                "start": 0,
                "end": total,
                "source_start_seconds": audio_start,
            }],
        },
    }

    if not enabled:
        return plan

    taps = markers.get("tap_accent_candidates") or []
    beats = markers.get("beat_grid") or []
    groups = [(taps, "tap_score")] if taps else []
    if include_beat_grid or not taps:
        groups.append((beats, "percussive_strength"))
    cues = {}
    for candidates, score_key in groups:
        selected = [(float(c["time"]) - audio_start, float(c.get(score_key, 0)))
                    for c in candidates
                    if 0 <= float(c["time"]) - audio_start < duration]
        peak = max((score for _, score in selected), default=0)
        if peak <= 0:
            continue
        for relative, strength in selected:
            score = strength / peak
            frame = frame_at(relative, fps)
            if frame < total and score >= sensitivity:
                cues[frame] = max(cues.get(frame, 0), score)

    usable = [
        clip for clip in overlays
        if clip.get("path")
        and int(clip.get("frames", 0)) > 0
        and clip.get("usable", True)
    ]

    last_end = 0
    index = 0

    for frame, score in sorted(cues.items()):
        if usable and frame >= last_end:
            clip = usable[index % len(usable)]

            source_start = int(clip.get("usable_start", 0))
            source_end = int(
                clip.get("usable_end", clip["frames"])
            )

            if not 0 <= source_start < source_end <= int(clip["frames"]):
                raise ValueError("Invalid usable source interval")

            length = min(
                overlay_length,
                source_end - source_start,
                total - frame,
            )

            if length > 0:
                plan["tracks"]["V2"].append({
                    "source": clip["path"],
                    "start": frame,
                    "end": frame + length,
                    "source_start": source_start,
                    "source_end": source_start + length,
                    "fade_in_frames": 0,
                    "fade_out_frames": min(fade, length - 1),
                    "cue_strength": score,
                })

                last_end = frame + length
                index += 1

        if black_flashes and not performance_accents:
            accents = plan["tracks"]["V3"]

            if not accents or frame >= accents[-1]["end"]:
                accents.append({
                    "effect": "black_flash",
                    "start": frame,
                    "end": min(total, frame + accent_frames),
                    "cue_strength": score,
                })


    if performance_accents:
        accents = plan["tracks"]["V3"]
        length_limit = max(1, frame_at(accent_seconds, fps))
        ordered = sorted(cues.items())
        for i, (frame, score) in enumerate(ordered):
            prior_end = accents[-1]["end"] if accents else 0
            if black_flashes and frame > prior_end:
                gap_start = max(prior_end, frame - accent_frames)
                accents.append({"effect": "black_flash", "start": gap_start,
                                "end": frame, "cue_strength": score})
            if not usable:
                continue
            active = next((row["source"] for row in plan["tracks"]["V2"]
                           if row["start"] <= frame < row["end"]), None)
            choices = [clip for clip in usable if clip["path"] != active] or usable
            clip = choices[i % len(choices)]
            first = int(clip.get("usable_start", 0))
            last = int(clip.get("usable_end", clip["frames"]))
            if not 0 <= first < last <= int(clip["frames"]):
                raise ValueError("Invalid usable accent interval")
            boundary = total
            if i+1 < len(ordered):
                next_cue = ordered[i+1][0]
                boundary = max(frame+1, next_cue - (accent_frames if black_flashes else 0))
            length = min(length_limit, last-first, boundary-frame, total-frame)
            if length < 1:
                continue
            span = last-first-length
            source_start = first + ((i * length) % (span+1))
            accents.append({"effect": "performance_accent", "source": clip["path"],
                            "start": frame, "end": frame+length,
                            "source_start": source_start, "source_end": source_start+length,
                            "fade_in_frames": 0, "fade_out_frames": 0,
                            "cue_strength": score})

    return plan

def build_checkpoint_editorial_plan(run_directory, *, repository=None, **options):
    """Plan a completed Phase 4 run from receipts only; never decode footage."""
    import json
    import math
    from pathlib import Path

    root = Path(run_directory).resolve()
    repo = Path(repository).resolve() if repository else root

    def read(path):
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(value, dict):
            raise ValueError(f"Expected JSON object: {path}")
        return value

    def file_path(value):
        path = Path(value)
        path = (path if path.is_absolute() else repo / path).resolve()
        if not path.is_file():
            raise ValueError(f"Missing recorded file: {path}")
        return path

    manifest = read(root / "manifest.json")
    config = manifest["config"]
    status = read(root / "status.json")
    if status.get("state") not in {"complete", "complete_draft"}:
        raise ValueError("Only completed GTRG runs can be edited")
    export = status["export"]
    fps = config["fps"]
    windows = config["windows"]
    if not windows or status.get("completed_scenes") != len(windows):
        raise ValueError("Incomplete checkpoint sequence")
    total = windows[-1]["end"]
    base = file_path(export["path"])
    if (base.parent != root or base.name not in {"continuous.mp4", "continuous-draft.mp4"}
            or export["frames"] != total or export["fps"] != fps):
        raise ValueError("Export differs from master timeline")
    audio = file_path(config["inputs"]["audio"])
    markers = {"audio_path": str(audio), "tap_accent_candidates": [], "beat_grid": []}
    overlays = []
    provenance = []
    cursor = 0

    for index, window in enumerate(windows, 1):
        count = window["count"]
        if (window["index"] != index or window["start"] != cursor
                or count <= 0 or window["end"] != cursor + count):
            raise ValueError("Invalid checkpoint timeline")
        directory = root / f"scene_{index:03}"
        row = read(directory / "accepted.json")
        if row["key"] != manifest["key"] or row["window"] != window:
            raise ValueError("Checkpoint belongs to another run")
        clip = file_path(directory / "scene.mkv")
        if clip.parent != directory or not row.get("hashes", {}).get("scene.mkv"):
            raise ValueError("Missing checkpoint provenance")
        overlays.append({"path": str(clip), "frames": count})
        source = read(file_path(row["source_plan"]))
        results = source.get("results", [])
        # Phase 4 plans exactly one scene per worker, on the absolute master clock.
        if len(results) != 1:
            raise ValueError("Expected one scene in checkpoint source plan")
        item = results[0]
        start, end = window["start"] / fps, window["end"] / fps
        scene = item["scene"]
        if (abs(float(scene["start"]) - start) > 0.001
                or abs(float(scene["end"]) - end) > 0.001):
            raise ValueError("Source plan differs from checkpoint timeline")

        def append_cues(rows, key, destination):
            for cue in rows:
                t, score = float(cue["time"]), float(cue[key])
                if not math.isfinite(t) or not math.isfinite(score) or score < 0:
                    raise ValueError("Invalid recorded cue")
                if start <= t < end:
                    markers[destination].append({"time": t, key: score})

        raw = source.get("editorial_audio_markers")
        if raw is not None:
            if file_path(raw["audio_path"]) != audio:
                raise ValueError("Audio marker source differs from master soundtrack")
            append_cues(raw.get("tap_accent_candidates", []), "tap_score", "tap_accent_candidates")
            append_cues(raw.get("beat_grid", []), "percussive_strength", "beat_grid")
            marker_source = "preserved_audio_markers"
        else:
            tap = item.get("tap_sync")
            if not isinstance(tap, dict) or "primary_sync_targets_relative_seconds" not in tap:
                raise ValueError("Checkpoint has no recorded editorial cues; provide manual markers")
            # Legacy plans store selected relative targets, not raw onset scores.
            targets = tap["primary_sync_targets_relative_seconds"]
            rows = [{"time": start + float(t), "tap_score": 1.0} for t in targets]
            append_cues(rows, "tap_score", "tap_accent_candidates")
            marker_source = "legacy_selected_targets_unweighted"
        provenance.append({"scene": index, "marker_source": marker_source,
                           "quality_status": row.get("quality_status", "unknown"),
                           "source_plan": row["source_plan"]})
        cursor = window["end"]

    plan = build_editorial_plan(
        {"path": str(base), "frames": total}, overlays, markers,
        duration=Fraction(total, fps), fps=fps, audio_start=0.0, **options,
    )
    plan["checkpoint_provenance"] = provenance
    plan["run_directory"] = str(root)
    plan["source_quality_status"] = status.get("quality_status", export.get("quality_status", "unknown"))
    plan["media_decoded"] = False
    return plan

