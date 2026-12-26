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
):
    if not isinstance(fps, int) or not 1 <= fps <= 60:
        raise ValueError("Invalid FPS")
    if not 0 <= sensitivity <= 1:
        raise ValueError("Invalid sensitivity")
    if min(duration, overlay_seconds) <= 0:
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

    candidates = markers.get("tap_accent_candidates") or []
    score_key = "tap_score"

    if not candidates:
        candidates = markers.get("beat_grid") or []
        score_key = "percussive_strength"

    peak = max(
        (float(c.get(score_key, 0)) for c in candidates),
        default=0,
    )

    cues = {}

    if peak > 0:
        for cue in candidates:
            score = float(cue.get(score_key, 0)) / peak
            relative = float(cue["time"]) - audio_start

            if relative < 0 or relative >= duration:
                continue

            frame = frame_at(relative, fps)

            if frame >= total or score < sensitivity:
                continue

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

        if black_flashes:
            accents = plan["tracks"]["V3"]

            if not accents or frame >= accents[-1]["end"]:
                accents.append({
                    "effect": "black_flash",
                    "start": frame,
                    "end": min(total, frame + accent_frames),
                    "cue_strength": score,
                })

    return plan
