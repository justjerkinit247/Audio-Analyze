"""Offline single-person 2D motion observation pilot; never writes learning state."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

OBSERVER_VERSION = 1
MIN_CONFIDENCE = 0.70
MIN_COVERAGE = 0.85
MIN_FPS = 20
MAX_FRAMES = 1800
MAX_SECONDS = 30
WINDOW = 0.18
TOLERANCE = 0.08
LANDMARKS = dict(left_shoulder=11, right_shoulder=12, left_hip=23, right_hip=24,
                 left_knee=25, right_knee=26, left_ankle=27, right_ankle=28)
# Pilot event definitions, not human-calibrated score thresholds.
METRICS = dict(left_knee_flexion_deg=8.0, right_knee_flexion_deg=8.0,
               pelvis_drop_torso=0.08, pelvis_left_shift_torso=0.08,
               pelvis_right_shift_torso=0.08, hip_line_tilt_abs_deg=5.0)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _point(points, name, aspect):
    point = points.get(name)
    if not isinstance(point, dict):
        return None
    x, y, visibility, presence = (point.get(k) for k in ("x", "y", "visibility", "presence"))
    if not all(_finite(v) and 0 <= v <= 1 for v in (x, y, visibility, presence)):
        return None
    if min(visibility, presence) < MIN_CONFIDENCE:
        return None
    # Coordinates in image-height units: avoids aspect-ratio distortion.
    return x * aspect, y


def _mid(a, b):
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def _flexion(hip, knee, ankle):
    u = hip[0] - knee[0], hip[1] - knee[1]
    v = ankle[0] - knee[0], ankle[1] - knee[1]
    a, b = math.hypot(*u), math.hypot(*v)
    if min(a, b) < 0.005:
        return None
    cosine = max(-1.0, min(1.0, (u[0]*v[0] + u[1]*v[1]) / (a*b)))
    return 180.0 - math.degrees(math.acos(cosine))


def frame_features(points, width, height):
    """Appearance-relative 2D proxies; no inference of true depth or 3D rotation."""
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError("Invalid frame dimensions")
    if not isinstance(points, dict):
        raise ValueError("Landmarks must be a mapping")
    p = {k: _point(points, k, width/height) for k in LANDMARKS}
    out = dict.fromkeys(METRICS)
    for side in ("left", "right"):
        joints = [p[f"{side}_{j}"] for j in ("hip", "knee", "ankle")]
        if all(v is not None for v in joints):
            out[f"{side}_knee_flexion_deg"] = _flexion(*joints)
    hips = p["left_hip"], p["right_hip"]
    if all(v is not None for v in hips):
        dx, dy = hips[1][0] - hips[0][0], hips[1][1] - hips[0][1]
        if math.hypot(dx, dy) >= 0.015:
            out["hip_line_tilt_abs_deg"] = math.degrees(math.atan2(abs(dy), abs(dx)))
        shoulders = p["left_shoulder"], p["right_shoulder"]
        ankles = p["left_ankle"], p["right_ankle"]
        if all(v is not None for v in (*shoulders, *ankles)):
            pelvis, shoulder, feet = _mid(*hips), _mid(*shoulders), _mid(*ankles)
            torso = math.dist(pelvis, shoulder)
            if torso >= 0.04:
                # Relative to feet and torso scale, so pure image translation
                # or isotropic zoom does not manufacture a pelvis event.
                out["pelvis_drop_torso"] = (pelvis[1] - feet[1]) / torso
                out["pelvis_right_shift_torso"] = (pelvis[0] - feet[0]) / torso
                out["pelvis_left_shift_torso"] = -out["pelvis_right_shift_torso"]
    return out


def _events(times, values, threshold):
    """Local maxima with two-sided prominence, no extrapolation across gaps."""
    candidates = []
    for i in range(1, len(times)-1):
        value = values[i]
        if value is None:
            continue
        # Represent a contiguous plateau once at its midpoint.
        if values[i-1] == value:
            continue
        j = i
        while j + 1 < len(times) and values[j+1] == value:
            j += 1
        if j+1 >= len(times) or values[i-1] is None or values[j+1] is None:
            continue
        if value <= values[i-1] or value <= values[j+1]:
            continue
        left = i
        right = j
        while left > 0 and times[i] - times[left] < WINDOW:
            left -= 1
        while right+1 < len(times) and times[right] - times[j] < WINDOW:
            right += 1
        if times[i]-times[left] < WINDOW or times[right]-times[j] < WINDOW:
            continue
        region = values[left:right+1]
        if any(v is None for v in region) or any(
                times[k+1]-times[k] > 0.10 for k in range(left, right)):
            continue
        prominence = min(value - min(values[left:i]), value - min(values[j+1:right+1]))
        if prominence >= threshold:
            candidates.append(((times[i]+times[j])/2, prominence))
    # Keep strong peaks first, with an independent minimum separation.
    selected = []
    for time, prominence in sorted(candidates, key=lambda e: (-e[1], e[0])):
        if all(abs(time - other[0]) >= 0.20 for other in selected):
            selected.append((time, prominence))
    return [dict(time_seconds=t, local_prominence=p) for t, p in sorted(selected)]


def _pair(cues, events):
    """Maximum-cardinality one-to-one ordered matching, then least timing error."""
    # Inputs are bounded below; avoid recursive stack limits.
    n, m = len(cues), len(events)
    scores = [[(0, 0.0)]*(m+1) for _ in range(n+1)]
    action = [[None]*(m+1) for _ in range(n+1)]
    for i in range(n-1, -1, -1):
        for j in range(m-1, -1, -1):
            options = [(scores[i+1][j], "cue"), (scores[i][j+1], "event")]
            offset = events[j] - cues[i]
            if abs(offset) <= TOLERANCE + 1e-9:
                count, neg_error = scores[i+1][j+1]
                options.append(((count+1, neg_error-abs(offset)), "pair"))
            scores[i][j], action[i][j] = max(options, key=lambda a:a[0])
    i = j = 0
    pairs = []
    while i < n and j < m:
        step = action[i][j]
        if step == "pair":
            pairs.append(dict(cue=cues[i], event=events[j], offset_seconds=events[j]-cues[i]))
            i += 1
            j += 1
        elif step == "cue":
            i += 1
        else:
            j += 1
    return dict(matches=len(pairs), precision=len(pairs)/m if m else 0.0,
                recall=len(pairs)/n, pairs=pairs,
                median_absolute_offset_seconds=median(abs(p["offset_seconds"]) for p in pairs) if pairs else None,
                missed_cues=[c for c in cues if c not in {p["cue"] for p in pairs}],
                extra_events=[e for e in events if e not in {p["event"] for p in pairs}])


def analyze_trace(frames, width, height, cues=None):
    """Analyze all supplied timestamped frames; no global ASMO state or scoring gate."""
    frame_features({}, width, height)
    if not isinstance(frames, list) or not 2 <= len(frames) <= MAX_FRAMES:
        raise ValueError("Expected 2–1800 timestamped frames")
    times = [f["time_seconds"] for f in frames]
    if (not all(_finite(t) for t in times) or times[0] != 0
            or times[-1] > MAX_SECONDS or any(b <= a for a, b in zip(times, times[1:]))):
        raise ValueError("Expected strictly increasing clip-relative timestamps from zero, at most 30 seconds")
    if cues is None:
        cues = {}
    if not isinstance(cues, dict) or set(cues) - set(METRICS):
        raise ValueError("Unknown body-motion cue metric")
    for seq in cues.values():
        if (not isinstance(seq, list) or len(seq)>150 or not all(_finite(v) and 0 < v < times[-1] for v in seq)
                or any(b <= a for a,b in zip(seq,seq[1:]))):
            raise ValueError("Cue times must be unique, increasing, and inside the observed clip")
    if any(type(f["pose_count"]) is not int or f["pose_count"] < 0 for f in frames):
        raise ValueError("Invalid pose count")
    features = [frame_features(f["landmarks"], width, height) if f["pose_count"] == 1
                else dict.fromkeys(METRICS) for f in frames]
    gaps = [b-a for a,b in zip(times,times[1:])]
    fps = 1/median(gaps)
    result = {}
    for name, threshold in METRICS.items():
        values = [f[name] for f in features]
        valid = [v for v in values if v is not None]
        coverage = len(valid)/len(times)
        events = None
        reasons = []
        if coverage < MIN_COVERAGE:
            reasons.append("insufficient_landmark_coverage")
        if fps + 1e-8 < MIN_FPS or max(gaps) > 0.10:
            reasons.append("insufficient_temporal_resolution")
        if times[-1] < 2*WINDOW:
            reasons.append("clip_too_short")
        if not reasons:
            events = _events(times, values, threshold)
        timing = None
        cue_seq = cues.get(name, [])
        if events is not None and cue_seq:
            # Unknown measurements near a planned accent must not be scored as
            # a missed (or successful) gesture.
            if all(WINDOW+TOLERANCE <= c <= times[-1]-WINDOW-TOLERANCE and
                   all(v is not None for t,v in zip(times,values)
                       if abs(t-c) <= WINDOW+TOLERANCE) for c in cue_seq):
                timing = _pair(cue_seq, [e["time_seconds"] for e in events])
            else:
                reasons.append("cue_near_boundary_or_unobserved")
        result[name] = dict(status="screened" if events is not None else "inconclusive",
                            coverage=coverage, valid_frames=len(valid), event_threshold=threshold,
                            reasons=reasons, events=events, timing_screen=timing,
                            value_range=[min(valid),max(valid)] if valid else None,
                            values=values)
    return dict(observer_version=OBSERVER_VERSION, status="diagnostic_only",
                promotion_allowed=False, camera_compensation="relative_geometry_only",
                camera_and_identity_verified=False, audio_sync_verified=False,
                timestamps_seconds=times, median_effective_fps=fps,
                dimensions=[width,height], metrics=result,
                limitations=["2D projected geometry; no proven hip roll, depth, anatomy or identity",
                             "Uniform zoom/translation invariance does not exclude rotation, perspective or camera cuts",
                             "Cue timestamps are supplied, not extracted or audio-offset verified",
                             "Thresholds and event semantics uncalibrated; no automatic learning or release gate"])


def _digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def extract_video(video, model):
    """Optional CPU-only MediaPipe adapter; uses actual decoded frame PTS."""
    import av
    import mediapipe as mp
    opts = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model),
                                           delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=2, min_pose_detection_confidence=MIN_CONFIDENCE,
        min_pose_presence_confidence=MIN_CONFIDENCE, min_tracking_confidence=MIN_CONFIDENCE)
    frames = []
    origin = None
    last_ms = -1
    size = None
    with av.open(str(video)) as container, mp.tasks.vision.PoseLandmarker.create_from_options(opts) as detector:
        if len(container.streams.video) != 1:
            raise ValueError("Exactly one video stream required")
        for frame in container.decode(video=0):
            if frame.pts is None or frame.time_base is None or frame.is_corrupt:
                raise ValueError("Missing presentation timestamp or corrupt frame")
            timestamp = frame.pts * frame.time_base
            if origin is None:
                origin = timestamp
                size = (frame.width, frame.height)
            seconds = float(timestamp-origin)
            ms = round(seconds*1000)
            if ms <= last_ms or seconds > MAX_SECONDS or len(frames) >= MAX_FRAMES:
                raise ValueError("Non-monotonic timestamps or clip exceeds pilot limits")
            if (frame.width,frame.height) != size:
                raise ValueError("Changing frame dimensions")
            last_ms = ms
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame.to_ndarray(format="rgb24"))
            poses = detector.detect_for_video(image, ms).pose_landmarks
            points = {}
            if len(poses) == 1 and len(poses[0]) == 33:
                for name, index in LANDMARKS.items():
                    p = poses[0][index]
                    points[name] = dict(x=p.x,y=p.y,visibility=p.visibility,presence=p.presence)
            frames.append(dict(time_seconds=seconds, pose_count=len(poses), landmarks=points))
    if not frames:
        raise ValueError("Video has no decoded frames")
    return frames, size, {"mediapipe": getattr(mp,"__version__",None), "pyav": getattr(av,"__version__",None),
                          "first_video_pts_seconds": float(origin)}


def observe_video(video, model, cues=None):
    """Collect the same evidence for a standalone video or verified checkpoint."""
    video_hash, model_hash = _digest(video), _digest(model)
    frames, size, runtime = extract_video(video, model)
    if (_digest(video), _digest(model)) != (video_hash, model_hash):
        raise ValueError("Video or model changed during observation")
    report = analyze_trace(frames, *size, cues=cues)
    report["provenance"] = dict(video_sha256=video_hash, pose_model_sha256=model_hash,
                                observer_source_sha256=_digest(Path(__file__)), **runtime)
    return report


def _bound_file(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Missing or redirected GTRG artifact: " + str(relative))
    return path


def observe_completed_run(run_directory, model, scene_cues=None):
    """Read exact retained scene checkpoints of a completed Phase 4 run.

    No renderer, memory write, or score promotion. Cue maps are explicit
    body-part annotations, not inferred from generic beat timestamps.
    """
    root = Path(run_directory).resolve()
    manifest_path = _bound_file(root, "manifest.json")
    status_path = _bound_file(root, "status.json")
    manifest_bytes, status_bytes = manifest_path.read_bytes(), status_path.read_bytes()
    manifest, status = json.loads(manifest_bytes), json.loads(status_bytes)
    if status.get("state") not in {"complete", "complete_draft"}:
        raise ValueError("GTRG run is not complete")
    config = manifest["config"]
    windows = config["windows"]
    fps = config["fps"]
    if type(fps) is not int or not 1 <= fps <= 120 or not 1 <= len(windows) <= 20:
        raise ValueError("Invalid GTRG run timeline")
    if status.get("completed_scenes") != len(windows):
        raise ValueError("Incomplete GTRG checkpoint set")
    export = status["export"]
    export_path = _bound_file(root, Path(export["path"]).name)
    if (Path(export["path"]).resolve() != export_path or
            export_path.name not in {"continuous.mp4", "continuous-draft.mp4"} or
            _digest(export_path) != export["sha256"]):
        raise ValueError("GTRG export binding failed")
    if scene_cues is None:
        scene_cues = {}
    if not isinstance(scene_cues, dict) or set(scene_cues) - {str(i) for i in range(1,len(windows)+1)}:
        raise ValueError("Cue map must use explicit scene indices")
    receipts = []
    cursor = 0
    for i, window in enumerate(windows, 1):
        count = window["count"]
        if (window["index"] != i or window["start"] != cursor or
                type(count) is not int or count < 2 or window["end"] != cursor + count):
            raise ValueError("Invalid retained scene interval")
        cursor += count
        receipt_path = _bound_file(root, f"scene_{i:03}/accepted.json")
        receipt_bytes = receipt_path.read_bytes()
        receipt = json.loads(receipt_bytes)
        if receipt["key"] != manifest["key"] or receipt["window"] != window:
            raise ValueError("Checkpoint belongs to another run")
        video = _bound_file(root, f"scene_{i:03}/scene.mkv")
        anchor = _bound_file(root, f"scene_{i:03}/anchor.png")
        if (_digest(video) != receipt["hashes"]["scene.mkv"] or
                _digest(anchor) != receipt["hashes"]["anchor.png"]):
            raise ValueError("Checkpoint hash mismatch")
        quality = receipt.get("quality_status")
        if quality not in {"machine_accepted", "draft"}:
            raise ValueError("Unsupported checkpoint quality classification")
        receipts.append((window, receipt_path, receipt_bytes, video, anchor, receipt))
    if export["frames"] != cursor or export.get("fps") != fps:
        raise ValueError("Export frame count or FPS differs from the checkpoints")
    drafts = [w["index"] for w, _, _, _, _, r in receipts if r["quality_status"] == "draft"]
    expected = "draft" if drafts else "machine_accepted"
    if (status["state"] != ("complete_draft" if drafts else "complete") or
            status.get("quality_status") != expected or export.get("quality_status") != expected
            or export.get("draft_scenes") != drafts
            or export_path.name != ("continuous-draft.mp4" if drafts else "continuous.mp4")):
        raise ValueError("Run and checkpoint quality classifications disagree")
    model_hash = _digest(model)
    result = []
    for window, receipt_path, receipt_bytes, video, anchor, receipt in receipts:
        i = window["index"]
        observed = observe_video(video, model, scene_cues.get(str(i)))
        times = observed["timestamps_seconds"]
        if (len(times) != window["count"] or any(abs(t - j/fps) > .00051 for j,t in enumerate(times))):
            raise ValueError("Observed checkpoint clock differs from the retained timeline")
        if (observed["provenance"]["video_sha256"] != receipt["hashes"]["scene.mkv"] or
                observed["provenance"]["pose_model_sha256"] != model_hash):
            raise ValueError("Observation source binding failed")
        result.append(dict(scene=i, master_start_seconds=window["start"]/fps,
                           master_end_seconds=window["end"]/fps,
                           checkpoint_sha256=hashlib.sha256(receipt_bytes).hexdigest(),
                           quality_status=receipt["quality_status"], observation=observed))
    # Recheck every bound input after inference, including receipts and anchors.
    if (manifest_path.read_bytes() != manifest_bytes or status_path.read_bytes() != status_bytes
            or _digest(export_path) != export["sha256"] or _digest(model) != model_hash):
        raise ValueError("Completed run or model changed during observation")
    for _, path, receipt_bytes, video, anchor, receipt in receipts:
        if (path.read_bytes() != receipt_bytes or _digest(video) != receipt["hashes"]["scene.mkv"]
                or _digest(anchor) != receipt["hashes"]["anchor.png"]):
            raise ValueError("Checkpoint changed during observation")
    return dict(observer_version=OBSERVER_VERSION, status="diagnostic_only",
                promotion_allowed=False, run_state=status["state"], fps=fps,
                retained_frames=cursor, scenes=result,
                provenance=dict(manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                                status_sha256=hashlib.sha256(status_bytes).hexdigest(),
                                export_sha256=export["sha256"], pose_model_sha256=model_hash,
                                observer_source_sha256=_digest(Path(__file__))),
                limitations=["Per-scene 2D measurements; no proof of identity or scene-boundary continuity",
                             "Explicit body-part cue timestamps only; no audio sync certification",
                             "Draft checkpoints remain draft; not calibrated for policy promotion"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--run-directory", type=Path, help="Completed GTRG Phase 4 run")
    parser.add_argument("--pose-model", type=Path, required=True, help="Existing local Pose Landmarker .task asset")
    parser.add_argument("--cues", type=Path, help="Metric-to-times map, or scene-index to metric map for a run")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError("Refusing to overwrite existing observer report")
    cue_bytes = args.cues.read_bytes() if args.cues else None
    cues = json.loads(cue_bytes) if cue_bytes is not None else None
    report = (observe_completed_run(args.run_directory, args.pose_model, cues)
              if args.run_directory else observe_video(args.video, args.pose_model, cues))
    report["provenance"]["cues_sha256"] = hashlib.sha256(cue_bytes).hexdigest() if cue_bytes is not None else None
    payload = json.dumps(report, indent=2, allow_nan=False)+"\n"
    with args.out.open("x",encoding="utf-8") as stream:
        stream.write(payload)
    print(f"Diagnostic only: {args.out}")


if __name__=="__main__":
    main()
