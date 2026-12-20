from __future__ import annotations

from pathlib import Path
import argparse
import json
import hashlib

try:
    from .ltx_run_state import get_active_manifest
    from .asmo_negative_prompt_memory import update_negative_prompt_memory_from_feedback
    from .ltx_feature_extractor import extract_from_state, write_features_jsonl
    from .ltx_feedback_analyzer import build_feedback_packet
    from .ltx_policy_store import update_policy_from_feedback
    from .ltx_visual_critic import build_visual_critic_report
    from .ltx_strategy_scorer import score_strategies
    from .asmo_memory_bank import update_memory_from_active_state
    from .ltx_next_scene_planner import build_next_plan, validate_adaptive_plan, validate_negative_plan_input
except ImportError:
    from ltx_run_state import get_active_manifest
    from asmo_negative_prompt_memory import update_negative_prompt_memory_from_feedback
    from ltx_feature_extractor import extract_from_state, write_features_jsonl
    from ltx_feedback_analyzer import build_feedback_packet
    from ltx_policy_store import update_policy_from_feedback
    from ltx_visual_critic import build_visual_critic_report
    from ltx_strategy_scorer import score_strategies
    from asmo_memory_bank import update_memory_from_active_state
    from ltx_next_scene_planner import build_next_plan, validate_adaptive_plan, validate_negative_plan_input


AUDIO_EXTENSIONS = {".wav", ".flac", ".aiff", ".aif", ".mp3", ".ogg", ".m4a", ".aac"}
LOSSLESS_EXTENSIONS = {".wav", ".flac", ".aiff", ".aif"}
DEFAULT_AUDIO_DIR = Path("inputs/audio")


def read_json(path: Path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, data) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def validate_plan_has_results(plan: dict, plan_json: Path) -> None:
    if not isinstance(plan, dict):
        raise ValueError(f"Plan is not a JSON object: {plan_json}")
    results = plan.get("results")
    if not isinstance(results, list) or not results:
        raise ValueError(
            "Input plan has no scene results. Regenerate the base LTX plan before running the intelligence loop. "
            f"Plan path: {plan_json}"
        )


def audio_rank(path: Path) -> tuple[int, float, str]:
    suffix = path.suffix.lower()
    quality_rank = 0 if suffix in LOSSLESS_EXTENSIONS else 1
    try:
        mtime = path.stat().st_mtime
    except FileNotFoundError:
        mtime = 0.0
    return quality_rank, -mtime, path.name.lower()


def discover_audio_files(audio_dir: Path = DEFAULT_AUDIO_DIR) -> list[Path]:
    audio_dir = Path(audio_dir)
    if not audio_dir.exists():
        return []
    candidates = [p for p in audio_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS]
    return sorted(candidates, key=audio_rank)


def resolve_audio_path(audio: Path | None, plan: dict, audio_dir: Path = DEFAULT_AUDIO_DIR) -> tuple[Path | None, dict]:
    meta = {"method": None, "requested_audio": str(audio) if audio else None, "audio_dir": str(audio_dir)}
    if audio:
        audio = Path(audio)
        if audio.exists():
            meta["method"] = "explicit_audio"
            return audio, meta
        meta["explicit_audio_missing"] = str(audio)
    for item in plan.get("results", []) if isinstance(plan, dict) else []:
        candidate = item.get("source_audio_path")
        if candidate and Path(candidate).exists():
            meta["method"] = "plan_source_audio"
            return Path(candidate), meta
    candidate = plan.get("source_audio_path") if isinstance(plan, dict) else None
    if candidate and Path(candidate).exists():
        meta["method"] = "plan_root_source_audio"
        return Path(candidate), meta
    discovered = discover_audio_files(audio_dir)
    meta["discovered_audio_count"] = len(discovered)
    meta["discovered_audio_files"] = [str(p) for p in discovered[:10]]
    if discovered:
        meta["method"] = "auto_discovered_audio_dir"
        return discovered[0], meta
    meta["method"] = "none_found"
    return None, meta


def apply_observation_once(state_root: Path, stage: str, evidence: dict, action, *,
                           record_result: bool = False) -> dict:
    """Guard exact integrated-loop replays; interrupted writes require review."""
    if not evidence.get("session_id"):
        raise ValueError("Learning updates require an active session identity")
    encoded = json.dumps(evidence, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    fingerprint = hashlib.sha256(encoded).hexdigest()
    path = Path(state_root) / "learning_receipts" / stage / (fingerprint + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt = {"version": 1, "stage": stage, "evidence_sha256": fingerprint,
               "session_id": evidence["session_id"], "status": "started"}
    try:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2)
    except FileExistsError:
        previous = read_json(path)
        if not isinstance(previous, dict) or previous.get("status") != "complete":
            raise RuntimeError(f"Unresolved learning receipt; inspect before retry: {path}")
        if any(previous.get(key) != receipt[key] for key in
               ("version", "stage", "evidence_sha256", "session_id")):
            raise RuntimeError(f"Invalid learning receipt: {path}")
        return {**previous.get("result", {}), "status": "skipped_exact_replay", "receipt": str(path)}
    # Do not remove a started receipt after errors: writes may have partially succeeded.
    result = action()
    if record_result:
        receipt["result"] = result
    receipt["status"] = "complete"
    write_json(path, receipt)
    return {**receipt.get("result", {}), "status": "complete", "receipt": str(path)}


def run_intelligence_loop(
    plan_json: Path,
    state_root: Path,
    output_plan: Path,
    audio: Path | None = None,
    audio_dir: Path = DEFAULT_AUDIO_DIR,
    external_critic_json: Path | None = None,
    update_policy: bool = True,
    update_memory: bool = True,
    require_audio: bool = False,
) -> dict:
    plan_json = Path(plan_json)
    state_root = Path(state_root)
    output_plan = Path(output_plan)

    summary = {
        "status": "running",
        "plan_json": str(plan_json),
        "state_root": str(state_root),
        "output_plan": str(output_plan),
        "steps": [],
        "warnings": [],
    }

    plan = read_json(plan_json, default={}) or {}
    validate_plan_has_results(plan, plan_json)
    validate_adaptive_plan(plan)
    validate_negative_plan_input(plan)

    resolved_audio, audio_meta = resolve_audio_path(audio, plan, audio_dir=Path(audio_dir))
    summary["audio_resolution"] = audio_meta
    if audio_meta.get("explicit_audio_missing"):
        summary["warnings"].append({
            "warning": "explicit_audio_path_missing",
            "path": audio_meta["explicit_audio_missing"],
            "action": audio_meta.get("method"),
        })
    if require_audio and not resolved_audio:
        raise FileNotFoundError(f"No usable audio file found. Explicit audio={audio}; audio_dir={audio_dir}; plan_json={plan_json}")
    if resolved_audio:
        if __package__:
            from .audio_analysis_upgrade import analyze_beat_grid, score_scene_boundaries
        else:
            from audio_analysis_upgrade import analyze_beat_grid, score_scene_boundaries
        audio_report = analyze_beat_grid(resolved_audio)
        audio_report["scene_boundary_report"] = score_scene_boundaries(plan, audio_report)
        audio_out = state_root / "active" / "features" / "audio_analysis_upgrade.json"
        write_json(audio_out, audio_report)
        summary["steps"].append({"step": "audio_analysis", "input_audio": str(resolved_audio), "selection_method": audio_meta.get("method"), "output": str(audio_out), "beat_confidence": audio_report.get("beat_confidence")})
    else:
        summary["steps"].append({"step": "audio_analysis", "status": "skipped_no_audio_found"})

    features = extract_from_state(state_root)
    features_out = write_features_jsonl(state_root, features)
    summary["steps"].append({"step": "feature_extraction", "output": str(features_out), "feature_count": len(features)})
    visual_report = build_visual_critic_report(state_root, external_critic_json=external_critic_json)
    summary["steps"].append({"step": "visual_critic", "scene_count": visual_report.get("scene_count")})
    if update_policy or update_memory:
        get_active_manifest(state_root)
    feedback_packet = build_feedback_packet(state_root, persist_policy_defaults=False)
    # Exclude policy-dependent global rankings and generated timestamps from the replay identity.
    observation = {"session_id": feedback_packet.get("session_id"),
                   "scene_feedback": feedback_packet.get("scene_feedback", []),
                   "result_file_hashes": {
                       path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in sorted((state_root / "active" / "scene_returns").glob("scene_*_result.json"))
                   }}
    summary["steps"].append({"step": "feedback_packet", "scene_count": feedback_packet.get("summary", {}).get("scene_count")})
    if update_policy:
        receipt = apply_observation_once(state_root, "policy", observation,
                                         lambda: update_policy_from_feedback(state_root, feedback_packet))
        summary["steps"].append({"step": "policy_update", **receipt})
    strategy_scores = score_strategies(state_root)
    summary["steps"].append({"step": "strategy_scoring", "top_strategy": strategy_scores.get("ranked", [{}])[0].get("name") if strategy_scores.get("ranked") else None})
    negative_summary = {"status": "skipped_updates_disabled"}
    if update_memory:
        memory_evidence = dict(observation, visual_report=visual_report)
        receipt = apply_observation_once(state_root, "memory", memory_evidence,
                                         lambda: update_memory_from_active_state(state_root))
        summary["steps"].append({"step": "memory_bank_update", **receipt})
        negative_summary = apply_observation_once(
            state_root, "negative_memory", observation,
            lambda: update_negative_prompt_memory_from_feedback(state_root, feedback_packet),
            record_result=True)
        summary["steps"].append({"step": "negative_memory_update", **negative_summary})
    next_plan = build_next_plan(plan_json, state_root, output_plan,
                                update_negative_memory=False, negative_summary=negative_summary)
    summary["steps"].append({"step": "next_plan", "output": str(output_plan), "scene_count": len(next_plan.get("results", []))})
    summary["status"] = "complete"
    loop_summary_path = state_root / "active" / "feedback" / "intelligence_loop_summary.json"
    write_json(loop_summary_path, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run integrated LTX-ASMO intelligence loop on the active state.")
    parser.add_argument("--plan-json", required=True)
    parser.add_argument("--state-root", default="outputs/ltx_video_run/_state")
    parser.add_argument("--output-plan", default="outputs/ltx_video_run/holy_cheeks_ltx_plan_next.json")
    parser.add_argument("--audio", default=None)
    parser.add_argument("--audio-dir", default=str(DEFAULT_AUDIO_DIR), help="Folder scanned when --audio is omitted or missing.")
    parser.add_argument("--external-critic-json", default=None)
    parser.add_argument("--no-policy-update", action="store_true")
    parser.add_argument("--no-memory-update", action="store_true")
    parser.add_argument("--require-audio", action="store_true", help="Fail if no explicit, plan-derived, or auto-discovered audio file can be found.")
    args = parser.parse_args()
    summary = run_intelligence_loop(
        plan_json=Path(args.plan_json),
        state_root=Path(args.state_root),
        output_plan=Path(args.output_plan),
        audio=Path(args.audio) if args.audio else None,
        audio_dir=Path(args.audio_dir),
        external_critic_json=Path(args.external_critic_json) if args.external_critic_json else None,
        update_policy=not args.no_policy_update,
        update_memory=not args.no_memory_update,
        require_audio=args.require_audio,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
