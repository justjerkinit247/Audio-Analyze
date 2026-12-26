from __future__ import annotations

from pathlib import Path
import argparse
import json
import math

try:
    from .ltx_policy_store import TRUSTED_SCORE_SOURCES, _score_source, _valid_numeric_score
except ImportError:
    from ltx_policy_store import TRUSTED_SCORE_SOURCES, _score_source, _valid_numeric_score


EVIDENCE_VERSION = 1
STRATEGY_REQUIREMENTS = {
    "simple_downbeat_locked_choreo": ("beat_sync", "motion_intent_match"),
    "camera_follows_motion": ("camera_intent_match", "visual_quality"),
    "prompt_compressed_motion_first": ("prompt_obedience", "prompt_length_chars", "conflict_directive_count"),
    "cinematic_detail_rich": ("visual_quality", "prompt_obedience", "prompt_length_chars"),
    "single_camera_move": ("camera_intent_match", "camera_directive_count"),
    "movement_simplicity": ("motion_intent_match", "motion_directive_count"),
    "seed_fidelity_priority": ("seed_fidelity", "continuity"),
}
VISUAL_SOURCES = TRUSTED_SCORE_SOURCES | {"external_critic_report"}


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


def read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def clamp(value: float, low=0.0, high=1.0) -> float:
    return max(low, min(high, float(value)))


def avg(values, default=None):
    vals = [float(v) for v in values
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]
    return sum(vals) / len(vals) if vals else default


def _feature_value(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
        return float(value)
    return None


def verified_strategy(item):
    """Reject old/default/partial scores even when memory is updated separately."""
    if not isinstance(item, dict):
        return False
    required = STRATEGY_REQUIREMENTS.get(item.get("name"))
    counts = item.get("evidence_counts")
    return bool(required and item.get("evidence_version") == EVIDENCE_VERSION
                and item.get("status") == "scored"
                and _valid_numeric_score(item.get("score")) is not None
                and isinstance(counts, dict)
                and all(type(counts.get(metric)) is int and counts[metric] > 0 for metric in required))


def score_strategies(state_root: Path) -> dict:
    state_root = Path(state_root)
    features = read_jsonl(state_root / "active" / "features" / "scene_features.jsonl")
    visual = read_json(state_root / "active" / "critic" / "visual_critic_report.json", default={}) or {}
    feedback = read_json(state_root / "active" / "feedback" / "feedback_packet.json", default={}) or {}
    critic_scenes = visual.get("scenes", []) if isinstance(visual, dict) else []
    scene_feedback = feedback.get("scene_feedback", []) if isinstance(feedback, dict) else []

    # Only compare metrics belonging to the same explicitly reviewed scene.
    by_clip = {str(f.get("clip_index")): f for f in features if f.get("clip_index") is not None}
    observations = {}
    for scene in scene_feedback:
        if scene.get("scene_id") is None:
            continue
        key = str(scene["scene_id"])
        values = observations.setdefault(key, {})
        for metric in ("beat_sync", "motion_intent_match", "camera_intent_match", "prompt_obedience", "visual_quality"):
            if _score_source(scene, metric) in TRUSTED_SCORE_SOURCES:
                score = _valid_numeric_score((scene.get("scores") or {}).get(metric))
                if score is not None:
                    values[metric] = score
        for metric in ("prompt_length_chars", "conflict_directive_count", "camera_directive_count", "motion_directive_count"):
            value = _feature_value(by_clip.get(key, {}).get(metric))
            if value is not None:
                values[metric] = value
    for scene in critic_scenes:
        if scene.get("scene_id") is None:
            continue
        values = observations.setdefault(str(scene["scene_id"]), {})
        for metric in ("seed_fidelity", "continuity"):
            if _score_source(scene, metric) in VISUAL_SOURCES:
                score = _valid_numeric_score((scene.get("visual_scores") or {}).get(metric))
                if score is not None:
                    values[metric] = score

    formulas = {
        "simple_downbeat_locked_choreo": (lambda beat, motion: beat * 0.70 + motion * 0.30, "Rewards beat sync and motion-intent match."),
        "camera_follows_motion": (lambda camera, visual: camera * 0.75 + visual * 0.25, "Rewards camera intent match and visual quality."),
        "prompt_compressed_motion_first": (lambda obedience, length, conflict: obedience * 0.55 + (1.0 - min(length / 5000.0, 1.0)) * 0.30 + (1.0 - min(conflict, 1.0)) * 0.15, "Rewards prompt obedience, shorter prompts, and fewer conflicts."),
        "cinematic_detail_rich": (lambda visual, obedience, length: visual * 0.60 + obedience * 0.40 - (0.12 if length > 4300 else 0.0), "Useful only when rich prompts still obey well."),
        "single_camera_move": (lambda camera, count: camera * 0.70 + (1.0 - min(count / 14.0, 1.0)) * 0.30, "Rewards camera match and fewer competing camera instructions."),
        "movement_simplicity": (lambda motion, count: motion * 0.70 + (1.0 - min(count / 18.0, 1.0)) * 0.30, "Rewards motion match and fewer competing movement instructions."),
        "seed_fidelity_priority": (lambda seed, continuity: seed * 0.70 + continuity * 0.30, "Rewards seed-image consistency and continuity."),
    }
    scores = {}
    for name, (formula, reason) in formulas.items():
        required = STRATEGY_REQUIREMENTS[name]
        complete = [v for v in observations.values() if all(m in v for m in required)]
        score = avg([clamp(formula(*(v[m] for m in required))) for v in complete])
        scores[name] = {
            "score": round(score, 3) if score is not None else None,
            "status": "scored" if score is not None else "unscored",
            "evidence_version": EVIDENCE_VERSION,
            "evidence_counts": {m: len(complete) for m in required},
            "reason": reason,
        }
    ranked = sorted(
        ({"name": name, **row} for name, row in scores.items() if row["status"] == "scored"),
        key=lambda row: row["score"], reverse=True,
    )
    result = {"evidence_version": EVIDENCE_VERSION, "strategies": scores, "ranked": ranked}
    write_json(state_root / "active" / "feedback" / "strategy_scores.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Score LTX-ASMO strategies from active session evidence.")
    parser.add_argument("--state-root", default="outputs/ltx_video_run/_state")
    args = parser.parse_args()
    print(json.dumps(score_strategies(Path(args.state_root)), indent=2))


if __name__ == "__main__":
    main()

