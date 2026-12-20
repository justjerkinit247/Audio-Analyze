from __future__ import annotations

from pathlib import Path
import argparse
import json

try:
    from .ltx_feature_extractor import normalize_score as _normalize_score
except ImportError:
    from ltx_feature_extractor import normalize_score as _normalize_score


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


def normalize_score(value, default=None):
    return _normalize_score(value, default)


def score_with_source(external, human):
    score = normalize_score(external)
    if score is not None:
        return round(score, 3), "external_critic_report"
    score = normalize_score(human)
    if score is not None:
        return round(score, 3), "human_scorecard"
    return None, "missing"


def load_scorecard(state_root: Path) -> dict:
    return read_json(Path(state_root) / "active" / "review" / "human_scorecard.json", default={}) or {}


def score_for_scene(scorecard: dict, scene_id: int) -> dict:
    for key in (f"scene_{scene_id:02d}", f"scene_{scene_id}", str(scene_id)):
        if key in scorecard:
            return scorecard[key] or {}
    return {}


def build_visual_critic_report(state_root: Path, external_critic_json: Path | None = None) -> dict:
    state_root = Path(state_root)
    scorecard = load_scorecard(state_root)
    external = read_json(external_critic_json, default={}) if external_critic_json else {}
    scenes = []
    for result_path in sorted((state_root / "active" / "scene_returns").glob("scene_*_result.json")):
        result = read_json(result_path, default={}) or {}
        scene_id = int(result.get("clip_index") or 0)
        human = score_for_scene(scorecard, scene_id)
        external_scene = (external or {}).get(f"scene_{scene_id:02d}", {}) if isinstance(external, dict) else {}
        if not isinstance(external_scene, dict):
            external_scene = {}
        human_fields = {
            "prompt_match": "prompt_obedience",
            "motion_readability": "motion_match",
            "camera_match": "camera_match",
            "seed_fidelity": "seed_fidelity",
            "continuity": "continuity",
        }
        pairs = {
            metric: score_with_source(external_scene.get(metric), human.get(human_key))
            for metric, human_key in human_fields.items()
        }
        scores = {metric: pair[0] for metric, pair in pairs.items()}
        evidence = {metric: pair[1] for metric, pair in pairs.items()}
        flags = []
        for metric, threshold, flag in (
            ("camera_match", 0.6, "camera_problem"),
            ("motion_readability", 0.6, "motion_not_readable"),
            ("prompt_match", 0.6, "prompt_mismatch"),
            ("seed_fidelity", 0.65, "seed_drift"),
            ("continuity", 0.65, "continuity_problem"),
        ):
            if scores[metric] is not None and scores[metric] < threshold:
                flags.append(flag)
        if all(scores[m] is not None and scores[m] >= 0.78
               for m in ("prompt_match", "motion_readability", "camera_match")):
            flags.append("winning_visual_pattern")
        scenes.append({
            "scene_id": scene_id,
            "source_result": str(result_path),
            "visual_scores": scores,
            "score_evidence": evidence,
            "detected_flags": flags,
            "notes": external_scene.get("notes") or human.get("notes"),
            "external_critic_used": "external_critic_report" in evidence.values(),
        })
    report = {"scene_count": len(scenes), "scenes": scenes}
    write_json(state_root / "active" / "critic" / "visual_critic_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description="Build optional visual critic report for the active LTX session.")
    parser.add_argument("--state-root", default="outputs/ltx_video_run/_state")
    parser.add_argument("--external-critic-json", default=None)
    args = parser.parse_args()
    report = build_visual_critic_report(Path(args.state_root), Path(args.external_critic_json) if args.external_critic_json else None)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

