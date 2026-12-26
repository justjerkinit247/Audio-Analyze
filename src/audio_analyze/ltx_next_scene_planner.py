from __future__ import annotations

from pathlib import Path
import argparse
import json

try:
    from .asmo_engine.feedback_adapter import ADAPTATION_POLICY, validate_adaptive_plan
    from .ltx_strategy_scorer import verified_strategy
    from .asmo_negative_prompt_memory import (
        NEGATIVE_MARKER,
        apply_negative_memory_to_plan_data,
        update_negative_prompt_memory_from_feedback,
        validate_negative_plan_input,
    )
except ImportError:
    from asmo_engine.feedback_adapter import ADAPTATION_POLICY, validate_adaptive_plan
    from ltx_strategy_scorer import verified_strategy
    from asmo_negative_prompt_memory import (
        NEGATIVE_MARKER,
        apply_negative_memory_to_plan_data,
        update_negative_prompt_memory_from_feedback,
        validate_negative_plan_input,
    )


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


def validate_plan_has_results(plan: dict, plan_json: Path) -> None:
    if not isinstance(plan, dict):
        raise ValueError(f"Plan is not a JSON object: {plan_json}")
    results = plan.get("results")
    if not isinstance(results, list) or not results:
        raise ValueError(
            "Input plan has no scene results. Regenerate the base LTX plan before building a next plan. "
            f"Plan path: {plan_json}"
        )


def load_memory(state_root: Path) -> dict:
    root = Path(state_root) / "memory"
    return {
        "movement_skills": read_json(root / "movement_skills.json", default={}) or {},
        "camera_skills": read_json(root / "camera_skills.json", default={}) or {},
        "prompt_rules": read_json(root / "prompt_rules.json", default={}) or {},
        "winning_patterns": read_jsonl(root / "winning_patterns.jsonl"),
        "failure_patterns": read_jsonl(root / "failure_patterns.jsonl"),
        "strategy_scores": read_jsonl(root / "strategy_scores.jsonl"),
    }


def best_skill_name(skills: dict) -> str | None:
    items = (skills or {}).get("skills", {})
    if not items:
        return None
    return sorted(items.items(), key=lambda kv: float(kv[1].get("weight", 1.0)), reverse=True)[0][0]


def issue_set(feedback_packet: dict, scene_id: int) -> set[str]:
    for item in feedback_packet.get("scene_feedback", []):
        if int(item.get("scene_id") or -1) == int(scene_id):
            return set(item.get("detected_issues", []))
    return set()


def compress_prompt(prompt: str, max_chars: int = 4200) -> str:
    prompt = " ".join((prompt or "").split())
    if len(prompt) <= max_chars:
        return prompt
    return prompt[:max_chars].rsplit(" ", 1)[0].rstrip() + "."


def append_directive_before_negative_section(prompt: str, directive: str) -> str:
    prompt = str(prompt or "").strip()
    directive = str(directive or "").strip()
    if not directive:
        return prompt
    update_text = "ASMO Memory Bank update: " + directive
    if NEGATIVE_MARKER not in prompt:
        return (prompt + " " + update_text).strip()
    before, after = prompt.split(NEGATIVE_MARKER, 1)
    before = (before.rstrip() + " " + update_text).strip()
    return f"{before}\n\n{NEGATIVE_MARKER}{after}"


def build_memory_directive(memory: dict, feedback_packet: dict, scene_id: int) -> str:
    """Outcome scores and stored weights are diagnostic until paired validation."""
    return ""


def patch_plan_with_memory(plan: dict, feedback_packet: dict, strategy_scores: dict, memory: dict) -> dict:
    validate_adaptive_plan(plan)
    next_plan = json.loads(json.dumps(plan))
    ranked = [row for row in strategy_scores.get("ranked", []) if verified_strategy(row)] if isinstance(strategy_scores, dict) else []
    next_plan["asmo_memory_bank_applied"] = False
    next_plan["asmo_memory_bank_reviewed"] = True
    next_plan["asmo_adaptation_policy"] = ADAPTATION_POLICY
    next_plan["strategy_scores_applied"] = []
    next_plan["strategy_score_candidates"] = ranked[:5]
    next_plan["next_scene_planner_version"] = "ltx-asmo-integrated-intelligence-v2"
    for item in next_plan.get("results", []):
        original = item.get("prompt_text", "")
        item["base_prompt_before_memory_bank"] = original
        item["prompt_text"] = original
        item["asmo_memory_bank_directive"] = ""
    return next_plan


def build_next_plan(plan_json: Path, state_root: Path, output: Path, *,
                    update_negative_memory: bool = True, negative_summary: dict | None = None) -> dict:
    plan_json = Path(plan_json)
    state_root = Path(state_root)
    plan = read_json(plan_json, default={}) or {}
    validate_plan_has_results(plan, plan_json)
    validate_negative_plan_input(plan)
    validate_adaptive_plan(plan)
    feedback = read_json(state_root / "active" / "feedback" / "feedback_packet.json", default={}) or {}
    scores = read_json(state_root / "active" / "feedback" / "strategy_scores.json", default={}) or {}
    memory = load_memory(state_root)
    if update_negative_memory:
        negative_summary = update_negative_prompt_memory_from_feedback(state_root, feedback_packet=feedback)
    elif negative_summary is None:
        negative_summary = {"status": "skipped_updates_disabled"}
    patched = patch_plan_with_memory(plan, feedback, scores, memory)
    patched = apply_negative_memory_to_plan_data(patched, state_root)
    patched["asmo_negative_prompt_memory_summary"] = negative_summary
    validate_plan_has_results(patched, output)
    write_json(output, patched)
    return patched


def main():
    parser = argparse.ArgumentParser(description="Create next LTX scene plan using feedback, strategy scores, and ASMO Memory Bank.")
    parser.add_argument("--plan-json", required=True)
    parser.add_argument("--state-root", default="outputs/ltx_video_run/_state")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    patched = build_next_plan(Path(args.plan_json), Path(args.state_root), Path(args.output))
    print(json.dumps({"status": "complete", "output": str(Path(args.output).resolve()), "scene_count": len(patched.get("results", []))}, indent=2))


if __name__ == "__main__":
    main()

