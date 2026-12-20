from __future__ import annotations

from pathlib import Path
import argparse
import json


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


def scene_feedback_map(feedback_packet: dict) -> dict:
    return {
        int(item["scene_id"]): item
        for item in feedback_packet.get("scene_feedback", [])
        if item.get("scene_id") is not None
    }


ADAPTATION_POLICY = "observations_only_until_controlled_efficacy_v1"


def validate_adaptive_plan(plan: dict) -> None:
    """Reject previously injected legacy text rather than treat it as authored."""
    if (plan.get("asmo_memory_bank_applied") is True
            or plan.get("asmo_feedback_applied") is True):
        raise ValueError("Plan contains pre-gate ASMO strategy/feedback changes. "
                         "Rebuild from the original unaugmented plan.")
    for item in plan.get("results", []) or []:
        prompt = str(item.get("prompt_text") or "")
        if (item.get("asmo_feedback_applied") is True
                or item.get("asmo_memory_bank_directive")
                or any(marker in prompt for marker in ("ASMO Memory Bank update:", "ASMO feedback update:"))):
            raise ValueError("Plan contains pre-gate ASMO strategy/feedback changes. "
                             "Rebuild from the original unaugmented plan.")


def policy_directive(policy: dict) -> str:
    """No historical adjustment is a promoted production intervention yet."""
    return ""


def patch_prompt(prompt: str, scene_feedback: dict | None, global_adjustments: dict, policy: dict) -> str:
    """Preserve authored text; logging an observation is not an efficacy test."""
    return prompt if prompt is not None else ""


def apply_feedback_to_plan(plan: dict, feedback_packet: dict, policy: dict | None = None) -> dict:
    validate_adaptive_plan(plan)
    policy = policy or {}
    sfm = scene_feedback_map(feedback_packet)
    new_plan = json.loads(json.dumps(plan))
    new_plan["asmo_feedback_applied"] = False
    new_plan["asmo_feedback_reviewed"] = True
    new_plan["asmo_adaptation_policy"] = ADAPTATION_POLICY
    new_plan["asmo_feedback_source_session"] = feedback_packet.get("session_id")
    new_plan["asmo_policy_candidate_snapshot"] = policy.get("learned_adjustments", {})
    for item in new_plan.get("results", []):
        idx = item.get("clip_index")
        try:
            idx_int = int(idx)
        except (TypeError, ValueError):
            idx_int = None
        original = item.get("prompt_text", "")
        item["base_prompt_before_feedback"] = original
        item["prompt_text"] = patch_prompt(original, sfm.get(idx_int), {}, policy)
        item["asmo_feedback_applied"] = False
        item["asmo_feedback_adjustments"] = {}
        item["asmo_feedback_candidate_adjustments"] = sfm.get(idx_int, {}).get("recommended_adjustments", {})
    return new_plan


def main():
    parser = argparse.ArgumentParser(description="Apply LTX feedback/policy memory back into an ASMO/LTX scene plan.")
    parser.add_argument("--plan-json", required=True)
    parser.add_argument("--state-root", default="outputs/ltx_video_run/_state")
    parser.add_argument("--feedback", default=None)
    parser.add_argument("--policy", default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plan = read_json(Path(args.plan_json), default={}) or {}
    feedback_path = Path(args.feedback) if args.feedback else Path(args.state_root) / "active" / "feedback" / "feedback_packet.json"
    policy_path = Path(args.policy) if args.policy else Path(args.state_root) / "policy" / "asmo_policy.json"
    feedback = read_json(feedback_path, default={}) or {}
    policy = read_json(policy_path, default={}) or {}
    patched = apply_feedback_to_plan(plan, feedback, policy)
    write_json(Path(args.output), patched)
    print(json.dumps({"status": "complete", "output": str(Path(args.output).resolve()), "scene_count": len(patched.get("results", []))}, indent=2))


if __name__ == "__main__":
    main()
