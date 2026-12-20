"""Read-only ASMO historical learning audit; never initializes or repairs state."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

try:
    from .asmo_generation_feedback import negative_candidate_issues
    from .asmo_negative_prompt_memory import unique_terms
    from .ltx_strategy_scorer import STRATEGY_REQUIREMENTS, verified_strategy
    from .ltx_policy_store import TRUSTED_SCORE_SOURCES, _score_source, _valid_numeric_score
except ImportError:
    from asmo_generation_feedback import negative_candidate_issues
    from asmo_negative_prompt_memory import unique_terms
    from ltx_strategy_scorer import STRATEGY_REQUIREMENTS, verified_strategy
    from ltx_policy_store import TRUSTED_SCORE_SOURCES, _score_source, _valid_numeric_score


DEFAULT_STATE = Path("outputs/ltx_video_run/_state")
WEIGHT_RULES = {
    "movement_skills.json": {
        "downbeat_locked_motion": ("simple_downbeat_locked_choreo", "movement_simplicity"),
        "simple_repeating_phrase": (),
    },
    "camera_skills.json": {
        "single_controlled_camera_move": ("camera_follows_motion", "single_camera_move"),
        "camera_follows_motion": (),
    },
}


class Snapshot:
    """Read exact files, collect provenance and detect changes during the audit."""

    def __init__(self, root):
        self.root = Path(root)
        self.files = {}

    def read(self, relative, *, lines=False):
        path = self.root / relative
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            self.files[relative] = {"status": "missing"}
            return [] if lines else None
        except OSError as exc:
            self.files[relative] = {"status": "unreadable", "error_type": type(exc).__name__}
            return [] if lines else None
        receipt = {"status": "read", "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        self.files[relative] = receipt
        try:
            data = raw.decode("utf-8-sig")
        except UnicodeError:
            receipt["status"] = "malformed"
            return [] if lines else None
        if not lines:
            try:
                value = json.loads(data)
                if not isinstance(value, dict):
                    raise ValueError("expected object")
                return value
            except ValueError:
                receipt["status"] = "malformed"
                return None
        rows, invalid = [], []
        for index, line in enumerate(data.splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected object")
                rows.append(row)
            except ValueError:
                invalid.append(index)
        receipt["rows"] = len(rows)
        receipt["invalid_lines"] = invalid
        if invalid:
            receipt["status"] = "partial"
        return rows

    def stability(self):
        changed = []
        for name, receipt in self.files.items():
            if "sha256" not in receipt:
                if receipt["status"] == "missing" and (self.root / name).exists():
                    changed.append(name)
                continue
            try:
                current = hashlib.sha256((self.root / name).read_bytes()).hexdigest()
            except OSError:
                current = None
            if current != receipt["sha256"]:
                changed.append(name)
        return changed


def valid_score(value):
    try:
        return _valid_numeric_score(value)
    except OverflowError:
        return None


def strategy_category(row):
    name = row.get("name")
    if not isinstance(name, str) or name not in STRATEGY_REQUIREMENTS:
        return "invalid_or_unknown_strategy"
    if valid_score(row.get("score")) is None:
        return "invalid_or_unscored"
    if verified_strategy(row):
        return "evidence_tagged"
    return "unproven_legacy_or_incomplete"


def trusted_score(row, metric):
    # Historical rows have no provenance; numbers alone do not establish evidence.
    evidence = row.get("score_evidence")
    if not isinstance(evidence, dict):
        return None
    scores = row.get("scores")
    if not isinstance(scores, dict):
        return None
    if _score_source(row, metric) not in TRUSTED_SCORE_SOURCES:
        return None
    return valid_score(scores.get(metric))


def pattern_category(row, winning):
    if row.get("type") == "strategy":
        category = strategy_category(row)
        if category == "evidence_tagged":
            score = row["score"]
            if (winning and score < .78) or (not winning and score > .50):
                return "inconsistent_threshold"
        return category
    if winning and row.get("type") == "scene":
        required = {"visual_quality": .80, "motion_intent_match": .75, "camera_intent_match": .75}
        if all((score := trusted_score(row, metric)) is not None and score >= threshold
               for metric, threshold in required.items()):
            return "evidence_tagged"
    if not winning and row.get("type") == "scene_issue":
        issues = {"weak_beat_sync": ("beat_sync", .72), "motion_intent_mismatch": ("motion_intent_match", .70),
                  "camera_intent_mismatch": ("camera_intent_match", .70), "prompt_obedience_low": ("prompt_obedience", .65)}
        issue = row.get("issue")
        rule = issues.get(issue) if isinstance(issue, str) else None
        if rule:
            score = trusted_score(row, rule[0])
            if score is not None and score < rule[1]:
                return "evidence_tagged"
    return "unproven_or_requires_source_review"


def replay(rows, names, *, evidence_only):
    value = 1.0
    count = 0
    for row in rows:
        category = strategy_category(row)
        if row.get("name") not in names or category not in ("evidence_tagged", "unproven_legacy_or_incomplete"):
            continue
        if evidence_only and category != "evidence_tagged":
            continue
        value = round(max(.1, min(5.0, value + (.12 if row["score"] >= .7 else -.08))), 4)
        count += 1
    return value, count


def weight_value(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and .1 <= value <= 5 and math.isfinite(value):
        return float(value)
    return None


GENERATION_MEMORY = "memory/generation_motion_learning.json"


def canonical(value):
    try:
        return json.dumps(value, sort_keys=True, allow_nan=False)
    except (ValueError, TypeError):
        return None


def valid_event(key, row):
    return (isinstance(key, str) and bool(key) and isinstance(row, dict)
            and row.get("event_id") == key
            and isinstance(row.get("run_id"), str) and bool(row["run_id"])
            and type(row.get("clip_index")) is int and row["clip_index"] >= 0
            and row.get("decision") in ("accept", "retry", "inconclusive")
            and isinstance(row.get("verdict"), dict)
            and row["verdict"].get("decision") == row["decision"]
            and isinstance(row.get("metrics"), dict)
            and isinstance(row.get("recipe"), dict)
            and canonical(row) is not None)


def event_category(row):
    verdict = row["verdict"]
    if row.get("provenance") != "measured_subject_motion_with_gemma_review" or not row["metrics"]:
        return "missing_observation_metadata"
    if row["decision"] == "accept":
        narrative = verdict.get("review_policy") == "narrative_frame_evidence_v1"
        review = verdict.get("narrative_review")
        timing = (verdict.get("narrative_timing_version") == 1
                  and verdict.get("narrative_timing_passed") is True
                  and isinstance(review, dict) and review.get("decision") == "pass") if narrative else (
                      verdict.get("beat_screen_version") == 1 and verdict.get("beat_screen_passed") is True)
        prefix = "quality-v2:narrative-v1:" if narrative else "quality-v2:beat-v1:"
        if (row["event_id"].startswith(prefix) and verdict.get("quality_gate_version") == 2
                and verdict.get("quality_passed") is True and timing):
            return "accept_v2_gate_metadata"
        return "accept_legacy_or_gate_incomplete"
    if row["decision"] == "retry":
        reasons = verdict.get("reasons")
        if isinstance(reasons, list) and reasons and all(isinstance(r, str) and r for r in reasons):
            return "retry_with_recorded_reasons"
        return "retry_without_recorded_reasons"
    return "inconclusive_observation"


def valid_string_list(value):
    return isinstance(value, list) and all(isinstance(item, str) and item for item in value)


def audit_negative_candidates(valid, linked_ids, rows, memory):
    """Compare records, never infer efficacy from the existence of a failure."""
    by_scene = {}
    for event in valid.values():
        if event["decision"] == "retry":
            by_scene.setdefault((event["run_id"], event["clip_index"]), []).append(event)
    linkage, mappings = Counter(), Counter()
    seen = set()
    issue_terms = (memory or {}).get("issue_terms")
    for row in rows:
        session, clip = row.get("session_id"), row.get("scene_id")
        issues, terms = row.get("issues"), row.get("terms")
        if not valid_string_list(issues) or not valid_string_list(terms) or not terms:
            mappings["malformed_issue_or_term_list"] += 1
        elif (not isinstance(issue_terms, dict)
              or any(not valid_string_list(issue_terms.get(issue)) for issue in issues)):
            mappings["current_mapping_unavailable"] += 1
        else:
            mapped = unique_terms(t for issue in issues for t in issue_terms[issue])
            mappings["consistent_with_current_mapping" if terms == mapped else
                     "differs_from_current_mapping"] += 1

        if "source_event_id" in row:
            key = row["source_event_id"]
            event = valid.get(key) if isinstance(key, str) else None
            if event is None:
                linkage["linked_event_missing_or_invalid"] += 1
                continue
            expected = {"source_event_id": key, "status": "candidate_not_efficacy_tested",
                        "scene_id": clip, "issues": issues, "terms": terms}
            if (event["decision"] != "retry" or session != event["run_id"]
                    or type(clip) is not int or clip != event["clip_index"]
                    or row.get("candidate_status") != expected["status"]
                    or not valid_string_list(issues) or not valid_string_list(terms) or not terms
                    or issues != negative_candidate_issues(event["verdict"])
                    or event.get("negative_prompt_candidate") != expected):
                linkage["linked_candidate_payload_mismatch"] += 1
            elif key not in linked_ids:
                linkage["linked_event_missing_exact_failure_pattern"] += 1
            elif key in seen:
                linkage["duplicate_linked_candidate"] += 1
            else:
                linkage["exact_candidate_link_efficacy_untested"] += 1
                seen.add(key)
            continue
        possible = by_scene.get((session, clip), []) if isinstance(session, str) and type(clip) is int else []
        matching = [event for event in possible if valid_string_list(issues) and issues
                    and issues == negative_candidate_issues(event["verdict"])]
        linkage["legacy_one_issue_match_unverified" if len(matching) == 1 else
                "legacy_ambiguous_issue_matches" if matching else
                "legacy_no_issue_match"] += 1
    return {
        "linkage_counts": dict(linkage),
        "current_term_mapping_counts": dict(mappings),
        "recorded_event_candidates_without_exact_ledger_link": sum(
            isinstance(event.get("negative_prompt_candidate"), dict) and key not in seen
            for key, event in valid.items()),
        "efficacy_assessment": "not_established_by_failure_link_or_term_mapping",
    }


def generation_audit(snapshot, patterns, negative_rows, negative_memory):
    raw = snapshot.read(GENERATION_MEMORY)
    # Schema v1 is separate from the quality gate version embedded in events.
    schema_ok = raw is not None and type(raw.get("version")) is int and raw["version"] == 1
    event_map = (raw or {}).get("events")
    recipe_map = (raw or {}).get("recipes")
    valid = {}
    event_counts, decisions = Counter(), Counter()
    if isinstance(event_map, dict):
        for key, row in event_map.items():
            if not schema_ok or not valid_event(key, row):
                event_counts["invalid_or_unsupported_event"] += 1
                continue
            valid[key] = row
            event_counts[event_category(row)] += 1
            decisions[row["decision"]] += 1

    # Match the entire recorded event, not just a scene number or a copied ID.
    links = {}
    linked_ids = set()
    for filename, expected in (("winning_patterns.jsonl", "accept"), ("failure_patterns.jsonl", "retry")):
        counts = Counter()
        seen = set()
        for row in patterns[filename]:
            event_id = row.get("event_id")
            if not isinstance(event_id, str) or not event_id:
                counts["no_event_id"] += 1
                continue
            event = valid.get(event_id)
            if event is None:
                counts["event_missing_or_invalid"] += 1
            elif event["decision"] != expected or canonical(row) != canonical(event):
                counts["event_payload_or_decision_mismatch"] += 1
            elif event_id in seen:
                counts["duplicate_exact_event_record"] += 1
            else:
                counts["exact_event_match"] += 1
                seen.add(event_id)
                linked_ids.add(event_id)
        links[filename] = dict(counts)

    # Replay the writer's recipe keys and counters, without exporting recipes.
    expected_recipes = {}
    for event in valid.values():
        if event["decision"] not in ("accept", "retry"):
            continue
        recipe = canonical(event["recipe"])
        key = hashlib.sha256(recipe.encode()).hexdigest()[:16]
        counter = expected_recipes.setdefault(key, {"recipe": recipe, "accepted": 0, "rejected": 0})
        counter["accepted" if event["decision"] == "accept" else "rejected"] += 1
    recipe_counts = Counter()
    if isinstance(recipe_map, dict):
        for key, row in recipe_map.items():
            if not isinstance(row, dict) or not isinstance(row.get("recipe"), dict):
                recipe_counts["invalid_summary"] += 1
                continue
            encoded = canonical(row["recipe"])
            if (encoded is None or hashlib.sha256(encoded.encode()).hexdigest()[:16] != key
                    or any(type(row.get(k)) is not int or row[k] < 0 for k in ("accepted", "rejected"))):
                recipe_counts["invalid_summary"] += 1
                continue
            expected = expected_recipes.get(key)
            if expected is None:
                recipe_counts["no_available_events"] += 1
            elif any(value != (encoded if k == "recipe" else row[k]) for k, value in expected.items()):
                recipe_counts["event_count_or_recipe_mismatch"] += 1
            else:
                recipe_counts["matches_available_events"] += 1
        recipe_counts["missing_summary"] = len(expected_recipes.keys() - recipe_map.keys())

    # Old negative rows lack durable event IDs. Session/clip is discovery only.
    candidates = Counter((row["run_id"], row["clip_index"]) for row in valid.values()
                         if row["decision"] == "retry")
    negative_candidates = Counter()
    for row in negative_rows:
        session, clip = row.get("session_id"), row.get("scene_id")
        n = candidates[(session, clip)] if isinstance(session, str) and type(clip) is int else 0
        negative_candidates["ambiguous_retry_candidates" if n > 1 else
                            "one_retry_candidate_unverified" if n else "no_retry_candidate"] += 1
    return {
        "schema_v1_recognized": schema_ok,
        "events_container_present": isinstance(event_map, dict),
        "recipes_container_present": isinstance(recipe_map, dict),
        "event_counts": dict(event_counts),
        "decision_counts": dict(decisions),
        "pattern_event_links": links,
        "terminal_events_without_exact_pattern_match": sum(
            row["decision"] in ("accept", "retry") and key not in linked_ids for key, row in valid.items()),
        "recipe_summary_counts": dict(recipe_counts),
        "negative_ledger_retry_candidates": dict(negative_candidates),
        "negative_candidate_validation": audit_negative_candidates(valid, linked_ids, negative_rows, negative_memory),
        "assessment": "recorded_metadata_and_consistency_only_not_independent_media_verification",
    }


def audit_state(root):
    snapshot = Snapshot(root)
    ledger_name = "memory/strategy_scores.jsonl"
    ledger = snapshot.read(ledger_name, lines=True)
    strategy_counts = Counter(strategy_category(row) for row in ledger)
    ledger_complete = snapshot.files[ledger_name]["status"] == "read" and not (
        strategy_counts["invalid_or_unknown_strategy"] or strategy_counts["invalid_or_unscored"])
    weights = []
    for file, rules in WEIGHT_RULES.items():
        payload = snapshot.read("memory/" + file)
        skills = (payload or {}).get("skills")
        if not isinstance(skills, dict):
            skills = {}
        for name, strategies in rules.items():
            raw = skills.get(name)
            current = weight_value(raw.get("weight")) if isinstance(raw, dict) else None
            all_weight, all_count = replay(ledger, strategies, evidence_only=False)
            evidence_weight, evidence_count = replay(ledger, strategies, evidence_only=True)
            matches = current is not None and ledger_complete and abs(current - all_weight) < .00005
            weights.append({
                "file": file, "skill": name, "current_weight": current,
                "all_ledger_replay_from_default": all_weight if ledger_complete else None,
                "evidence_tagged_replay_from_default": evidence_weight if ledger_complete else None,
                "eligible_ledger_updates": all_count, "evidence_tagged_updates": evidence_count,
                "unproven_updates": all_count - evidence_count,
                "matches_all_ledger_replay": matches if current is not None and ledger_complete else None,
                "assessment": ("missing_or_invalid_weight" if current is None else
                               "ledger_incomplete" if not ledger_complete else
                               "unexplained_weight_or_prior_baseline" if not matches else
                               "historical_unproven_updates" if all_count > evidence_count else
                               "consistent_with_available_ledger"),
            })

    pattern_counts = {}
    patterns = {}
    for file, winning in (("winning_patterns.jsonl", True), ("failure_patterns.jsonl", False)):
        rows = snapshot.read("memory/" + file, lines=True)
        patterns[file] = rows
        pattern_counts[file] = dict(Counter(pattern_category(row, winning) for row in rows))

    negative = snapshot.read("memory/asmo_negative_prompt_memory.json")
    negative_rows = snapshot.read("memory/negative_prompt_ledger.jsonl", lines=True)
    # This legacy ledger lacks score provenance and records per-scene terms, not
    # a unique per-session global update. Do not reconstruct exact term counts.
    term_counts = (negative or {}).get("term_counts")
    policy = snapshot.read("policy/asmo_policy.json")
    policy_strategies = (policy or {}).get("strategies")
    policy_weights = {}
    if isinstance(policy_strategies, dict):
        for name, info in policy_strategies.items():
            if isinstance(info, dict):
                policy_weights[name] = weight_value(info.get("weight"))
    last = (policy or {}).get("last_feedback_evidence")
    review_coverage = {}
    for session in ("active", "previous"):
        feedback = snapshot.read(session + "/feedback/feedback_packet.json")
        reviews = snapshot.read(session + "/review/human_scorecard.json")
        scenes = (feedback or {}).get("scene_feedback")
        scenes = scenes if isinstance(scenes, list) else []
        metrics = ("beat_sync", "motion_intent_match", "camera_intent_match", "visual_quality", "prompt_obedience")
        review_coverage[session] = {
            "human_scorecard_entries": len(reviews) if reviews is not None else None,
            "feedback_scenes": len(scenes) if feedback is not None else None,
            "scenes_with_trusted_metric": sum(
                isinstance(row, dict) and any(trusted_score(row, metric) is not None for metric in metrics)
                for row in scenes),
        }
    summaries = snapshot.read("summaries/run_summaries.jsonl", lines=True)
    generation = generation_audit(snapshot, patterns, negative_rows, negative)
    changed = snapshot.stability()
    memory_sources = [name for name in snapshot.files if name.startswith(("memory/", "policy/"))]
    state_present = any(snapshot.files[name]["status"] != "missing" for name in memory_sources)
    return {
        "state_root": str(Path(root)),
        "status": "changed_during_audit" if changed else "audited" if state_present else "no_memory_found",
        "changed_files": changed,
        "strategy_ledger_complete_for_replay": ledger_complete,
        "strategy_ledger_counts": dict(strategy_counts),
        "skill_weights": weights,
        "pattern_counts": pattern_counts,
        "generation_motion_learning": generation,
        "negative_memory": {
            "learned_term_count": len(term_counts) if isinstance(term_counts, dict) else None,
            "ledger_rows": len(negative_rows),
            "rows_without_score_provenance": sum(not row.get("score_evidence") for row in negative_rows),
            "assessment": "historical_term_provenance_not_reconstructible_from_ledger_alone",
        },
        "policy": {
            "strategy_weights": policy_weights,
            "last_feedback_evidence_present": isinstance(last, dict),
            "historical_weight_provenance": "not_established",
        },
        "review_coverage": review_coverage,
        "retained_run_summaries": len(summaries),
        "files": snapshot.files,
        "limitations": [
            "Evidence-tagged means the recorded metadata passes the current schema, not independent video verification.",
            "Legacy rows may be valid or unsupported; absent provenance cannot establish either.",
            "Replay from the default weight is a diagnostic counterfactual, not a recovery prescription; missing history, migration, repeated updates and previous baselines can change the result.",
            "No raw review is linked to legacy strategy rows by durable session identity; active/previous reviews cannot safely validate old rows by scene number.",
            "Generation event matches establish consistency of stored records, not the correctness of their verdicts; recipe replay includes only available well-formed events.",
            "Negative-ledger session/clip candidates are not durable event links and cannot establish term provenance.",
            "No weights, policies, ledgers or media were changed or initialized.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-root", type=Path, action="append",
                        help="Exact ASMO state root, repeat for old checkouts or local learning folders.")
    parser.add_argument("--comfy-output", type=Path,
                        help="Optional exact ComfyUI output directory; inspect ASMO_1_4/*/learning.")
    parser.add_argument("--report", type=Path,
                        help="Write a new UTF-8 JSON report outside all audited roots; never overwrite.")
    args = parser.parse_args(argv)
    roots = args.state_root or [DEFAULT_STATE]
    discovery = None
    if args.comfy_output is not None:
        parent = args.comfy_output / "ASMO_1_4"
        found = sorted(p for p in parent.glob("*/learning") if p.is_dir())
        roots += found
        discovery = {"output_root": str(args.comfy_output.resolve()),
                     "phase4_directory_found": parent.is_dir(), "learning_roots_found": len(found)}
    roots = list(dict.fromkeys(p.resolve() for p in roots))
    destination = args.report.resolve() if args.report else None
    if destination and any(destination == root or root in destination.parents for root in roots):
        parser.error("Report must be outside all audited state roots")
    report = {"report_version": 3, "mode": "read_only", "comfy_discovery": discovery,
              "states": [audit_state(root) for root in roots]}
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if destination:
        try:
            with destination.open("x", encoding="utf-8") as stream:
                stream.write(payload)
        except OSError as exc:
            parser.error(f"Cannot create report: {exc}")
        print(f"Read-only report saved to {destination}")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
