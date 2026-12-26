"""Offline matched-pair comparison contract. Never renders or promotes memory."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

VERSION = 1
MIN_PAIRS = 5
MIN_GAIN = .05
MAX_REGRESSION = .02
MIN_CANDIDATE_SCORE = .75
METRICS = (
    "beat_alignment", "action_adherence", "subject_consistency", "anatomy_stability",
    "background_consistency", "camera_adherence", "visual_quality", "temporal_consistency",
)
INTERVENTIONS = {"positive_prompt_sha256", "negative_prompt_sha256", "guidance_scale"}
SETTINGS = {
    "model_sha256", "workflow_invariants_sha256", "runtime_sha256", "other_render_settings_sha256",
    "positive_prompt_sha256", "negative_prompt_sha256", "guidance_scale",
    "width", "height", "frames", "fps", "steps", "sampler", "scheduler",
}
CONTEXT = {"pair_id", "random_seed", "seed_image_sha256", "audio_sha256", "scene_contract_sha256"}
SHA = re.compile(r"[a-f0-9]{64}\Z")
IDENTIFIER = re.compile(r"[A-Za-z0-9_.-]{1,100}\Z")


def object_keys(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{label}: expected exact v1 fields")


def sha(value, label):
    if not isinstance(value, str) or not SHA.fullmatch(value):
        raise ValueError(f"{label}: expected lowercase SHA-256")
    return value


def ident(value, label):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ValueError(f"{label}: invalid identifier")
    return value


def number(value, low, high, label):
    if type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value):
        raise ValueError(f"{label}: invalid finite number")
    return float(value)


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                     allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def strict_json(path):
    def no_duplicates(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key in {path}")
            result[key] = value
        return result
    def reject_constant(value):
        raise ValueError(f"Non-finite JSON constant in {path}: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                      object_pairs_hook=no_duplicates, parse_constant=reject_constant)


def validate_settings(settings):
    object_keys(settings, SETTINGS, "settings")
    for key in SETTINGS:
        value = settings[key]
        if key.endswith("_sha256"):
            sha(value, key)
        elif key in ("width", "height", "frames", "steps"):
            if type(value) is not int or not 1 <= value <= 100000:
                raise ValueError(f"{key}: invalid positive integer")
        elif key == "fps":
            number(value, .001, 1000, key)
        elif key == "guidance_scale":
            number(value, 0, 100, key)
        else:
            ident(value, key)


def validate_manifest(manifest):
    object_keys(manifest, {"version", "experiment_id", "intervention", "primary_metric",
                           "evaluator_sha256", "baseline_settings", "candidate_settings", "pairs"}, "manifest")
    if type(manifest["version"]) is not int or manifest["version"] != VERSION:
        raise ValueError("Unsupported manifest version")
    ident(manifest["experiment_id"], "experiment_id")
    intervention, primary = manifest["intervention"], manifest["primary_metric"]
    if not isinstance(intervention, str) or intervention not in INTERVENTIONS or primary not in METRICS:
        raise ValueError("Unsupported intervention or primary metric")
    sha(manifest["evaluator_sha256"], "evaluator_sha256")
    base, candidate = manifest["baseline_settings"], manifest["candidate_settings"]
    validate_settings(base)
    validate_settings(candidate)
    # Canonical serialization also distinguishes integer/float type mismatches.
    diff = {key for key in SETTINGS if digest(base[key]) != digest(candidate[key])}
    if diff != {intervention} or base[intervention] == candidate[intervention]:
        raise ValueError("Exactly one declared intervention must change; other settings must match")
    pairs = manifest["pairs"]
    if not isinstance(pairs, list) or not 1 <= len(pairs) <= 64:
        raise ValueError("Predeclare 1–64 matched pairs")
    ids, seeds = set(), set()
    for pair in pairs:
        object_keys(pair, CONTEXT, "pair")
        pair_id = ident(pair["pair_id"], "pair_id")
        seed = pair["random_seed"]
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("Invalid random seed")
        if pair_id in ids or seed in seeds:
            raise ValueError("Pair IDs and random seeds must be unique in the experiment")
        ids.add(pair_id)
        seeds.add(seed)
        for key in CONTEXT - {"pair_id", "random_seed"}:
            sha(pair[key], key)
    return {p["pair_id"]: p for p in pairs}


def run_contract_digest(manifest, pair, arm):
    if arm not in ("baseline", "candidate"):
        raise ValueError("Unknown experiment arm")
    return digest({"manifest_sha256": digest(manifest), "context": pair,
                   "arm": arm, "settings": manifest[arm + "_settings"]})


def evaluate(manifest, observations, *, artifact_root="."):
    """Verify artifact identity and declared receipts, not the truth of metric scores."""
    pairs = validate_manifest(manifest)
    object_keys(observations, {"version", "manifest_sha256", "runs"}, "observations")
    manifest_sha = digest(manifest)
    if type(observations["version"]) is not int or observations["version"] != VERSION or observations["manifest_sha256"] != manifest_sha:
        raise ValueError("Observation manifest/version mismatch")
    if not isinstance(observations["runs"], list):
        raise ValueError("runs must be a list")
    runs, artifacts = {}, set()
    for row in observations["runs"]:
        object_keys(row, {"pair_id", "arm", "run_contract_sha256", "media_path", "media_sha256",
                          "evaluator_sha256", "measurement_status", "quality_gate", "scores"}, "run")
        pair_id, arm = row["pair_id"], row["arm"]
        if not isinstance(pair_id, str) or pair_id not in pairs or arm not in ("baseline", "candidate"):
            raise ValueError("Unknown pair or arm")
        key = (pair_id, arm)
        if key in runs:
            raise ValueError("Duplicate pair arm; no selecting the best retry")
        if row["run_contract_sha256"] != run_contract_digest(manifest, pairs[pair_id], arm):
            raise ValueError("Run contract mismatch")
        if row["evaluator_sha256"] != manifest["evaluator_sha256"]:
            raise ValueError("Evaluator differs from predeclared evaluator")
        media_sha = sha(row["media_sha256"], "media_sha256")
        if media_sha in artifacts:
            raise ValueError("Duplicate media artifact; cannot count it as independent evidence")
        if not isinstance(row["media_path"], str) or not row["media_path"]:
            raise ValueError("Missing media path")
        path = Path(artifact_root) / row["media_path"]
        if not path.is_file() or path.stat().st_size == 0 or file_digest(path) != media_sha:
            raise ValueError("Missing, empty or hash-mismatched media artifact")
        if row["measurement_status"] not in ("measured", "inconclusive"):
            raise ValueError("Unknown measurement status")
        if row["quality_gate"] not in ("pass", "fail", "inconclusive"):
            raise ValueError("Unknown quality gate")
        if row["measurement_status"] == "measured":
            object_keys(row["scores"], METRICS, "scores")
            for metric in METRICS:
                number(row["scores"][metric], 0, 1, metric)
        elif row["scores"] != {}:
            raise ValueError("Inconclusive measurements cannot carry scored outcomes")
        runs[key] = row
        artifacts.add(media_sha)

    comparisons = []
    primary = manifest["primary_metric"]
    for pair_id in pairs:
        base, candidate = runs.get((pair_id, "baseline")), runs.get((pair_id, "candidate"))
        result = {"pair_id": pair_id, "status": "missing_arm"}
        if base is not None and candidate is not None:
            result.update(baseline_media_sha256=base["media_sha256"],
                          candidate_media_sha256=candidate["media_sha256"])
            if any(row["measurement_status"] != "measured" or row["quality_gate"] == "inconclusive"
                   for row in (base, candidate)):
                result["status"] = "inconclusive_measurement"
            else:
                delta = {m: round(candidate["scores"][m] - base["scores"][m], 10) for m in METRICS}
                regressions = [m for m in METRICS if m != primary and delta[m] < -MAX_REGRESSION]
                below_floor = [m for m in METRICS if candidate["scores"][m] < MIN_CANDIDATE_SCORE]
                result.update(deltas=delta, regressions=regressions, below_candidate_floor=below_floor)
                if candidate["quality_gate"] != "pass" or regressions or below_floor:
                    result["status"] = "quality_veto"
                elif delta[primary] < MIN_GAIN:
                    result["status"] = "target_gain_below_threshold"
                else:
                    result["status"] = "pair_pass"
        comparisons.append(result)
    complete = [p for p in comparisons if "deltas" in p]
    if any(p["status"] == "quality_veto" for p in comparisons):
        decision = "rejected_quality_veto"
    elif any(p["status"] in ("missing_arm", "inconclusive_measurement") for p in comparisons):
        decision = "insufficient_evidence"
    elif any(p["status"] != "pair_pass" for p in comparisons):
        decision = "improvement_not_demonstrated"
    elif len(comparisons) < MIN_PAIRS:
        decision = "canary_pass_only"
    else:
        decision = "eligible_for_promotion_review"
    return {
        "version": VERSION, "experiment_id": manifest["experiment_id"],
        "manifest_sha256": manifest_sha, "observations_sha256": digest(observations),
        "decision": decision, "primary_metric": primary, "planned_pairs": len(pairs),
        "scored_pairs": len(complete), "passed_pairs": sum(p["status"] == "pair_pass" for p in comparisons),
        "mean_target_gain": round(mean(p["deltas"][primary] for p in complete), 10) if complete else None,
        "thresholds": {"min_pairs": MIN_PAIRS, "min_gain": MIN_GAIN, "max_regression": MAX_REGRESSION,
                       "min_candidate_score": MIN_CANDIDATE_SCORE},
        "pairs": comparisons, "automatic_promotion": False,
        "limitation": "Declared comparable context and scores; artifact bytes verified, evaluator truth, "
                      "execution settings, independence and preregistration timing not independently established.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    seal = sub.add_parser("seal", help="Validate and print a manifest and expected run-contract hashes")
    seal.add_argument("--manifest", type=Path, required=True)
    compare = sub.add_parser("compare", help="Offline evaluation; report exclusively created")
    for name in ("manifest", "observations", "report"):
        compare.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        manifest = strict_json(args.manifest)
        pairs = validate_manifest(manifest)
        if args.command == "seal":
            print(json.dumps({"manifest_sha256": digest(manifest), "run_contracts": [
                {"pair_id": key, **{arm: run_contract_digest(manifest, pair, arm)
                                    for arm in ("baseline", "candidate")}} for key, pair in pairs.items()]}, indent=2))
        else:
            observations = strict_json(args.observations)
            report = evaluate(manifest, observations, artifact_root=args.observations.parent)
            with args.report.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
                stream.write("\n")
            print(report["decision"])
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
