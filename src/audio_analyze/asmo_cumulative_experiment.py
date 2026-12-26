"""Offline, fixed-panel policy-revision evaluation. Never promotes or renders."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from . import asmo_adaptive_experiment as core

VERSION = 1
METRICS = core.METRICS
MIN_GAIN = core.MIN_GAIN
MAX_REGRESSION = core.MAX_REGRESSION
MIN_SCORE = core.MIN_CANDIDATE_SCORE
MIN_CONTEXTS = core.MIN_PAIRS


def validate_manifest(manifest):
    core.object_keys(manifest, {"version", "experiment_id", "evaluator_sha256", "policies", "contexts"}, "manifest")
    if type(manifest["version"]) is not int or manifest["version"] != VERSION:
        raise ValueError("Unsupported cumulative manifest version")
    core.ident(manifest["experiment_id"], "experiment_id")
    core.sha(manifest["evaluator_sha256"], "evaluator")
    policies, contexts = manifest["policies"], manifest["contexts"]
    if not isinstance(policies, list) or not 3 <= len(policies) <= 8:
        raise ValueError("Predeclare 3–8 policies: baseline plus at least two revisions")
    ids, hashes, targets = set(), set(), set()
    parent = None
    for policy in policies:
        core.object_keys(policy, {"policy_id", "policy_sha256", "parent_policy_sha256",
                                  "target_task", "primary_metric"}, "policy")
        ident = core.ident(policy["policy_id"], "policy_id")
        digest = core.sha(policy["policy_sha256"], "policy_sha256")
        if ident in ids or digest in hashes or policy["parent_policy_sha256"] != parent:
            raise ValueError("Duplicate policy or broken immediate predecessor chain")
        if parent is None:
            if policy["target_task"] is not None or policy["primary_metric"] is not None:
                raise ValueError("Baseline cannot declare a target")
        else:
            task = core.ident(policy["target_task"], "target_task")
            if policy["primary_metric"] not in METRICS:
                raise ValueError("Unknown target metric")
            targets.add((task, policy["primary_metric"]))
        ids.add(ident)
        hashes.add(digest)
        parent = digest
    if not isinstance(contexts, list) or not 10 <= len(contexts) <= 64:
        raise ValueError("Predeclare 10–64 fixed test contexts")
    ids, seeds = set(), set()
    groups = {}
    images, scenes = {"regression": set(), "holdout": set()}, {"regression": set(), "holdout": set()}
    for row in contexts:
        core.object_keys(row, {"context_id","task_id","split","random_seed","seed_image_sha256",
                               "audio_sha256","scene_contract_sha256","render_settings_sha256"}, "context")
        name = core.ident(row["context_id"], "context_id")
        task = core.ident(row["task_id"], "task_id")
        split, seed = row["split"], row["random_seed"]
        if split not in ("regression", "holdout"):
            raise ValueError("Unknown context split")
        if type(seed) is not int or not 0 <= seed < 2**64 or name in ids or seed in seeds:
            raise ValueError("Duplicate context/seed or invalid random seed")
        ids.add(name)
        seeds.add(seed)
        for field in ("seed_image_sha256","audio_sha256","scene_contract_sha256","render_settings_sha256"):
            core.sha(row[field],field)
        images[split].add(row["seed_image_sha256"])
        scenes[split].add(row["scene_contract_sha256"])
        groups[(split,task)] = groups.get((split,task),0)+1
    if images["regression"] & images["holdout"] or scenes["regression"] & scenes["holdout"]:
        raise ValueError("Regression and holdout reuse a seed image or scene contract")
    if any(n < MIN_CONTEXTS for n in groups.values()):
        raise ValueError("Each declared split/task cell needs at least five contexts")
    for task, metric in targets:
        if any(groups.get((split,task),0)<MIN_CONTEXTS for split in ("regression","holdout")):
            raise ValueError("Every target task requires regression and holdout coverage")
    return policies, contexts


def contract_digest(manifest, policy, context):
    return core.digest({"manifest_sha256": core.digest(manifest), "policy": policy, "context": context})


def expected_keys(policies, contexts):
    return {(p["policy_id"],c["context_id"]) for i,p in enumerate(policies) for c in contexts
            if c["split"]=="regression" or i in (0,len(policies)-1)}


def _verify_file(root, path, expected):
    if not isinstance(path,str) or not path:
        raise ValueError("Missing artifact path")
    actual=Path(root)/path
    if not actual.is_file() or actual.stat().st_size==0 or core.file_digest(actual)!=expected:
        raise ValueError("Missing, empty or hash-mismatched artifact")


def _load_rows(manifest, observations, root, policies, contexts):
    core.object_keys(observations, {"version","manifest_sha256","policy_artifacts","runs"}, "observations")
    if type(observations["version"]) is not int or observations["version"]!=VERSION or observations["manifest_sha256"]!=core.digest(manifest):
        raise ValueError("Observation manifest/version mismatch")
    policy_map={p["policy_id"]:p for p in policies}
    context_map={c["context_id"]:c for c in contexts}
    artifacts=observations["policy_artifacts"]
    if not isinstance(artifacts,list) or len(artifacts)!=len(policies):
        raise ValueError("One snapshot artifact per policy is required")
    seen=set()
    for artifact in artifacts:
        core.object_keys(artifact,{"policy_id","path"},"policy artifact")
        pid=artifact["policy_id"]
        if not isinstance(pid,str) or pid not in policy_map or pid in seen:
            raise ValueError("Unknown or duplicate policy artifact")
        _verify_file(root,artifact["path"],policy_map[pid]["policy_sha256"])
        seen.add(pid)
    expected=expected_keys(policies,contexts)
    if not isinstance(observations["runs"],list) or len(observations["runs"])>len(expected):
        raise ValueError("Unexpected number of run observations")
    rows, media={},set()
    for row in observations["runs"]:
        core.object_keys(row,{"policy_id","context_id","run_contract_sha256","media_path","media_sha256",
                             "evaluator_sha256","measurement_status","quality_gate","scores"},"run")
        pid,cid=row["policy_id"],row["context_id"]
        if not isinstance(pid,str) or not isinstance(cid,str) or (pid,cid) not in expected or (pid,cid) in rows:
            raise ValueError("Unknown, duplicate or intermediate holdout run")
        if row["run_contract_sha256"]!=contract_digest(manifest,policy_map[pid],context_map[cid]):
            raise ValueError("Run contract mismatch")
        if row["evaluator_sha256"]!=manifest["evaluator_sha256"]:
            raise ValueError("Evaluator mismatch")
        digest=core.sha(row["media_sha256"],"media hash")
        if digest in media or digest in {p["policy_sha256"] for p in policies}:
            raise ValueError("Duplicate or reused media artifact")
        _verify_file(root,row["media_path"],digest)
        if row["measurement_status"] not in ("measured","inconclusive") or row["quality_gate"] not in ("pass","fail","inconclusive"):
            raise ValueError("Unknown measurement or quality status")
        if row["measurement_status"]=="measured":
            core.object_keys(row["scores"],METRICS,"scores")
            for metric,value in row["scores"].items():
                core.number(value,0,1,metric)
        elif row["scores"]!={}:
            raise ValueError("Inconclusive runs cannot carry scores")
        rows[(pid,cid)]=row
        media.add(digest)
    return rows


def _measured(row):
    return row is not None and row["measurement_status"]=="measured" and row["quality_gate"]!="inconclusive"


def _context_comparison(rows, context, candidate, previous, targets):
    cid=context["context_id"]
    base=rows.get((previous[0],cid))
    immediate=rows.get((previous[-1],cid))
    current=rows.get((candidate,cid))
    history=[rows.get((p,cid)) for p in previous]
    out={"context_id":cid,"task_id":context["task_id"],"status":"inconclusive"}
    if not all(_measured(r) for r in [*history,current]):
        out["status"]="missing_or_inconclusive_evidence"
        return out
    incremental={m:round(current["scores"][m]-immediate["scores"][m],10) for m in METRICS}
    cumulative={m:round(current["scores"][m]-base["scores"][m],10) for m in METRICS}
    retained={m:round(current["scores"][m]-max(r["scores"][m] for r in history),10) for m in METRICS}
    regressions=[m for m,d in retained.items() if d < -MAX_REGRESSION]
    floor=[m for m,v in current["scores"].items() if v < MIN_SCORE]
    target_metrics=sorted({m for task,m in targets if task==context["task_id"]})
    gains_missing=[m for m in target_metrics if incremental[m]<MIN_GAIN]
    out.update(incremental_deltas=incremental,cumulative_deltas=cumulative,
               delta_from_prior_high_water=retained,regressions=regressions,
               below_floor=floor,target_metrics=target_metrics,insufficient_gains=gains_missing,
               baseline_media_sha256=base["media_sha256"],candidate_media_sha256=current["media_sha256"])
    if current["quality_gate"]!="pass" or regressions or floor:
        out["status"]="quality_veto"
    elif gains_missing:
        out["status"]="target_gain_below_threshold"
    else:
        out["status"]="context_pass"
    return out


def _summarize(comparisons):
    scored=[r for r in comparisons if "cumulative_deltas" in r]
    return {
        "planned_contexts":len(comparisons),"scored_contexts":len(scored),
        "passed_contexts":sum(r["status"]=="context_pass" for r in comparisons),
        "mean_incremental_deltas":{m:round(mean(r["incremental_deltas"][m] for r in scored),10) for m in METRICS} if scored else None,
        "mean_cumulative_deltas":{m:round(mean(r["cumulative_deltas"][m] for r in scored),10) for m in METRICS} if scored else None,
        "worst_retention_delta":min((v for r in scored for v in r["delta_from_prior_high_water"].values()),default=None),
    }


def _decision(comparisons):
    if any(r["status"]=="quality_veto" for r in comparisons):
        return "rejected_quality_or_retention"
    if any(r["status"]=="missing_or_inconclusive_evidence" for r in comparisons):
        return "insufficient_evidence"
    if any(r["status"]!="context_pass" for r in comparisons):
        return "target_gain_not_demonstrated"
    return "eligible_for_review"


def evaluate(manifest,observations,*,artifact_root="."):
    """Verify byte-bound declared evidence; no promotion, no efficacy certification."""
    policies,contexts=validate_manifest(manifest)
    rows=_load_rows(manifest,observations,artifact_root,policies,contexts)
    regression=[c for c in contexts if c["split"]=="regression"]
    holdout=[c for c in contexts if c["split"]=="holdout"]
    accepted=[policies[0]["policy_id"]]
    revisions=[]
    targets=set()
    chain_ok=True
    for policy in policies[1:]:
        pid=policy["policy_id"]
        target=(policy["target_task"],policy["primary_metric"])
        targets.add(target)
        if not chain_ok:
            revisions.append(dict(policy_id=pid,status="blocked_by_predecessor"))
            continue
        comparisons=[_context_comparison(rows,c,pid,accepted,{target}) for c in regression]
        decision=_decision(comparisons)
        revisions.append(dict(policy_id=pid,status=decision,target_task=target[0],primary_metric=target[1],
                              parent_policy_id=accepted[-1],contexts=comparisons,**_summarize(comparisons)))
        if decision=="eligible_for_review":
            accepted.append(pid)
        else:
            chain_ok=False
    # Final holdout is never accessed for intermediate policies. On a broken
    # regression chain it is not scored for a candidate that could not qualify.
    held=None
    if chain_ok:
        comparisons=[_context_comparison(rows,c,policies[-1]["policy_id"],[accepted[0]],targets) for c in holdout]
        decision=_decision(comparisons)
        held=dict(status=decision,contexts=comparisons,**_summarize(comparisons))
        decision="eligible_for_cumulative_review" if decision=="eligible_for_review" else "holdout_"+decision
    else:
        decision="regression_chain_not_eligible"
    return dict(version=VERSION,experiment_id=manifest["experiment_id"],
                manifest_sha256=core.digest(manifest),observations_sha256=core.digest(observations),
                decision=decision,regression_eligible_chain=accepted,revision_results=revisions,final_holdout=held,
                required_runs=len(expected_keys(policies,contexts)),observed_runs=len(rows),
                thresholds=dict(min_contexts_per_cell=MIN_CONTEXTS,min_gain=MIN_GAIN,
                                max_regression_from_prior_high_water=MAX_REGRESSION,min_score=MIN_SCORE),
                automatic_promotion=False,
                limitation="Policy snapshots and media bytes verified; evaluator truth, real execution settings, "
                           "policy application, seed control, holdout independence and preregistration timing "
                           "are declared, not independently established. No ASMO memory or renderer is modified.")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    seal=sub.add_parser("seal")
    seal.add_argument("--manifest",type=Path,required=True)
    compare=sub.add_parser("compare")
    for name in ("manifest","observations","report"):
        compare.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args(argv)
    try:
        manifest=core.strict_json(args.manifest)
        policies,contexts=validate_manifest(manifest)
        if args.command=="seal":
            expected=expected_keys(policies,contexts)
            print(json.dumps(dict(manifest_sha256=core.digest(manifest),run_contracts=[
                dict(policy_id=p["policy_id"],context_id=c["context_id"],run_contract_sha256=contract_digest(manifest,p,c))
                for p in policies for c in contexts if (p["policy_id"],c["context_id"]) in expected]),indent=2))
        else:
            report=evaluate(manifest,core.strict_json(args.observations),artifact_root=args.observations.parent)
            serialized=json.dumps(report,indent=2,allow_nan=False)+"\n"
            with args.report.open("x",encoding="utf-8") as f:
                f.write(serialized)
            print(report["decision"])
    except (OSError,ValueError,TypeError) as exc:
        parser.error(str(exc))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
