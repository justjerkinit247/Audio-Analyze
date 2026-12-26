"""Selectable post-generation processing, independent of scene continuation."""
from dataclasses import dataclass
import json

from .timeline import trim


@dataclass(frozen=True)
class Mode:
    review: bool
    learn: bool
    retime: bool
    retry: bool


POLICY = {
    "native": Mode(False, False, False, False),
    "review_only": Mode(True, False, False, False),
    "review_and_learn": Mode(True, True, False, False),
    "review_and_retime": Mode(True, False, True, False),
    "review_learn_retime": Mode(True, True, True, False),
    "full_asmo": Mode(True, True, True, True),
}
MODES = tuple(POLICY)


def mode_flags(mode):
    try:
        return POLICY[mode]
    except (KeyError, TypeError):
        raise ValueError(f"Unknown ASMO processing mode: {mode}") from None


def native_handoff(images, context, receipt):
    """Trim once and transfer genuine frames as explicitly unreviewed media."""
    phase = context["plan"]["phase4"]
    prepared = context.get("asmo") or {}
    positive, negative = prepared.get("positive"), prepared.get("negative")
    if not isinstance(positive,str) or not positive or not isinstance(negative,str):
        raise ValueError("Native render requires the validated Gemma conditioning")
    if receipt.get("positive_sent_to_ltx") != positive:
        raise ValueError("Native render prompt receipt does not match conditioning")
    frames = trim(images, phase["window"])
    report = dict(
        asmo_mode="native", decision="draft", continuation_source="native_render_only",
        verdict=dict(decision="not_reviewed", review_policy="disabled_by_operator",
                     reasons=["ASMO post-generation review disabled by operator"]),
        metrics=dict(status="not_reviewed"),
        beat_review=dict(status="not_measured"),
        timing_edit=dict(method="original", applied=False),
        gemma_review=None, learning=dict(status="disabled"),
        render_prompt_receipt=receipt,
        positive_sent_to_ltx=positive, negative_sent_to_ltx=negative,
        motion_sync_verified=False,
    )
    accepted_context = dict(context, asmo_review=report)
    text = json.dumps(report,indent=2)
    return {"ui":{"text":[text]},"result":(frames,accepted_context,text)}
