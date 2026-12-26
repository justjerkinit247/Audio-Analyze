# ASMO outcome memory versus production adaptation

The next-scene planner previously treated the top skill weight (even a default
tie at 1.0) and raw feedback flags as authority to rewrite a prompt. A separate
feedback adapter inserted global/scene adjustments and historical policy
deltas, even though good or bad observed scores do not show that a proposed
change caused improvement. Either path could also truncate authored prompts.

The production application gate now preserves the authored prompt in both
paths. Verified strategy score metadata and proposed adjustments stay
available as candidates; applied fields explicitly report no promotion.
Observation, scoring, existing weight accounting and diagnostic ledgers
continue unchanged. Plans marked with earlier injected strategy/feedback
directives are rejected before planning writes; rebuild from the original
unaugmented input. The negative-memory eligibility gate remains in place.

This change does not constrain fixed choreography, explicit user settings,
model-native motion, or Phase 4's separate same-run bounded retry/review logic.
Other consumers of raw diagnostic JSON must be audited before asserting
repository-wide isolation. No paired efficacy score or promotion algorithm is
implemented yet.

## Independent research rationale

- [Sculley et al., Hidden Technical Debt in Machine Learning Systems
  (NeurIPS 2015)](https://proceedings.neurips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html):
  hidden feedback loops and undeclared consumers are systemic risks.
- [Li et al., Unbiased Offline Evaluation of Contextual-bandit-based
  News Article Recommendation Algorithms](https://arxiv.org/abs/1003.5956):
  logged feedback is partial; evaluating alternative actions needs
  appropriate data collection assumptions. ASMO has no randomized logging
  probabilities and cannot infer the effect of untried actions from old logs.
- [NIST AI RMF MEASURE](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/):
  document uncertainty and evaluate against benchmarks before deployment.

Next milestone: define versioned baseline/candidate comparisons, recorded
context and invariant settings, targeted outcome and quality vetoes, and
conservative promotion. No GPU generation is required to test the contract.
