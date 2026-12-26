# ASMO negative-prompt selection gate

Historical failure records demonstrate recorded observations, not the causal
benefit of an intervention. The v3 local audit reported 47 legacy negative
ledger entries, all consistent with the current issue mapping; 40 had a
single issue-matched candidate event and 7 were ambiguous. No historical row
had a durable source-event link or controlled efficacy measurement.

The planner now uses configured baseline negatives and static subject-specific
rules only. It does not automatically select learned terms from scene_terms or
term_counts, even when a new candidate has an exact event link. Term counts,
scene terms, candidate snapshots and ledgers remain unchanged by this selection
policy; observation recording continues. User-specified negatives are retained.
Static defaults are not claimed to be empirically optimized.

An older plan already augmented by ASMO can contain unverified terms in its
prompt text. The guarded planner rejects such a plan and requests the original
unaugmented input; it cannot safely distinguish authored terms from prior
injections. The new policy is recorded in plan metadata. The guard does not
retroactively clean existing rendered outputs, external workflow prompts, or
unmarked manually edited plans. It concerns the negative-memory selection
path, not all strategy or feedback consumers.

## External rationale

- [SelectiveNet (ICML 2019)](https://proceedings.mlr.press/v97/geifman19a.html):
  abstaining when evidence is insufficient can manage prediction risk. ASMO
  uses abstention as an engineering analogy, not the SelectiveNet algorithm.
- [NIST AI RMF 1.0](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf):
  test and assess before deployment, document uncertainty and benchmark
  performance.
- [Conservative Q-Learning (NeurIPS 2020)](https://proceedings.neurips.cc/paper/2020/hash/0d2b2061826a5df3221116a5085a6052-Abstract.html):
  historical data and distribution shift can lead to overestimated values.
  ASMO does not implement CQL; this motivates avoiding unvalidated promotions.

A future promotion mechanism requires a controlled, comparable baseline and
candidate run and an explicit outcome assessment before treating a proposed
term as a learned improvement. This release creates no automatic promotion
path and does not launch any renders.
