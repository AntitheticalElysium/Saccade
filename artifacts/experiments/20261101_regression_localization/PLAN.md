# TSP/periphery regression: checkpoint localization, predeclared 2026-11-01

Question: what can the completed full beta-TSP run establish about why the physical/outcome regressions arise,
and what repair is actually indicated? No nine-hour run or canonical learner change in this protocol.

## Distinctions

- Original P1 -> P1-F is historical and changes both guidance and pixel teachers. It cannot identify a single cause.
- P1-F -> beta-TSP is a matched full-training teacher intervention. Timeline observations identify onset, not
  mediation through noise. Cross-model component swaps are excluded because their representation bases differ.
- Frozen-readout / gradient diagnostics can establish accessible information or a local update effect, not claim
  that joint training or a full learned controller succeeds.

## D1: native observation/reward/death path and timeline

Use the first 200 dev episodes, the existing actor-interface selection code/seeds, and capped input-defined random,
risky, adjacent, sapling contexts plus outcome-selected table/wake-up/zombie/cow/skeleton diagnostic cohorts.
Cap 256 rows per class (random 512), sampled once before model loading, common rows across all checkpoints. All
achievement rows are recall diagnostics, never estimates of an unconditional event probability.

Full natural histories are encoded with native Mamba/encoder for both S1 random gaze and guided gaze. No labels enter
the model. Read checkpoints 1,3,5,10 of P1-F and beta. Original P1 checkpoints 1,5,10 are descriptive references.
Two independent production samples per history, same RNG per model/policy, after eight context frames. A smoke
with 12 episodes/eight rows is only an instrument/runtime check, never scientific evidence.

For each native real or generated percept, keep the entire outcome distribution:

1. Reward-bin probabilities, positive/negative reward probabilities and expected reward.
2. Death marginal: sum_r q(r|belief,percept) q(death|belief,percept,r), summed over all native bins. This uses no
   recorded reward and exactly evaluates the model's joint factorization (rather than sampling-error in reward).
3. Death conditional on the recorded reward, explicitly an oracle-conditioned diagnostic.
4. Brier score / reward NLL on real percepts; aggregate generated predictions per history against the recorded
   outcome, with episode-cluster uncertainty. Stochastic outcome-selected rows cannot validate calibration.
5. Cache native (belief, percept-embedding) real/generated features and labels only for a potential **readout
   diagnostic**. No untrained or foreign checkpoint head is applied across representation bases.

Also read the fixed physical-state/re-render noise panel at every checkpoint. Compare raw normalized-token variance,
not cross-model latent reconstruction error as semantic success.

Instrument checks: repeat an endpoint batch with the same RNG; exact marginal equals a high-count reward Monte
Carlo estimate on fixed features; explicit marginal is in [0,1]; source checkpoint hashes and all row identities
saved; native on-real reward readings agree with the existing interface on the same rows to numerical tolerance.
Checkpoint scope/rows/seeds stay fixed after the smoke. Runtime is measured before executing the complete matrix.

Interpretations:
- Real-input reward already declines: locate regression in perception/belief/readout path, not solely sampling.
- Real-input model-joint death is poor while oracle-reward death is good: an oracle-conditioned reference concealed
  part of the outcome-chain deficit. It does not by itself prove which head's training caused it.
- Joint real-input readings stay good but generated readings decline: generation/out-of-distribution readout gap.
- Loss/noise improve before or during semantic decline: reject treating either proxy as a sufficient repair gate.
- Timeline correlation is not causal mediation; no statement that "noise caused X%".

## D2: after D1, if real-input reward regression exists

Amend the protocol with an exact, bounded readout-accessibility test before fitting anything. Natural train data,
separate validation/dev episodes; full native reward/continuation objective and matched budget, no rare-class
reweighting. Frozen features are a diagnostic only. A successful refit proves retained predictive accessibility;
failure is inconclusive without fitting/power controls. A proposed production fix still needs full joint validation.

All negative results retained; preserve checkpoints, canonical code and Claude's fovea work. No automatic long
training queue. Source and data hashes saved with outputs. Diagnosis and any candidate repair will be reported
separately.
