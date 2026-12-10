# Objective provenance and boundaries

This study is not a new algorithm claim. Primary sources below support the
query-relative/predictive-state principles, not the convergence of our learners.
The earlier [source ledger](../20261019_persistence_objective_research/SOURCES.md)
and [representation review](../20261019_objective_scaling/SOURCES.md) already cover
DBC, denoised MDPs, augmentation, predictive state and stochastic-loss caveats.

- [Lehnert & Littman, JMLR 2020](https://jmlr.org/papers/v21/19-060.html),
  *Successor Features Combine Elements of Model-Free and Model-based Reinforcement
  Learning*. Inspected reward-predictive definitions, multi-action-sequence scope,
  and §6 discussion. Predicting an outcome sequence is stronger than predicting
  one policy's scalar value. The paper explicitly leaves neural input-to-feature
  learning outside its scope. Do not cite it as evidence that our neural procedure
  converges or that a task-specific reward abstraction retains an arbitrary new task.
  The downloaded primary PDF/text hashes are in `source_archive.json`.
- [Subramanian et al., JMLR 2022](https://jmlr.org/papers/v23/20-1165.html),
  *Approximate Information State*. Rechecked information-state definitions,
  state-like recursive update, observation-prediction conditions and Proposition4
  in the previously archived primary text. Reward prediction alone is insufficient
  to claim a recursively sufficient information state. Guarantees require the
  stated history/action error conditions, not merely low pooled training loss.
- [Zhang et al., DBC, ICLR 2021](https://arxiv.org/abs/2006.10742).
  Previously inspected definitions, objective and implementation distinguish
  observations by reward and action-conditioned transition differences. Our toy
  is related to that general behavioral abstraction idea; it is not a DBC trial,
  a bisimulation proof for Craftax, or a direct test of LeWM/TC/SIGReg.

## Source correction to the quoted LeWM account

`d4mj/lewm.py:271-290` computes joint prediction MSE and SIGReg. For TC it subtracts
the temporal mean before applying SIGReg. That regularizes within-window temporal
variation; it is not an explicit instruction to retain time-constant components.
`d4mj/train.py:532-558` confirms the encoder is trainable in joint mode, frozen on
export/bridge, and the world/agent readout is enabled in bridge. These facts support
changing what joint training teaches without claiming a wholly new architecture.
They do not prove that native consequence supervision solves current Raw/PI.

## Independent result versus prior work

The finite-code enumeration, native-outcome KL/decision calculation, rarity
sensitivity and all neural measurements are local controlled checks. No claim of
novelty, universal causal identification, image-scale generalization, or a selected
best D4MJ objective is made.
