# Matched PI memory investigation — interim status

2026-10-19. The two original diagnostics and frozen longer-history/mob-access controls are complete in
[`../20261019_pi_failure_localization/REPORT.md`](../20261019_pi_failure_localization/REPORT.md).
The new continuation's scientific outcome is **pending**. Launch, lower TRAIN loss and completed snapshots are not results
about useful memory or actor readiness.

**Host verification,11:27–11:29 AEDT:** four of six native model outputs are complete: both parents and both seed1
continuations. Seed2short evaluation is running, followed by seed2long; belief extraction/readers and secondary scores
remain queued. Both memory services are active; generator service inactive; GPU100% on the registered frozen evaluator.
No failed check, restart, source edit or budget change. All29 queue hashes and all27 unique source-file hashes embedded
in the four completed evaluations match. All four preserve weights, have BN0 and dummy-future effect0.

Independent CPU validation confirms145 distinct DEV episodes, disjoint from all continuation FIT/CAL/AUDIT episode sets
(6,241/744/770), which are also pairwise disjoint. The length15 diagnostic-reader tape uses2,720/353/329 distinct episodes
in those partitions. AUDIT is not world-held-out: the original world previously saw TRAIN. The reused FIT-fitted
real-successor drink control has AUROC.999893/AP.997001 on88 decrements in88 episodes; no new calibration. Evidence is
`verification_20261019_1130.json` (actual timestamp11:29). Comparative efficacy remains pending both seeds and all readers.

**Host verification,10:26–10:32 AEDT:** all four fixed3,000-update arms and their final TRAIN-AUDIT checks are complete.
The serial native evaluations are running: `parent_s1_u0000.pt` is complete; seed1short is evaluating its63-observation
condition after completing15. The allocator warnings did not terminate the process: subsequent progress was recorded.
Both memory services are active; the generation service is inactive. All29 queued source hashes still match. No restart,
budget extension or source repair was needed.

The saved parent has145 roots from145 distinct episodes, both15/63 history conditions, teacher/recursive forecasts and
eight samples. Its weight digest is unchanged, BN count is0 and measured dummy-future effect is0. The native scorer's
existing pre-evaluation `scores.json` is explicitly incomplete with zero models; frozen belief and secondary scores are
not yet available. All three scorers require six models for their completion flag. No interim contrast is interpreted.
Parent output SHA256: `51e50510e851c6480f8a8687fd75e0bb5ef2f2e11cdecf9114e06eaf248028d7`.

**Scope update,09:40 AEDT:** the user asks for objective discussion/cheap screening instead of another hours-long model
training study. The unstarted generator service was stopped. Finish this fixed memory study and its frozen measurements
only; `codex-pi-memory-finish-20261019` now performs the completion formerly queued ahead of generator training. All29
original source identities still match. The old queue description below is retained as history and superseded by
`OBJECTIVE_SCOPE_CHANGE.md`; do not restart generator training. No final memory scores yet. At09:39 both seed1 arms and
seed2short had completed3000; seed2long was starting its final1500→3000 stage. No automatic budget extension follows.

```mermaid
flowchart LR
  A["Same frozen Raw / same PI seed"] --> S["Short15 continuation"]
  A --> L["Longer-real-history continuation, up to63"]
  S --> E["Same145 DEV episodes / targets / readers"]
  L --> E
  L --> R["Same long-trained weights, reset history to15"]
  R --> E
  E --> C["Resource timing, world-addressed recall, H1–H16 recursion"]
```

The paired studies preserve targets, actions, Gaussian/Gumbel streams, objective, optimizer and3,000-update budget.
Uniform starts avoid the retired fixed-suffix sampler's terminal-position cue. Continuation updates are **additional** to
the original PI u3000 parents; the comparison does not conflate this with from-scratch training or a published LongMamba.

- Full36.7GiB cache SHA verified. Each arm receives720,000 scored target transitions. FIT/CAL/AUDIT episode separation is
  retained; original worlds previously saw TRAIN/AUDIT, while the145 DEV episodes are world-held-out and already opened.
- Existing replay-label overlap exact. Renderer arithmetic has isolated half-integer rounding differences, documented in
  the execution amendment; every model uses the recorded RGB. Frozen encoder old-overlap maxabs.001953125, mean5.27e-7;
  no encoder/BN updates. World BN0.
- Native short loss/statistics exact, gradient difference3.06e-10; old-prefix gradient norm.001015; dummy-future effect0;
  full two-update optimizer/RNG resume exact. Accepted mechanics use recorded numerical tolerances, with failed attempts kept.
- Counter-history tracker: ordinary food49/49 and drink65/65 drops have identifiable timing from63 observations, versus0
  from15, **given privileged past-reset annotations**. This proves the counter summary can resolve them under those inputs;
  it does not prove all annotations are directly recoverable by PI from RGB.
- New-cache positive controls reuse the original FIT-fitted successor head: AUROC1.0 health/food/energy; drink.999893,
  AP.997001. No new fitting or DEV calibration. Exact-current-copy drink delta MSE.05560 versus fitted real successor.00408.
- Most recent verified stage at09:24: all four arms completed1500; s1short completed3000, s1long saved2525. The original attached
  process was interrupted; source-verified full-state resume now runs detached. Read the **host** service/logs for current
  status, not this timestamped snapshot.

Immediate user services: `codex-pi-memory-20261019` runs the fixed continuation/native evaluation schedule;
`codex-pi-generation-20261019` waits, then runs belief localization and the separately registered frozen conditional-head
study. Neither modifies original experiments. The queue pins29 source/control identities and waits on conflicting GPU
research processes. A failed check stops the queue for inspection; failed logs are retained. Hourly thread follow-up is
active under `finish-pi-memory-and-generation-investigation` until analysis/reporting finishes.

Interpret the WHITEBOARD questions separately. This experiment tests whether training longer observed histories exposes
consequence information and improves world-addressed retrieval. It does not establish nuisance invariance, compact chance,
persistence of sampled unknowns or actor decision value. The stochastic study is a separate diagnostic of conditional
generation, including a matched mean head and explicit sampling cost. PI_ENTER and actor training remain excluded.

Authoritative files: `PROTOCOL.md`, amendments, `mechanics.json`, `QUEUE_CONTRACT.json` in the stochastic study,
`artifacts/eda/pi_memory_v1/{evaluation,training}`. Final native and belief scores are not complete yet.

`SECONDARY_SCORING_NOTE.md` completes the already registered path/danger/cohort checks using a separate CPU scorer after
the saved native and belief predictions are complete. It adds common-camera paired retrieval comparisons, avoiding
comparison of differently selected camera-correct cases. It changes neither active training nor the primary operational
memory threshold. Actor training remains held, regardless of any individual proxy improvement.
