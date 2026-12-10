# Guided P1 pre-launch audit

Reviewed commit **3d5eea602312d8a605da96e9664e2bb38cf3e395** on 2026-10-30. The committed launcher, canonical
package and evaluator were not edited. The modified NOTEBOOK and other pre-existing files were preserved. Only
isolated audit artifacts and bounded test runs were created. **No production P1, seed-2 or full guided run launched.**

**Verdict: hold this commit's launch until checkpoint identity and the primary evaluation definitions are corrected.**
The central training mechanics are sound in the paths tested. I found no recurrence of v2's frozen-encoder/Mamba,
G1-only training error. The problems below can be repaired without redesigning the world model or adding a new
training baseline.

## Findings

### 1. P1 — Guided identity is not bound to the checkpoint; a random checkpoint is accepted

Sources: `train_guided.py:30-43`, `saccade/train.py:40-48,263-271,312-317`.

The launcher writes/checks `identity.json`, then invokes canonical P1. Its checkpoints contain canonical provenance
only: no guided script, streams, placement, rule or arm identity. The canonical validator checks the four original
source hashes, corpus, targets, torch, configuration and seed. All of those deliberately match ordinary P1 world 1.

**Actual launcher counterexample, not just inspection:** in an isolated audit directory I placed a link to world
1's `ckpt_10.pt` under `latest.pt`, with no identity file, and invoked the guided launcher with `--updates 0`.
It wrote a fresh guided identity, accepted the ordinary random checkpoint, restored exactly its model weights,
and returned normally with progress **25,600,000 frames / 15,625 updates**, doing zero optimizer steps.

Thus a checkpoint can be silently misidentified as a completed guided-from-scratch run. An existing guided sidecar
also cannot certify which checkpoint is beside it. A normal resume in an intact directory is not shown broken;
the declared identity protection is incomplete.

**Smallest repair:** carry the guided identity inside checkpoint provenance and validate it on load, in addition
to the sidecar. Refuse an existing checkpoint with no matching guided identity. This can remain in the launcher:
extend the provenance it supplies and its resume check; canonical P1 need not be redesigned. Regression checks
must reject random checkpoints, missing/mismatched identities, and changed placement/arm while accepting a valid
guided restart.

Evidence: `gpu_accept-random_r2.json`, its log, and `cpu_checks.json`.

### 2. P1 — Mass on recorded non-unlocks is not a valid false-reward criterion for stochastic forecasts

Sources: `PLAN.md:48-50`; `20261030_actor_interface/interface.py:8-14,126-138`.

The primary protocol calls the split by the recorded successor's achievement label "false unlocks". But a generated
future is an independent draw, not a reconstruction of the realized random outcome. An event absent from that one
recording may occur legitimately in another sampled future.

I ran the evaluator's **actual summary function** on a perfect stochastic counterexample: 100 histories with true
event probability 0.1, ten generated futures per history with the correct 10% event frequency, and recorded events
on ten histories. It reports the correct overall predicted and recorded rate, **0.1**, but **90% of the generated
positive mass lies on histories whose recorded outcome is negative**. That is not 90% false reward; the model is
correct. Output: `perfect_predictor_summary.json`.

The existing numerical split is a legitimate descriptive statistic. Its interpretation as a false-positive rate,
or as evidence a future was impossible, is not generally valid. This is particularly relevant to the proposed mob
interaction improvements. Outcome-selected achievement rows are sensitivity diagnostics; a stochastic model should
not be expected to assign probability one on every selected recorded positive.

**Smallest repair before interpreting guided results:** retain the descriptive splits under accurate names, but
judge stochastic reward/termination prediction with probabilities and outcomes for the same target on an
input-defined population. Proper predictive scores and context-defined rate/calibration checks are appropriate.
Keep deterministic invalid-reward contexts separate if making a literal false-reward claim. Rerun the old and new
world through the same corrected evaluator. A stored per-history predictive reward distribution plus outcome and
episode identity makes later checks possible without regenerating an entire evaluation.

The large risky-state death deficit remains meaningful as a context-defined rate diagnostic; this finding does
not dismiss that deficit.

### 3. P2 — The primary reward event and its recorded reference are different events

Sources: `20261030_actor_interface/interface.py:108-119`.

`gen_unlock_p` and `rec_head_unlock_p` are reward-head mass on bins with decoded reward **>0.5**. `rec_unlock` is
**any newly unlocked achievement**. Reward also contains health changes, so these need not coincide.

On the exact dev labels there are **10,528 achievement-unlock transitions**, but **10,405 transitions with reward
>0.5**: **123 real unlocks fall below the threshold**. In the evaluator's fixed 6,000 random histories, three
transitions have this mismatch. The approximation is often close, but it is not the event named in the protocol.

**Smallest repair:** call the threshold probability what it is and compare it with the same threshold on recorded
reward; keep actual achievement labels as a separate diagnostic. If requiring achievement probabilities rather
than reward-threshold probabilities, specify a justified event mapping instead. Do not silently compare different
events or describe the proxy as an exact unlock probability.

### 4. P2 — Random-fixation evaluation measures transfer; it cannot alone settle direct foveal benefit

Sources: `PLAN.md:15-17,48-54`; `actor_interface/interface.py:151`; `M0.5/evaluate.py:374-405`.

The primary actor-interface evaluator builds real histories and target glimpses with `S.encode`, i.e. random
fixations. This is a valid, useful test of whether guided training improves a world used under a common random
gaze policy. It also changes the acquisition policy from the training arm's guided history. A negative result is
therefore not automatically a negative result about a world used while looking at the guided locations.

The plan's assertion that "the readings below use RANDOM fixations" is also false for reading 3: M0.5's evaluator
explicitly encodes both random and guided histories and has a guided-route glimpse readout. That secondary readout
still contains the known cue issue. Randomizing the primary evaluation removes a systematic cue in that primary
population; it does not prove every secondary comparison cue-free or show that a cue-dependent model must only get
worse in every reported metric.

**Recommendation:** declare the random-policy actor reading as a transfer test. Alongside it, evaluate both models
under the same guided policy, including guided histories, if making a claim about direct actor-facing foveal
benefit. This is a two-model/two-evaluation-policy table, not a new training arm:

| Training | Random evaluation | Guided evaluation |
|---|---|---|
| Original P1 | shared random histories/fixations | shared guided histories/fixations |
| Guided P1 | same random policy | same guided policy |

Read within each evaluation column. A benefit confined to the guided column is policy-specific and does not
separate learned cue exploitation from useful attention. If only the current random primary is retained, limit
the resulting negative claim to transfer under that policy. This prevents repeating v2's mismatch between where
training acts and where success is judged.

### 5. P2 — First launch does not enforce the claimed historical-control recipe

Sources: `train_guided.py:29-41`.

Current files really do match world 1's configuration, four source hashes, corpus/target hashes and torch version
(independently checked). However, first launch simply writes whatever current provenance it finds. It never
compares that provenance/configuration with the historical control. If a source or recipe changes between review
and launch, the script accepts a different first-run recipe and only enforces that new identity on later resumes.

A CPU launcher validation test injected provenance explicitly different from the historical control and replaced
the optimizer with a recorder; the launcher still invoked that trainer. No production code or configuration file
was changed by the test.

**Smallest repair:** check the current configuration and relevant provenance against the bound world-1 control
before writing the first identity or constructing training. Pin the control identity and the evaluation plan as
part of the experiment record. This is an assertion about matched comparison, not a requirement for a new framework.

## What passed independently

### Streams and placement

`check_cpu.py` verified **2,785,280 new frames**, **336,512 reused prefix rows**, and **8,739 episode starts**,
crossing a complete episode queue pass and changing chunk length 64→256. Placement-disabled records equal ordinary
P1 records. Guided records differ only at the intended fixation coordinates. Prefix reuse and mid-episode stream
save/restore are correct. Guided share in this sample is **13.0767%**.

The complete placement array was rebuilt from the current rule and training split and matched exactly:
**2,439,791 frames; 319,344 placed (13.089%)**. Its pinned SHA256 matches; all first episode frames are unplaced.
This checks more than the submitted 553k-frame test, which did not span a complete episode queue pass.

### Initialization, nonzero learning and v2's frozen-module failure

I ran 25 production-shape updates each through canonical P1, the new launcher with guidance disabled, and the new
guided launcher. All three have identical initialization and final CPU/CUDA RNG-state hashes. The disabled launcher
matches the historical world-1 **update 25** in every recorded training metric (not timings), beyond the submitted
zero-LR update-1 check. Update 25 uses LR **2.4e-6**, so this includes real optimization.

All guided parameters are trainable, and every intended module changes. At update 2, after global clipping, gradient
norms include fovea encoder **0.00681**, belief **0.09286**, denoiser **0.11979**, pixel head **0.02275** and outcome
head **0.11264**. TSP, change map, remaining perception and harmonizer also receive finite gradients. The encoder
groups retain the **0.3 learning-rate factor**. Full G1/G2/G3 and global clipping come from canonical P1; no call to
v2's denoiser-only fine-tune occurs. The new code imports its stream class, not its training function.

These short runs check mechanics, not scientific improvement. In particular, initially lower pixel losses under
different crops are not evidence of better consequence learning.

### Restart, phase switch and numerical limits

A reduced-budget check uses the actual 16 streams, 64-step branch then 256-step/4-microbatch branch and saves at
the boundary. Training and restart preserve stream state, progress and CPU/CUDA RNG state exactly. I also resumed
from the **same actual saved checkpoint** used by the uninterrupted continuation, rather than comparing only
separately retrained prefixes.

The continuation is **not bitwise identical** on this machine. For the same-checkpoint, one-update continuation,
maximum model-state difference is **1.54e-6**, relative L2 **2.13e-7**. Belief carry/cache also show floating
differences (cache max **0.0355**, relative L2 **0.00288**). Their numerical source was not isolated. Independently
retrained prefixes show larger differences. No stream/RNG/progress mismatch was found, but I do not label this an
exact-restart proof.

There is also small variation in unchanged canonical P1: versus the disabled launcher over the first 25 updates,
maximum scalar metric differences are **2.67e-5** in gradient norm and **2.15e-5** in reward loss; the disabled launcher
itself matches historical update 25 exactly. Full details: `comparison.json` and the GPU logs. These observations
support declaring runtime numerical variation, not assuming all same-seed trajectories are bitwise replicas.

The existing targeted regression tests passed: **22 passed in 36.17s**, covering per-loss gradient routes, canonical
restart and the checkpoint selection/one-shot follow-up tests. These tests do not cover the newly demonstrated
guided identity hole.

### Resources

Clean bounded production-shape checks peak at **4.006 GiB allocated**; the phase-switch check also fits. Allocated
memory is not total device use. One earlier instrumented attempt hit OOM while another ~670 MiB CUDA allocation
was present; its logs are preserved. Clean serial retries completed. No unrelated process was stopped.

An initial audit-report serialization failure on scalar tensors was corrected in the audit script only; its
failed log is also preserved. Neither issue caused a production run or a scientific result to be published.

## Protocol and operational clarifications

- This is a legitimate **single-seed paired comparison** once mechanics and identity are bound. It does not estimate
  across-seed treatment uncertainty. A second *random* seed alone does not provide the variability of guided-minus-
  random effects. Report the pair honestly; replication of both arms is needed for that broader claim. Evaluation-
  episode intervals are not training-seed intervals.
- "Decoder unchanged" should mean the architecture/loss is unchanged and digit-blindness is an observed risk.
  A decoder learned from scratch under different exposure need not inevitably reproduce the old failure.
- The launch command starts **training only**. It does not wire the world-1 `OnSuccess` handler to this new unit,
  nor launch S1 or actor-interface evaluation. The plan should say whether those readings are manual or attach a
  reviewed one-shot follow-up. The existing selector implements the agreed rule; no new checkpoint-picking rule is
  needed. World 1 selected checkpoint 10 under that rule.
- Positive or negative results concern the complete oracle-guided training recipe. They do not by themselves prove
  a learned learning-progress chooser, value of information, or a unique gradient-allocation mechanism.

## Small pre-launch closure

1. Bind guided identity to checkpoint provenance and reject foreign/missing identities; add the first-launch control
   check. Verify valid recovery still works.
2. Correct the primary reward-event target and stochastic "false unlock" interpretation. Declare valid predictive
   calibration/readings and save their per-history evidence; evaluate both worlds with the same evaluator.
3. Clarify evaluation-policy scope and the guided secondary readings before seeing the new results. Document the
   intended post-run evaluator wiring and keep the existing checkpoint rule.

No M1 experiment, new architecture choice or additional full P1 seed is required to close these issues.

## Primary-source checks

- [JEDI, method equations 6–9](https://arxiv.org/html/2605.13013v1): encoded-real observation training and generated
  latent imagination are separate paths. Reusing its broad shape does not certify generated rewards or precision.
- [Gneiting & Raftery, 2007](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf): probabilistic
  predictions should be scored as distributions against realized outcomes; correct uncertainty must not be treated
  as a false prediction merely because an alternative event occurred.
- [Agarwal et al., 2021](https://arxiv.org/abs/2108.13264): finite training runs contribute uncertainty that is not
  replaced by large evaluation samples. This supports distinguishing episode intervals from training variability.

## Reproduction artifacts

- `check_cpu.py`, `cpu_checks.json/log`: placement reconstruction, stream/prefix/restart checks, validation probes,
  event mismatch and mathematical metric counterexample.
- `check_gpu.py`, `run_gpu_checks.py`, `gpu_*_r2.json/log`: bounded actual-launcher tests. Every subprocess is capped
  at four minutes; no long run was launched. Reduced-budget tests are explicitly labeled.
- `compare_checks.py`, `comparison.json/log`: exact state comparisons and numerical differences.
- `perfect_predictor_summary.json`: actual evaluator output on the calibrated stochastic counterexample.
- `pytest.log`: targeted existing regression tests.
