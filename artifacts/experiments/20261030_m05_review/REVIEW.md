# M0.5 pre-launch audit

2026-10-30. Scope: `20261030_m05_guided_fovea` implementation and protocol at **b90e61dc**, committed during the audit, against the user's
instruction to train jointly, measure regressions without requiring every module to improve, and leave the control
decision manual. Parent HEAD was `c5746837`; the audited file hashes are in `manifest.json`.

The files were being completed while this audit ran. Earlier reader-interface and frame-gathering issues were
corrected in the working tree and are **not** listed as current findings. No canonical code or experiment code
was edited by this reviewer. Checks and evidence are confined to this review folder. No world-model optimizer
updates or production experiments were run by this reviewer.

**Verdict:** the revised training update restores the intended joint gradient routes. The primary outcome's
denominator, the memory interpretation, and the health reference still need correction before launch. These are
measurement/protocol issues; the audit does not establish whether M0.5 would improve generation.

## 1. P1: primary success and even the recorded reference depend on which generated samples the reader accepts

Sources: `evaluate.py` functions `outcomes`, `summarise` and paired prediction/memory differences; `readings.py`
computes minimum effects and classifications from these summaries.

The code defines `read_ok` using the generated token's distance to its predicted class mean. `summarise` then
averages success on `read_ok`, rather than on the fixed input-eligible population. The recorded event rate is
averaged on this same generated-dependent mask. Paired comparisons keep only the intersection of both models'
accepted generated samples.

An executable counterexample (`check_cpu.py`, `cpu_checks.json`):

- 100 eligible samples, 10 verified successes, 90 unreadable generations;
- reported success **1.0**, with zero bootstrap SE, on 10 samples;
- verified successes over the eligible population: **0.10**;
- the unreadable share is reported separately as 0.90.

Reporting rejection separately does not make the 1.0 a success rate for the declared population. A model can
exclude difficult failures through its generated outputs. This also affects failed-attempt and memory comparisons.

With a fixed recorded event frequency of 0.10, accepting only the ten positive rows makes the code's **recorded**
reference become **1.0**. Thus calibration and minimum-effect calculations can move with the generator.

Correction: define input/reader eligibility before inspecting the generated outcome, keep recorded rates fixed on
that population, and report verified successes over all eligible samples. For unreadable generations, preserve an
explicit unknown category and, if needed, success bounds. Conditional success among accepted tokens may remain a
secondary diagnostic. Reader qualification and rejection coverage must be checked on real target strata too.

## 2. P1 for the claimed construct: the memory diagnostic measures the latest action path through the belief

Sources: `evaluate.py:memory_reliance`, `increment_probe.py:row_inputs`, `PLAN.md` memory readout.

The proposed intervention recomputes the same visual history but replaces only action `t-1` with NOOP in Mamba.
The denoiser's separate action input is restored to the real action. In a bounded checkpoint test:

- visual inputs and the denoiser's action were identical;
- every earlier predicted belief was identical (maximum difference **0**);
- only the current predicted belief changed (maximum absolute difference **1.26095**).

This can establish sensitivity to the most recent action via the belief path. It does not establish that the belief
retains glimpse information better, nor that a change of the diagnostic is improved memory. Such a difference can
arise in a system using only the current percept and action.

Correction: label this accurately as an action-routing diagnostic. If the protocol claims to monitor retention,
include an appropriate existing belief-content/after-exposure reading, with its limits. Neither this diagnostic
nor any other module score needs to improve for a consequence gain to be worth considering; the user explicitly
reserved trade-offs for manual interpretation.

## 3. P2: the real-token health reference is wrong for legitimate third outcomes

Source: `evaluate.py:outcomes`, `rec_end = np.where(recorded, end, start)`.

For damage contexts, `end` is the hypothesized two-health-point loss, and `recorded` means that exact event happened.
The code assumes any other recorded outcome is the unchanged starting value. Health can instead rise or change by
another amount.

On the exact first 1,000 selected contexts of each class:

| Class | Incorrect reconstructed real values | Example |
|---|---:|---|
| adjacent | 30 / 1,000 | start 3, event end 1, actual 4, code reference 3 |
| risky | 30 / 1,000 | start 2, event end 0, actual 3, code reference 2 |

A perfect reader of the actual real token is therefore marked incorrect. These counts come directly from the
stored simulator labels, not a model prediction (`cpu_checks.json`).

Correction: carry the actual observed successor value into the real-token check. Keep the event-of-interest
indicator separate from the observed value.

## 4. P2: protocol wording still exceeds the authorized claims

`PLAN.md` calls perception and memory "co-primary" and says they move with prediction. The user's final instruction
makes consequence prediction primary and the other modules regression/diagnostic readings that may trade off.
The implementation has no aggregate automatic gate, which is good; align the wording with that actual contract.

The plan also concludes that pre-outcome fixation "carries no outcome information." Choosing before the outcome
rules out selecting its realized random draw. It does not rule out fixation as a predictive context cue, especially
when the rule reads simulator state that a compressed learned belief need not retain perfectly. Preserve this as
an unresolved interpretation rather than dismissing the competing explanation.

## 5. P2: run/readout identities omit live dependencies

`finetune.py` hashes itself and the canonical P1 files, plus placement and target data, but imports the stream
implementation, save routine and schedule from v2's `finetune.py`. Changes to those helpers are not all captured by
the current resume identity. Record the helper/map/code identities actually used before launch.

Readers are refitted per checkpoint, but the evaluator saves qualification summaries and decoded predictions,
not the exact fitted reader weights, supports and thresholds. Saving that small reader artifact, bound to its
encoder checkpoint and source/data identities, would make the reading reproducible without another fitting run.
Canonical S1 already has a reader-persistence precedent; this needs no new framework.

## Verified improvements and checks

- The full canonical P1 objective is now backpropagated through the harmoniser; all parameters are trainable.
- Global clipping uses all model parameters. Per-module **actual parameter update norms** are logged from pre/post
  optimizer snapshots. This supports checking the transient; it does not prove that the transient is absent.
- A bounded GPU check on the real base checkpoint, with actual guided fixation changes, found finite full-objective
  gradients in perception, belief, denoiser, pixel decoder, TSP, change head, outcome head and harmoniser.
- Isolated routes on that batch were nonzero as intended:
  - G1: perception 0.564, belief 0.0590, denoiser 0.597;
  - TSP: perception 25.59, belief 0.968, pixel decoder and TSP head;
  - reconstruction: perception 8.685, pixel decoder and reconstruction head.
  These are raw gradient norms on a small batch, not learning results or update shares.
- Random and guided checks consumed the same CUDA RNG state. Adam moment loading passed.
- **16,384** stream records were compared: **2,020** eligible attempt frames were all assigned the Q=1 rule;
  non-attempt records, episode/time order and RNG state matched; stream resume reproduced the next records.
- The cached Q=1 placement file matched a complete rebuild, with no placement on episode-first frames.
- The current per-centre reader interface passed a focused integration check.
- The revised perception extractor handled nonconsecutive frames **515 and 1499** of one real episode on CPU and
  produced finite reconstruction/TSP cell NLLs. The older contiguous-gather problem is corrected.
- The protocol and scripts leave arm R manual and have no automatic launch/gate based on G's result.

## Scope of the verification

The reviewer ran CPU semantic/stream checks and bounded GPU forward/backward/state checks, not a production
fine-tune. Claude's own evolving evaluation smoke artifacts were inspected but are not claimed as an independent
complete evaluator run. The long evaluator and optimizer-step resume should be rechecked after the measurement
corrections, against a fixed source snapshot. A model passing these engineering checks has not demonstrated any
scientific benefit.

Reproduction modules: `check_cpu.py` and `check_gpu.py`; machine-readable evidence: `cpu_checks.json`,
`gpu_checks.json`; source identities: `manifest.json`.
