# P1-F2 proposal review and relation to the regression repairs

2026-11-01. Reviewed TEACHING §§10a, 12, 12b, PLAN H/H2, RESULTS H, selection.py, the current M0 implementation,
and STEP_SPEC/CURRICULUM/LOSSES. `manifest.json` pins the reviewed files; Claude is editing in parallel. No changes
to Claude's source, no GPU work, no process stopped, no P1-F2 launch. CPU checks here are logical code/score checks,
not learned-model interventions. The completed regression evidence is in `../20261101_regression_localization/`.

## Verdict

The direction is worth pursuing: separate the gaze-invariant wide-field forecast from the requested fine view;
use an exploration floor and a learnability proxy to allocate P1's fine-detail training; later choose observations
for decision value. H provides bounded evidence for selecting training crops, and H2 asks a useful remaining
question. It does not yet specify a complete, launch-ready P1-F2 learner. The score's information timing, signed
composition, reference, and conditional generation regime need concrete contracts rather than inferred defaults.

In particular, an offline crop curator and a pre-outcome gaze policy are different objects. This matters because
the query shortcut has already been measured, and because the actor will choose queries under a different policy.

## 1. What the architecture change gets right

The appropriate family is

    q(X_next | H, action) q(G_next | X_next, H, action, fixation),

where X is periphery plus viewing conditions and H includes past foveal evidence. The current crop query cannot
cause a different peripheral future. The factorization supplies a useful view model for later VoI without requiring
a separate hidden simulator state. Shared parameters still allow transfer, and TSP still trains peripheral detail.

TEACHING 10a correctly retracts earlier claims: a valid factorization does not guarantee exact learned samples;
teacher-forced glimpse training does not backpropagate through a generated peripheral sample; the old D readings
do not bound the cost of deleting direct past-glimpse access. Routing that evidence exclusively through Mamba remains
a design bet. It fits the real actor's belief-only interface, but useful past glimpses must measurably inform later
physical forecasts. A small average G1 difference cannot price a rare threat's loss.

Independent modality-noise conditioning has precedent in [UniDiffuser](https://arxiv.org/html/2303.06555).
[Cascaded diffusion](https://arxiv.org/html/2106.15282v3) supports augmenting the conditioning input to tolerate
generated samples. Neither validates our asymmetric mask, recurrent evidence bottleneck, three-step sampling, or
chosen augmentation level. Training on noisy real peripheral tokens and generating from sampled peripheral tokens
must be checked separately. Real-conditioning success alone is insufficient—the regression diagnosis demonstrates
precisely this general risk, although it is a different stage/input from the new glimpse conditional.

The inspected `saccade/model.py` still has the original joint, single-sigma denoiser. I did not find the proposed
factorized implementation in the inspected repo/worktrees/scratch filenames. Treat “decision 1 built” in TEACHING
12b as unverified implementation status, not evidence that its mask/cache/noise tests passed. A separate unpublished
implementation may exist; it must be identified and audited before launch.

## 2. The score must respect the gaze policy's information timing

`selection.py:103-116` scores the actual target crop against the learner's prediction for all 49 windows.
TEACHING 12b explicitly permits full feedback on stored P1 frames. That is legitimate **offline training-data
selection**. It is not a chooser executable at t when fixation for t+1 is selected from the current belief and action.
The real fine pixels and the realized future are not available then.

There are two coherent contracts:

1. P1 deliberately uses a retrospective curriculum teacher. Say so. It teaches the model, not an executable gaze
   controller. Demonstrate generalization to pre-outcome/random/VoI query policies. Target-dependent crop selection
   can still bias the glimpse conditional and outcome heads, even if the physical marginal is structurally protected.
2. The actual chooser sees only pre-outcome H/action. Full offline scores train an estimator of expected learnability
   from those inputs; use that estimator for the actual fixation. Then estimator generalization and ranking are part
   of the test, not already established by H's oracle full-feedback selection.

An alternative same-frame peripheral-then-foveal sensing timeline would need an explicit STEP_SPEC amendment; it
cannot be introduced silently. A permanent floor gives support, not proof of conditional calibration. The earlier
head refits empirically show why broad query coverage matters.

The population counterexample in `selection_checks.json` makes the retrospective case precise: an unseen binary
outcome has probability .5, and a curator chooses query equal to that outcome on 80% of examples, uniformly otherwise.
The optimal logged posterior at query 1 is .9, while its true passive-query probability remains .5. Every query has
support. This is a logical identification example, not a measured H/P1-F2 failure; it shows why target-dependent
curation plus a floor does not by itself establish an interventional view model. Independent-query calibration
data or a valid selection correction would be needed if using that information-rich teacher.

## 3. Two exact chooser cases need correction/explicit interpretation

`check_selection.py` extracts the **actual AST branch** from the reviewed `selection.py:137-147` and executes it on
CPU tensors. Source SHA and branch are preserved in `selection_checks.json` / `selection_branch_snapshot.txt`.
These are exact code counterexamples, not learned-world performance claims.

### Signed learnability is not a nonnegative priority

The product is `need * (student_loss - reference_loss)`. RHO's loss difference may be negative. Example:

| Window | Need | Learner minus reference | Product |
|---|---:|---:|---:|
| A | 1 | -.02 | -.02 |
| B | 5 | -.01 | -.05 |

Plain learnability chooses B; the product chooses A. Increasing need penalizes B. Thus the product is not guaranteed
to mean “prefer need, modulated by remaining learning” once scores cross zero. This is relevant late in H: on its
saved dev scoring arrays, 64.5% of super-resolution differences and 45.9% of forward differences are negative at
6,000 steps; all 49 are negative in 7.0% and 1.1% of rows respectively. These are H held-out score frequencies, not
measured H2 training-selection rates (`reference_scores.json`).

Specify a sign/normalization policy before interpreting the product as the proposed mechanism. A nonnegative
reducibility transform with a declared all-zero fallback, or a positive need prior combined with a signed score in
log sampling probabilities, are possible working choices. They are different algorithms; this review does not pick
one retrospectively using H2's outcomes. If negative scores are intended to mean negative expected training benefit,
the product can deliberately penalize high-need regions; that interpretation has not been validated for this proxy.
This is a semantic requirement, not a claim that multiplication of signed values is always a programming bug.
Do not call negative scores impossible or simply subtract a row-dependent
constant without checking how that changes a product's ranking.

### Flat need selects the first crop, not a neutral policy

The need-only arm takes `argmax(need)` on 80% of frames. Identical scores choose window 0. With the .2 uniform floor,
its probability is .8+.2/49 = **80.41%**. The exact-branch CPU check obtains 80.74% in 10,000 coin draws.

Need is explicitly set to one before the eight-frame context is available. It is also constant for NOOP versus NOOP
under common randomness. In the H fit corpus, **1,878/62,113 = 3.02%** of actions are NOOP, and **1,400/62,113 = 2.25%**
of frames precede the eight-frame context. These sets overlap; do not add the percentages. The actual learned GPU
path can add numerical differences, so these counts are opportunity counts, not an empirical count of all ties.

Random tie-breaking or an explicit uniform fallback is needed for a neutral flat-score control. The same issue can
arise for all-zero clipped learnability. The additive base does not itself create a probability floor under hard
argmax: `argmax(1+C/mean(C)) == argmax(C)` for nonflat C. Only epsilon supplies a sampling floor in that arm.

The relative normalization also erases absolute confidence: a single contingency entry of 1e-9 yields maximum need
50 and mean need 2. A tiny uninformative map can therefore receive the same priority shape as a strong one. This
does not prove current maps are noise, but it contradicts assuming that tiny early maps automatically yield uniform
selection. Declare warmup/confidence/softness rather than deriving it from the normalization.

Do not kill or silently overwrite a running H2. If it used this branch, preserve its result as that policy's result;
correct the intended neutral control before relying on it for the full-run decision.

## 4. A reference is an estimated competence baseline, not ground-truth irreducibility

[RHO-LOSS](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf) supplies a principled approximate
selection objective; its reference is trained on a separate holdout distribution for the same prediction task.
[JEST](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ff8d608f6dcebec401df78ca76617e95-Abstract-Datasets_and_Benchmarks_Track.html)
also depends materially on what the reference knows. Neither guarantees an arbitrary pixel-loss difference isolates
noise, especially while representations and decoders change.

H uses fresh uniformly trained reference heads on the other episode half, with the same frozen inputs as its learner.
TEACHING 12b also proposes P1-F's own TSP/forward heads as a possible reference. Those are not the reference that
produced H's result. The guided forward head has measured view dependence; it may mark precisely the desired
consequences as unlearnable away from the hand window.

Specify which task/inputs/noise level each reference matches. A same-frame TSP reference that sees the real peripheral
outcome is not an irreducible-error estimate for a history-only future prediction. It can remove noise predictable
from that observed frame without identifying randomness that was unpredictable beforehand. Pixel targets avoid
cross-encoder coordinate comparisons, but do not solve this information mismatch or the reference's blind spots.

Action contingency is a useful model-derived **priority heuristic**, not a measured probability of future decision
need. It can miss exogenous threats and remote consequences; its common-noise first-call contrast is not a calibrated
causal effect or the full predictive distribution. Keep those limits when invoking need-times-improvement theory.

## 5. H is promising evidence for a subproblem, with real limits

The matched initialized heads, frame order, crop budget and uniform control make H a legitimate test of crop selection
on frozen features. It shows useful mid-budget data efficiency. It does not prove joint encoder/belief/generator
learning benefits, a pre-outcome score estimator works, or the selected views have decision value.

The declared claim—uniform's final held-out loss in clearly fewer steps—was not met. RESULTS H says so correctly.
“Never worse at the end” in TEACHING 12b is too strong: the forward all-random-window loss is about **2% worse**, and
the DO frames' other-window loss about **5% worse**. Preserve the tradeoffs and one-seed limitation. Mapping “ten crops
per frame” to P1's ten epochs is a coverage analogy, not a transfer of learning curves from a fresh head on mature
features to a jointly moving representation.

H's recorded times are sr uniform **58.9 s**, learnability **885.4 s**; forward uniform **50.1 s**, learnability
**995.8 s**, before adding reference fitting. These are not exclusive-GPU throughput benchmarks, but there is no
demonstrated wall-time speedup. All-49-window scoring can be appropriate for an instrument and still be too costly
for a nine-hour P1 run. Benchmark the complete intended loop, including reference, contingency, estimator updates,
two-stage sampling and cache commit. An amortized/cheap score changes what was tested and needs its own comparison.

H2's uniform/learnability reproduction arms and need-only/product arms are a sensible separation once the score
semantics are correct. Need-weighted loss also uses a model-defined, class-enriched target; report the natural random
rows and actor-interface/physical checks alongside it. A score improvement on that weighted target is not an actor
gain. Keep all arms on the same factorized architecture, teacher, schedule and budget. Comparing only the new joint
package to historical P1-F would not identify the chooser's contribution. A full-run uniform control is needed for
a claim against random fixation; a need-only control isolates just the learnability modifier. No automatic control
launch is proposed here.

## 6. Remaining architectural obligations before a full run

- Nonzero-weight functional equality of physical outputs under every legal current query; no query/noise-group path
  through modulation, memory, positions, pooling or caches. Preserve legitimate past evidence through the declared route.
- Correct separate sigma conditioning, positive conditioning augmentation, and real-versus-generated conditioning
  tests. Sampling commits one frame and advances Mamba once. Chunked and streamed histories agree.
- Per-fixed-query reward/termination **marginals integrated over generated glimpses** agree within sampling error.
  Different realized informative crops may legitimately give different posteriors. The factorization does not
  guarantee outcome calibration or prevent reward exploitation by a later fixation policy.
- A useful-glimpse-to-belief test, especially night evidence not already available peripherally. P3's actor reads
  the belief; rendering prettier glimpses without retaining their information does not establish a VoI substrate.
- Explicit actual score, reference, information timing, exploration/tie/sign behavior, checkpoint identities and
  full-loop cost. These are consequential contracts, not requests to debate every width or optimizer number.

## Architectural fit of the proposed regression repairs

These are separate from P1-F2's chooser experiment; see [REPAIRS.md](REPAIRS.md) for the concrete training proposal.

| Repair direction | Existing component | Evidence/status |
|---|---|---|
| Broader gaze coverage for outcome learning | Reward/continuation heads and the evidence they read | Frozen native-head refits demonstrate partial table recovery, with guided-gaze tradeoffs. |
| Better numerical sampling | Physical and then conditional glimpse samplers | Step/churn changes repair part of death/count deficits; no blanket wake/reward repair, and the new factorized model needs its own readings. |
| Learn correct generated consequence distributions | P2 sampled-forecast objective through the existing denoiser and outcome probability heads | Proposed matched test, not a demonstrated fix. Current P1 outcome losses use real successors; current P2 detaches outcome samples. |
| Preserve useful foveal evidence | Belief correction/Mamba | Required by the global actor interface; new factorization's belief-only route remains an empirical bet. |

None of these requires adding object records or a spatial store to repair a visible energy-9 wake. Those increments
address other requirements; they should enter on their own evidence. The same repairs remain compatible with them
because they change training/readout/sampling at existing interfaces rather than replacing the belief-MDP loop.
