# H3 and same-frame fixation review

2026-11-01 evening. Reviewed attachment eb60f081, TEACHING §13, PLAN H3, RESULTS H2 and implementation commit
1596e112. Source identities are in `manifest.json`. The regression-repair work is on hold at the user's request.
No H3 launch, GPU use, learner edit, or interruption of Claude's jobs. `checks.py` is a CPU mathematical/source
check, not an empirical claim that the proposed chooser fails.

## Verdict

**Support the same-frame sensing order. Do not launch the current H3 commit unchanged.** There is a definite
multi-batch evaluation crash, and the proposed subtraction has not been established as an irreducible-error estimate.
After fixing the runtime defect and tightening the measurement/claim contracts, H3 is a reasonable bounded test of
an endogenous priority heuristic. It is not yet a decisive go/no-go test for reference-free foveation or the full
P1-F2 world model.

## 1. Definite launch blocker: priority is popped once per evaluation batch

`selection.py:301-307` evaluates:

    pred = torch.cat([stats.pop("priority")(E_all, b).cpu()
                      for b in eval_idx.split(256)]).numpy()

The first batch removes the module from `stats`; the second raises `KeyError: 'priority'`. H has 2,617 dev rows,
so full evaluation has 11 batches. The smoke's small single-batch evaluation does not exercise this path.

I extracted the actual AST block and ran it with a fake CPU predictor on 300 rows: it raises exactly that error.
Popping once before the comprehension processes both batches and returns shape (300,49). These are control-flow
checks; they do not establish the quality of a real priority model. Fix the module extraction once outside the
loop, then smoke with >256 rows. Save the priority and learner weights so a completed result can be dissected.

## 2. Residual scale is not automatically irreducible noise

The central inference in the proposal is too strong. A likelihood scale fitted around an imperfect mean can explain
the mean's remaining **learnable bias**. Faithful training blocks that scale from starving the mean's gradients;
it does not prove the scale represents only Bayes/irreducible error while the mean is learning.

Even for Gaussian residual NLL, the optimal variance with a fixed imperfect mean is conditional variance plus
squared mean bias. Restricting the scale to lighting and position pools errors; it does not identify their cause.
Rare unlearned content contributes to those pooled residuals. The learned lighting latent is also a frame-statistics
representation, not a supplied pure illumination variable.

### Exact native-likelihood check

Use the actual `saccade.model.pixel_nll`, one constant target pixel 153 (normalized value .2), and a fixed wrong
mean. The target has **zero stochastic noise**. Optimize only the logistic scale, just as the detached-mean scale
objective allows:

| Mean | Mean squared error | NLL-optimal scale | H3's subtracted variance | H3 excess |
|---:|---:|---:|---:|---:|
| 0 | .04000 | .12958 | .05524 | -.01524 |
| .1 | .01000 | .06476 | .01380 | -.00380 |

The wholly learnable larger error receives the lower score. This is a counterexample to **identifying** the
proposed score with reducible error, not evidence that H3's complete trained policy must fail. It shows a possible
feedback problem: the chooser can stop allocating attention to a region because the scale explains an error the
mean could still learn.

### The variance formula also uses the wrong observation distribution

H3 subtracts pi^2 s^2/3, the variance of an unbounded continuous logistic. The implemented pixel likelihood is
discretized on 256 observed values with absorbing black/white edge bins; its MSE uses bounded, clipped pixel means.
The two variances are not generally equal:

| Location / scale | Parent logistic variance | Actual observed-pixel variance from the 256 native bin probabilities |
|---|---:|---:|
| mu=0, s=.1 | .03290 | .03288 |
| mu=0, s=1 | 3.28987 | .68223 |
| mu=.9, s=.3 | .29609 | .12405 |
| mu=2, s=.1 | .03290 | .00000091 |

The approximation is good for small interior scales, not universally. Enumerated probabilities sum to one within
2.1e-7 in these tests. Correcting this conversion would not resolve the bias-versus-noise identification problem
in the preceding deterministic example. Clipping negative excess scores likewise does not recover a valid floor.

**Literature:** [AMA](https://proceedings.mlr.press/v162/mavor-parker22a/mavor-parker22a.pdf) gives empirical precedent
for uncertainty-subtracted curiosity, but explicitly does not guarantee exact separation and studies coefficient
and variance-width choices. [DEUP §3](https://arxiv.org/html/2102.08501) estimates risk from out-of-sample errors;
aleatoric uncertainty is a separate input, estimated from replicated outcomes when available or left unsubtracted
under stated assumptions. Its nonstationarity treatment also matters. Neither establishes that Saccade's residual
scale is already a calibrated irreducible-error estimator. RHO's reference additionally approximates generalization
relevance; it is not merely a sensor-noise estimator that can be replaced by any fitted scale.

## 3. Same-frame sensing is coherent, with an explicit contract

The supported order is:

```mermaid
flowchart LR
    A[Previous action] --> X[Observe current periphery]
    X --> F[Choose current fixation]
    B[Predicted belief] --> F
    F --> G[Observe current glimpse]
    X --> U[Correct belief]
    G --> U
    R[Reward and termination] --> U
    U --> N[Choose next physical action]
```

The fixation uses current peripheral evidence and prior belief, without viewing the unseen fine crop or future
state. In imagination, generate X first, choose f from that X and prior belief, then generate G conditioned on X/f.
X is the observation the real agent would already have, so letting the fixation policy see it is not a hidden-world
information leak. This order is compatible with the factorized observation model and a later same-step VoI policy.
[Glance-and-Focus](https://arxiv.org/abs/2010.05300) supports the coarse-preview/fine-patch sequence, not our particular
world-model training recipe.

Make the STEP_SPEC amendment concrete: fixation is no longer emitted jointly with the preceding physical action;
peripheral computation precedes cropping; a temporary decision context can contain (predicted belief,X) without
requiring two recurrent corrections. Commit one completed frame and advance the environment once. Specify whether
new reward/termination signals are available to the chooser; all information it uses must be represented in the
conditional model it queries. Actor and BC controls must share the amended information/budget interface.

The “leak removed by construction” claim needs an additional qualification. The fine-view predictor must condition
on the information used by the chooser. If the chooser uses clean current X but its predictor sees only previous X
or a substantially corrupted version, the choice can carry withheld information. Stage-two conditioning
augmentation and the training mixture must preserve/explicitly account for this distinction. A floor alone does
not supply the missing conditional information or guarantee policy-invariant outcome calibration.

## 4. H3's two learners do not have the same information contract

From `outputs` and `Priority.forward`:

| Mode | Pixel learner's peripheral input | Priority head's peripheral input |
|---|---|---|
| sr | X_t | X_t |
| fwd | X_(t-1) | X_t |

The forward learner's belief is predicted before X_t arrives; it does not erase this difference. Its chooser can
see the coarse realized outcome that the forecaster lacks. That can be legitimate example selection or a proxy
study, but it is not a test proving a leak-free forward conditional. The plan notes this limit; its interpretation
must retain it. For the proposed same-frame G|X conditional, sr is the aligned primary subproblem. Adjust the
forward task/input contract or retain it as a separately labeled auxiliary result.

Out-of-sample priority targets on the other episode half are a good protection against direct memorization of the
fit frames' scores. They do not make the variance floor valid, solve a moving-target optimization problem, or give
the full system the same information budget as a learner that never uses those extra targets. Count the head's
training data/compute and test its regression against simple baselines. A lack of recovery can result from target
noise, lag, capacity or optimization, not only unavailable pre-crop information.

H3 trains fresh pixel-mean heads on frozen mature representations, not the actual conditional diffusion model.
Even a correct mean-risk decomposition does not measure every learnable error of a multimodal probability model
(variance, frequencies, modes). Keep the conclusion scoped to this mechanism.

## 5. Minimal measurement repairs before using H3 to decide the full run

1. Fix the multi-batch crash; exercise >256 evaluation rows before a long run. Save final learner/scale/priority
   weights and source/data/seed identities. The current code saves loss arrays and one scalar priority correlation,
   which would be insufficient to diagnose a floor failure afterwards.
2. Log error, proposed floor, and their difference by light/region and stage, including negative-score fractions.
   Call the floor a candidate heuristic until its calibration is checked. Use variance consistent with the bounded
   pixel loss or explicitly declare and validate an approximation; fixing units alone does not identify noise.
3. If claiming subtraction helps, compare to an otherwise identical **predicted-raw-error priority head** using the
   same extra data/compute. Uniform versus priority tests whether that whole policy helps; realized excess versus
   priority tests deployment/estimation, not uniquely the value of noise subtraction. The original three arms can
   be run under that narrower interpretation rather than requiring extra arms for every possible question.
4. Fix the rank statistic at `selection.py:305`: double argsort gives an arbitrary ordering to ties. Two flat score
   maps produce correlation **1.0** in the exact check despite no ranking information. Use average ranks, flag
   constant rows and report their frequency. Correlation with a single noisy realized error is descriptive, not an
   identifiability test for expected pre-crop priority.
5. Retain the sr/fwd information distinction, natural held-out loss, conditional/rare-region tradeoffs and actual
   cost. Do not conclude that failure rules out endogenous foveation or that success proves aleatoric separation.

Two small efficiency issues: `main` still trains an unused irreducible-loss reference for every mode even when only
the three reference-free arms are requested (`selection.py:294`); the excess arm computes all-window predictions
twice (`:177` and `:183`). These are avoidable runtime costs, not scientific dependencies of the new score.

## 6. H2 checks

I compared all saved window-loss arrays, not just printed means: **sr/fwd uniform and learnability reproduce H
bit for bit**, maximum absolute difference zero. This supports instrument reproducibility. It does not remove
the need-arm tie defect or validate a causal explanation of its loss.

In the fit corpus, pre-eight-frame contexts plus NOOP actions give **3,246/62,113 = 5.23%** flat-need opportunities
under the declared common-noise comparison. The early-context subset alone is 2.25%; “about 2%” does not include
all NOOP cases. This is a source/data opportunity count, not an observed count of every numerical tie. No attribution
of the entire forward deficit to those frames is made. Likewise, 46% faced-tile selection alone does not prove the
whole deficit was caused by starving other windows.

The measured small product margin reasonably supports a simpler first chooser without the costly need term.
It does not establish that task relevance is unnecessary in all settings. Preserve H2 as the policy actually run.

## Decision for tonight

- **Same-frame timeline:** support it, with the observation/action/conditioning contract above made explicit.
- **H3 at 1596e112:** do not launch unchanged. Fix the runtime defect and the misleading rank statistic, preserve
  enough floor diagnostics/checkpoints, and narrow the claim to the tested score and information regime. Then it is
  a useful bounded candidate test. A broader “endogenous noise floor recovered” claim additionally needs calibration
  and a subtraction control; an overnight full-system decision still requires its own reviewed implementation.

No fix is made to Claude's code by this review. Reproduction:
`.venv/bin/python -m artifacts.experiments.20261101_h3_design_review.checks`.
Native likelihood calculations, exact AST evaluation failure, proposed pop-once CPU check and rank counterexample
are in `checks.json`; H2 array comparisons and opportunity counts are in `h2_checks.json`.
