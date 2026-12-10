# Does the learned predictive distinction survive distractors? Fixed CPU protocol

2026-10-19. Registered before generation/fitting. New independent synthetic
diagnostic, not a PI/encoder/actor experiment, no automation or budget extension.
Question: does the prior scalar positive result survive competing observation
targets at a fixed neural budget? This cannot establish image-scale performance.

## Controlled data

Reuse the previously checked binary process definition, not its data/checkpoints:
episode-fixed regime uniformly chooses(hidden flip, observation corruption)
(.08,.02) or(.02,.08). New split generator seeds2026101941/42/43;
TRAIN/DEV/TEST131072/8192/32768 independent72-observation episodes. Only observations
0..63 are input; observation64 is the next-step target. Signal trajectory and
target match exactly across every condition. Labels/rates/filter are not inputs
to optimization. Hidden states and event causes are evaluation-only.

Independent nuisance files provide63 fair static bits per episode in view A and
view B, plus bit-packed iid-per-time bits. Static nuisance is perfectly predictable
within a view but has no effect on the hidden bit. View A/B share the entire
observed signal trajectory and have independent static appearances: known-valid
same-underlying-process views supplied by the controlled renderer, not discovered
correspondences. No claim that arbitrary Craftax augmentation is valid.

## Six conditions

All use exactly the same64-input GRU32 and MLP[32,32,64] with tanh, no normalization.
Unused input coordinates are zero; input bits map to+/-1. Same parameter count,
initialization, ordered training episode batches and first-coordinate target.

* base1: only signal input; BCE on signal target.
* static16: signal plus15 static view-A distractors; BCE mean over16 targets.
* static64: signal plus63 static view-A distractors; BCE mean over64 targets.
* iid64: signal plus63 independent-time distractors; BCE mean over64 targets.
* crossview64: same inputs as static64; future targets use independent view-B
  distractors but identical signal target; BCE mean over64 targets.
* signal_target64: same inputs as static64; BCE only on signal target. This is a
  PRIVILEGED diagnostic of available information/target competition, not a generic
  solution: the special target coordinate is supplied by the experimenter.

Three seeds11/29/47.4000 Adam updates, lr .003, batch128, clip1, no weight decay.
No test selection or hyperparameter sweep. Fixed final checkpoint is primary;
DEV curves at500/1500/4000 descriptive only. Both fully generic prediction and
privileged-target control receive512000 signal target examples. Full targets
average across coordinates, so gradient competition/allocation is intentionally
different; this is not a claim that target budgets per observation are identical.
At most3 concurrent CPU jobs, two threads each, nice10. No GPU use.

## Metrics and separating controls

Primary: native next-signal-observation Brier, BCE and MSE versus exact64-observation
forecast; ambiguous hidden-change/outlier forecast AUROC using the prior fixed
panel definition. Paired95% episode bootstraps,2000 draws; report each seed, no
seed-population inference. Also report nuisance Brier/BCE and aggregate loss,
which can improve while the signal deteriorates. No supervised reader is needed.

Secondary: fixed threshold(native probability>.5) predicts the next hidden bit;
this is a specified binary decision diagnostic, not an actor, calibrated hidden-
state forecast or a universal downstream utility. Exact hidden-state Bayes is a
reference. No actions affect this synthetic process.

On four fixed TRAIN minibatches, measure unweighted signal/nuisance gradients
at initialization and final checkpoint, then apply actual1/D and(D-1)/D weights.
Measure norms/cosine for shared GRU parameters. Finite-batch gradient ratios are
diagnostic evidence, not proof of the cause of a fitted failure.

If static64 degrades but signal_target64 succeeds, input information is not simply
absent: the objective/optimization/capacity allocation matters. If crossview64
helps, validated view structure can help THIS benchmark; this does not locate the
benefit uniquely in an encoder, prove minimal state, or validate a Craftax projector.
If all succeed, retain the negative result against this proposed scaling failure.
If even base1 fails, do not attribute failures solely to nuisance. No extensions.

## Mathematical companion and boundaries

The proper-score excess-risk identity holds in arbitrary dimension. Finite
optimization, rare-event weighting and a finite memory budget do not inherit an
SGD guarantee. An exact1-bit bottleneck counterexample separately tests whether
proper future-observation prediction inherently prefers consequential information
over predictable nuisance. See EXACT_ARGUMENT.md. A GRU's real-valued hidden width
is NOT a measured bit capacity. This is a modest dimensional stress test, not a
demonstration or refutation of scaling to images, long horizons or many tasks.
