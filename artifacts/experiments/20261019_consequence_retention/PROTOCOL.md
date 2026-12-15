# Consequence retention under a finite memory budget

Registered 2026-10-19 before this study's neural fits. Separate from every PI/LeWM run.
No automation, world/actor training, or edits to previous experiments.

## Question and objective

Can a learned recurrent encoder retain a briefly observed, rare fact needed for
delayed action outcomes when predictable appearance competes for one bit of memory?
The hypothesis is **capability constraints**, not a particular arbitrary weighted sum:

minimize fixed-evidence prediction risk, subject to native delayed-outcome
cross-entropy at each supported action being at most a TRAIN-calibrated reference
risk plus 0.01 nats. A nonnegative learned multiplier enforces each constraint.
This is task/query-relative retention, not a definition of universally useful state.

## Controlled environment

At episode start S~Bernoulli(0.1), N1,N2~Bernoulli(0.5), independently.
S persists but is visible only at observation 0. N1,N2 persist and remain visible.
Eight other bits are independently resampled every frame. Each observation has
12 binary coordinates: cue mask, masked cue, N1,N2, and eight transient bits.
Frames 0..15 precede an independently randomized query action A in {0,1}.
The only nonconstant native reward is Y~Bernoulli(0.9) if A=S, else Bernoulli(0.1),
at the delayed query. Earlier rewards are zero; continuation is constant and
therefore supplies no state distinction in this particular environment.
Predict the next observation as well. No hidden S/N labels enter any world loss,
reader fit, threshold selection or model selection.

This is a controlled compression/memory problem, not Craftax or a LeWM replica.
The explicit observation score tests information allocation without co-adapting
targets. It is deliberately not a proposed observation decoder for D4MJ.

## Neural memory and exact gradient calculation

A shared neural MLP (12->32->4, tanh) predicts a 2x2 stochastic transition matrix
from each observation. Add a common, fixed diagonal-logit offset of 3 before
softmax as an initial persistence bias. All transition entries remain trainable.
Initial memory state is state 0. The deployed memory is a **sampled two-state
variable**, one bit. The observation decoder is a 2x12 Bernoulli-logit table;
the native-outcome decoder is a 2x2 table indexed by memory and query action.
Query actions never enter the encoder. There is no other recurrent hidden state,
normalization, oracle filter, supervised state assignment or straight-through
gradient estimator.

During fitting, propagate the probability of each of the two learned memory
states and exactly average conditional losses over it. This differentiable sum
is the expected loss of a sampled finite-state neural controller, not a Bayesian
posterior supplied from the environment. No decoder or policy receives the real
valued probability vector. Evaluation averages losses/actions over the two possible
sampled terminal states, rather than letting a policy read that vector as a
continuous code.

## Fixed arms and budget

Seeds 11,29,47; identical initialization, batches, data and decoder fitting.
4,000 Adam updates, batch 256, learning rate .003, no weight decay, global clip 1.
No early stopping, extensions, hyperparameter sweeps or TEST-based adjustments.

1. `predictive`: encoder receives observation risk only.
2. `sum`: encoder receives observation risk plus outcome risk with coefficient 1.
3. `constrained`: observation risk plus learned per-action outcome multipliers.
4. `outcome_reference`: encoder receives outcome risk only; feasibility control.

Observation risk is the sum of 12 Bernoulli scores, i.e. a factorized observation
likelihood, not averaged away by image width. Outcome risk averages the two actions.
Both decoders are fitted on all arms with their own ordinary proper loss and a
detached state probability. Encoder gradients use detached decoder parameters and
the arm's weights. Thus a control's outcome failure cannot be blamed on an untrained
outcome decoder. The head update scaling is identical across arms.

For `constrained`, multipliers start at 1, update by projected ascent with rate .5
on the .99-EMA factual action-conditional risks minus their thresholds, and are
clipped to [0,64]. This nonconvex optimizer has no convergence guarantee. Record
constraint satisfaction and multiplier trajectories, not just final loss.

Fit the three reference models first. On a separate TRAIN-CAL set, use 64 native
outcome draws per root/action (stored as binomial counts) to score each reference.
The reference feasibility gate requires each fit's per-action score <.36 nats.
Set each action's threshold to the mean reference score plus .01 nats. If this
gate fails, retain the failure and do not claim a tested feasible constraint.
The reference is learned; no analytic oracle sets the constraint.

## Data boundaries

Independent episode RNG seeds 2026101951/52/53/54/55 for TRAIN, TRAIN-CAL, DEV,
TEST16 and TEST32. TRAIN 65,536 episodes; CAL 16,384; DEV 8,192; each TEST 32,768.
TEST32 has twice the trained cue-to-query delay. Native reward labels are one
factual randomized action per TRAIN episode, CAL/DEV/TEST have 64 draws per action.
Source and data hashes are fixed before fitting. Hidden audit labels are in
separate files unavailable to the fitting/threshold functions. TEST opens only
after all fixed fits complete. DEV is a progress/integrity check, not a budget gate.

## Endpoints and falsification controls

Primary: held-out native outcome proper score, sampled-memory action-choice
accuracy and expected decision regret at the trained delay. Report every seed,
rare S=1 performance, mean and paired episode bootstrap intervals conditional on
the three fits (2,000 resamples). Analytic simulator probabilities are evaluation
references only, never targets during fitting.

Secondary, registered in advance: doubled delay; erase the initial cue; swap all
nuisance while holding the cue fixed; information between terminal sampled memory
and S, N1/N2, or the latest transient bits; current visible-cue positive control;
raw no-history and fixed-action baselines. Score the sampled memory, not a policy
reading its soft state-distribution vector. Explicitly check whether protecting
this reward query discards a previously irrelevant fact needed for a new task.

Success requires the constrained arm to improve delayed decisions over both
controls, satisfy the registered outcome risk tolerance, and lose its gain when
the historical cue is erased. A positive reference alone is not success. A failure
at fixed budget is not evidence that the abstract constraint is infeasible.

## Existing-data EDA and interpretation

Read only the already-open 200-root/143-episode DEV reward forks and their existing
label audits. Verify the reward formula, action outcome variation and examples of
different successor images sharing reward/continuation. No fitting or opening
sealed Craftax labels. These measurements delimit the native target's coverage;
they are not evidence that images differing at zero reward are irrelevant.

The exact finite-code enumeration and the KL/decision bound are separate from the
neural demonstration. Claims remain relative to the specified action/query family,
available cue, randomized action coverage, finite-state capacity and training budget.
No claim of universal nuisance removal, novel algorithm, learned stochastic scene
generation, spatial addressing, or current PI repair follows.
