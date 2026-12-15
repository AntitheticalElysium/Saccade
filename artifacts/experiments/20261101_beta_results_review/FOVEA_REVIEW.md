# Review of learned-fovea decisions 1–2 and test G

2026-11-01. Sources: current `TEACHING.md` sections 10a and 11, `PLAN.md` G,
`landscape.py` (commits 78394abb, 32dd76f7, df5a82a2), and primary papers below. This is a review of a proposal and
its diagnostic instrument, not evidence that a learned chooser succeeds or fails.

Canonical anchors: `saccade/design/DECISIONS.md:42-46` gives the fovea both evidence and teaching roles, while
requiring unfixated entities to survive; `STEP_SPEC.md:36-42` separates world gradients and actor inputs;
`LOSSES.md:71-72` identifies the pixel teachers; `TEST_SPEC.md:87-107` separates matched-policy actor comparisons
from subsequent fixation learning. A better local teacher and a better decision-time sensor are related but
separately measured capabilities.

## Decision 1: the corrections improve the contract

The revised text appropriately withdraws the D-based cost bound, the claim that G's training loss teaches the
generated periphery directly, unconditional exactness claims, and the position-only interpretation of crop dependence.
It specifies independent noise levels, a positive conditioning augmentation, per-fixation reward checks, and
output equality with nonzero heads. These are useful concrete changes.

The agreed route cut remains a **design bet**. Sending past glimpse evidence through the belief gives learning
pressure to use that route; it does not guarantee uptake. The standing test using night information unavailable
to the periphery is more informative than testing another counter already readable in the periphery. Preserve
the strictly-past-glimpse fallback and the real-versus-generated conditioning reading.

Factorizing the physical stream away from the next fixation addresses a direct query-dependence path. It does not
by itself make glimpse conditionals or outcome heads invariant under the logging policy. The proposed all-legal-
fixation reward/termination test is therefore necessary evidence, not a property granted by the factorization.

## Decision 2: a reasonable direction with an unvalidated estimator

Useful parts: measuring before the current update; retaining a broad exploration floor; action contingency as an
additive prior rather than a hard gate; and stating separately what P1 can learn versus P3's information gathering.
Fixed pixel targets also avoid the simplest moving-token-target comparison.

Four distinctions still matter:

1. **World progress versus estimator progress.** A small head can improve at predicting a stationary world's error.
   Its current-versus-lagged output then changes even though the world learned nothing. A CPU recurrence with true
   error fixed at 1 produces apparent progress up to 0.86 from an estimator catching up. This is a logical
   counterexample, not a measured result from our future learned chooser.
2. **Fixed targets versus moving inputs.** The proposed input `b_theta(history)` changes as the encoder and Mamba
   learn. Applying a past head to today's belief is not evaluation of the complete past predictor. A two-dimensional
   basis-change example in `g_checks.json` yields apparent progress 1 despite both own-time errors being exactly 1.
3. **Progress at a view versus benefit caused by choosing that view.** Shared decoders and world features can
   improve a window even when it was not selected. Historical error change is a useful heuristic but not an estimate
   of the marginal effect of spending the next fixation there. Causal claims require the actual chooser versus a
   matched alternative, with full joint learning.
4. **Which pixel error?** Reconstruction, TSP and forward prediction have different roles. Their mixture, units,
   lag clock and calibration need defining before implementation. A whole-crop mean can be dominated by texture or
   renderer noise, and a faithful pixel renderer improving does not establish improved consequence prediction.

The proposal deliberately narrows the chooser's reward to local view learning and leaves physical prediction as
decision 4. That is a scope choice, not a consequence logically forced by factorization. Training the physical
stream on all cells does not mean fixation cannot improve it: TSP changes its representation, glimpses can improve
the belief, and denoiser features are shared. Those possible transfers need measurement. A local pixel objective
can be a practical proxy, but should not be described as already achieving the user's broader goal of teaching
starved world dynamics.

At minimum the future estimator needs a **frozen-world control**, validation against independently measured changes
in world prediction error, and a check for input-representation drift. A nonzero absolute difference under a
stationary world is a false-positive baseline, not curiosity success. Absolute progress may intentionally revisit
forgetting, but it also creates a positive bias from estimation noise. Detaching gradients does not solve either issue.

These checks do not require another nine-hour world run. They can be made on fixed saved checkpoints and replayed
histories. A protocol should distinguish this instrument validation from the subsequent matched joint-learning
experiment; success in the former does not prove the latter.

## What the cited papers actually support

- [MAGELLAN](https://arxiv.org/html/2502.07709), sections 3.2/C.2/D.1: its competence estimator has its own learned
  LLM adapters plus MLP, separate from the policy. Snapshots include the **adapters and MLP**, evaluated on the
  same raw goal. It is not simply an EMA output head applied to another learner's changing belief. It supports
  learned competence/progress as a method, not equivalence to this implementation.
- [Kim et al., ICML 2020](https://proceedings.mlr.press/v119/kim20e/kim20e.pdf): gamma-progress compares losses of
  current and lagged **world predictors**, using an oracle object encoder and specified component groupings.
  Its noise-avoidance result supports the motivation but does not settle end-to-end representation drift here.
- [Ten et al., 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8514490/): the reported 64.29% versus 34.98% mastery
  contrast is between groups identified by fitted choice patterns, not randomized assignment to our algorithm.
  It is useful behavioral evidence, not a causal benchmark for the proposed controller.

## G is useful as a descriptive map, not a veto on the chooser

I inspected its code. It reads the same raw histories and physical pixel targets across checkpoints, samples all
49 windows, caches query-independent context once per row, and separates TSP, reconstruction and forward-view
instruments. Those are sensible diagnostic choices. Uniform history fixations and the rule-confounded P1-F classes
are explicitly disclosed. Keep the resulting data.

However, its proposed decision rules exceed what it measures:

- **Flat class means do not imply an unlearnable context-conditioned map.** Construct 49 contexts with the best
  window at a different position in each. Every window's class mean is identical, while the context-aware chooser
  gains 49 times as much as any fixed choice. Therefore a flat average cannot justify dropping learned location
  selection. G's per-context arrays retain more information than its marginal ranking rule uses.
- **Progress tracking raw error does not establish irreducible noise.** If every fully learnable error halves,
  error and genuine progress correlate perfectly. A stationary-noise control is needed before that interpretation.
- **The forward-view instrument is not the production distribution or the new factorized architecture.** It decodes
  one first denoising estimate at sigma_hat about 6.67 from a noise query, not the complete three-step sample. At
  finite noise the estimate is conditional on that query; decoding its latent through a nonlinear pixel head is
  not generally the mean future pixel image. Its MSE is a point-prediction diagnostic, not a proper test of the
  full stochastic future. It can be useful without calling it the new glimpse conditional's competence.
- **Decoder changes contribute to progress.** Fixed pixels solve target-coordinate drift, not the fact that each
  checkpoint's reconstruction head changes. The separate `rec` instrument is valuable context but does not
  automatically remove this contribution or make world 1's digit-blind head a fair test of HUD learnability.
- **Signed versus absolute progress.** G ranks mean signed decreases `old_error - new_error`; decision 2 proposes
  absolute differences. They can cancel or rank differently across contexts. For example, in G's saved P1-F random
  rows at checkpoints 9 -> 10, the forward-view mean signed change is -0.000210, the mean absolute per-row/window
  change is 0.001000, and the mean absolute class-window mean is 0.000222. These are distinct summaries, not three
  estimates of the same reward. Absolute differences also need a stationary-noise baseline.
- **The bandit feasibility number is optimistic.** Best and median windows are selected on the same observations;
  the variance of their paired per-context difference assumes observing both windows, whereas the chooser sees one.
  Repeated episodes/epochs are not independent new outcomes. Treat it as descriptive, not a demonstrated sample budget.

Two concrete instrument corrections:

1. `spearman` uses `argsort().argsort()`, assigning artificial ranks to ties. Two constant vectors return roughly
   1 rather than undefined. Use tie-aware ranks and handle zero variance. On the saved arrays available when
   `review_g.py` ran, this had **not changed any actual reported structure flags**; do not portray the edge-case bug
   as invalidating the current observed maps.
2. Inter-checkpoint intervals are all 2.56M frames, but **2,500 updates early and 625 late**, not 1.5–2.5k throughout.
   A per-update EMA and these equal-frame intervals are different clocks. Declare which clock the learned lag uses.

The alignment check also changed from max to median after finding effects of stored half-precision beliefs. That
can be a reasonable engineering accommodation, but identical rounding procedures do not ensure equal induced error
at all checkpoints. Small apparent progress should be compared with that numerical floor.

The logical checks above are saved in [g_checks.json](g_checks.json), generated by [review_g.py](review_g.py).
They falsify particular inference rules; they do **not** establish how a trained neural fixation controller behaves.

## Completed G: limited positive evidence for spatial structure

G finished during this review; both worlds' ten checkpoints and `summary.json` are saved. The independent tie-aware
check on all available final maps changes zero structure flags. A pinned compact snapshot is in
[g_completed_snapshot.json](g_completed_snapshot.json).

For P1-F, the forward-view instrument passes G's split-half rho >= 0.5 threshold in **8/8 intervals after 1 -> 2**
for drink, wood, sapling, coal and random rows, and **7/8** for stone and iron. Thus there is repeatable marginal
spatial structure in this instrument; the "everything is flat" description would be wrong.

Consequence-specific excess is intermittent rather than a simple monotonic shift. Drink's forward-view excess is
+0.01045 at 2 -> 3, -0.00171 at 5 -> 6, +0.00274 at 6 -> 7, and -0.00035 at 9 -> 10 (pixel MSE units in [-1,1]).
These are descriptive checkpoint differences. They are not the effect of choosing a window, proof of a learned
curriculum, or validation of the head/EMA estimator. Preserve the evidence without using the invalid rule-outs above.

## Recommendation

Keep decision 1 as the agreed, testable architectural bet. Keep learned learning-progress fixation as a promising
candidate. Revise the estimator and G's interpretation before freezing decision 2. In particular, do not equate
better local pixel prediction with repairing gaze-free physics or the reward/death chain. The completed beta run
shows precisely why those endpoints must remain separate.
