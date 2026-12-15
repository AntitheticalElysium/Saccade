# One controlled overnight loss test: proposed, not launched

## Decision and estimand

The completed short forks establish a local TSP-teacher effect on sensory nuisance, not that faithful caused the whole historical regression. A from-initialization comparison is the remaining direct way to test whether a specified TSP replacement prevents those problems under this recipe. One nine-hour run can answer that matched-seed question; it cannot establish performance across world seeds or uniquely identify sensory noise as the mediator.

Recommended candidate if the aim is a useful compromise: keep P1-F's faithful fovea reconstruction and detached scale fitting, change ONLY the TSP mean teacher to the tested logistic-scale beta analogue. Exact teacher: `stopgrad(exp(clamp(log_scale, min=-7))) * discretized_logistic_NLL`, averaged exactly as in the short BM arm. This is not Gaussian beta-NLL, not a new per-event weight and not a literal restoration of original P1. Its units and gradient strength are part of the tested treatment. The shared decoder and group harmoniser mean that keeping the reconstruction formula does not hold its entire optimization trajectory fixed.

If the priority instead is the literal historical question "would old TSP have avoided the regression?", substitute a predeclared old-TSP NLL restoration arm. That is a different experiment. Specify the scale-gradient/lighting contract explicitly; the short NM arm detached the scale teacher and is not the complete historical old recipe. Do not call a beta result evidence for that unrun counterfactual.

## Matched contract

- Start from the exact P1-F initialization and seed-1 random streams; retain P1-F's current hand-guided placement, all corpus/splits, frame budget, sequence lengths, optimizer/LR schedule, clipping, encoder LR, architecture and other losses. No learned chooser, new attention objective, rebalanced rare events or changed sampler in training.
- Compare with the existing full P1-F run, not original random-gaze P1 alone. All physical readouts use common contexts/actions and sampling seeds. Keep production Euler-3/churn-1 as the primary sampling condition. Predeclare Euler-8/churn-0 and Euler-32/churn-1 as secondary diagnostic conditions for both arms, not a best-of sampler score.
- Bind the changed teacher and all unchanged recipe/source/data identities before launch. The disabled wrapper must reproduce at least one actual nonzero-LR update, all relevant gradients and a checkpoint/resume step. Loss agreement at update 1 with LR zero is insufficient for training equivalence. Separate output directory; no overwrites.
- Keep the original fixed budget, checkpoint/monitor selection and automatic evaluation rules. No extension after inspecting outcomes.

## Readings and falsifiable interpretations

1. Manipulation check: the fixed physical-state/re-render panel, by natural light, measures how much fresh static enters normalized peripheral tokens. Report the real digit/entity information retained as well. Lower noise with lost entities is not a success.
2. Physical prediction: checkpoint-bound newly fitted readers, with real-frame reader errors and unknowns, for entity kind/counts; independent scene/transition readouts; existing reward and termination actor-interface readings; joint real-vs-generated distribution checks. Use each model's real-reference movement projection only as a secondary geometry statistic, never a cross-model success probability.
3. Preserve the demonstrated gain: real-crop digit/icon reconstruction and verified generated wood/drink appearances/increments. Test the hand-rule crop AND another crop fully containing the same counter, plus consistent DO/NOOP counterfactuals. An improvement only at the rule crop does not remove the view gate.
4. Keep bright and dark strata separate; retain per-step/noise diagnostics, weighted route gradients, clipping and actual parameter-update norms. This distinguishes current sensory static, optimizer effects and future physical uncertainty without claiming a precise mediation percentage.

Noise decreases, useful evidence remains, and physical-generation deficits decrease against the matched full P1-F control: evidence that this TSP replacement helps this recipe, consistent with the proposed mechanism. Noise decreases but generation does not improve: reject noise filtering as a sufficient fix at this setting. Only G1/C2ST improves: no physical-world success claim. Noise does not decrease: the hypothesized filtering intervention did not work; the recipe comparison remains valid, but the noise mediation test was not achieved.

The existing strong gaze dependence and weak hidden-state discrimination are separate deficiencies. No claim is made that this loss change or a future learned chooser automatically fixes them. The overnight run is worthwhile as one clean comparison if that uncertainty is the decision to resolve; it is not a confirmed repair waiting to be run.

## Discussion clarification: recommendation, not an approved implementation

The alternative diagnostics in ALTERNATIVE_TESTS.md are not prerequisites. Re-rendering complete frozen prefixes is relatively small, but forecast sensitivity to noisy evidence need not be a mistake. Independently re-rendered TSP targets would give a useful different mechanism test, but need new data preparation and controls. A first-checkpoint comparison leaves mature generation quality unresolved. Given the six completed joint-learning forks, use of one overnight slot for a fixed-budget recipe comparison is reasonable without adding these to the critical path.

The recommended teacher is the EXACT BM mean teacher, not a Gaussian likelihood, an interpolation of two existing scalar losses or a new weighting schedule:

```python
ls = tsp_log_scale.float().clamp_min(-7).detach()
L_tsp = (ls.exp() * pixel_nll(tsp_mean, ls, pixels)).mean()
L_rec = ((rec_mean.float() - (pixels.float() / 127.5 - 1)) ** 2).mean()
```

Keep the native faithful detached-mean scale NLL for BOTH routes, its detached lighting input, its weight and its location outside the harmonised groups. Keep G1's diffusion target/loss unchanged. TSP still predicts a crop's pixels from peripheral tokens plus predicted belief and viewing conditions; this is not a new periphery reconstruction module or a change to future latent regression. Do not apply beta to the reconstruction term, diffusion objective or scale-fitting term. No additional loss multipliers or new beta warm-up.

Scale weighting weakens ordinary logistic NLL's preference for small-scale, well-fit pixels. It does not make large-scale examples less important than MSE at every residual, and is not an exact halfway point between logistic NLL and MSE. For the continuous, untruncated logistic density only, the mean derivative changes from tanh((mu-y)/(2s))/s to tanh((mu-y)/(2s)); the actual implementation uses discretized probabilities with absorbing edge bins. The Gaussian beta-NLL paper's beta=.5 weights by Gaussian standard deviation. Logistic scale differs from its standard deviation by pi/sqrt(3), and the full paper also changes scale gradients. Use the tested scale factor without adding that constant, because it changes multi-objective dose. Name the adaptation explicitly.

Why this candidate rather than ordinary TSP NLL: in the completed local continuations, BM reduced night noise 13.8% versus 15.9% for NM. Verified generated rule-gaze wood/drink were 95.3%/71.9% for BM and 96.9%/71.9% for unchanged MM, versus 78.1%/45.3% for NM. These are 32 reused exploratory contexts with inherited optimizer moments, not a from-scratch ranking or independent-seed result. BM also did NOT improve the movement projection and retained the large gaze gate. It earns a candidate run by preserving the measured benefit while changing nuisance retention, not by already repairing dynamics.

The reconstruction and TSP routes share a mean decoder and a grounding-group weight, so reconstruction's formula staying faithful does not isolate the fovea's entire gradient trajectory. Beta weighting does not enforce a deliberately coarse peripheral representation or guarantee that a glimpse adds new information. Both evidence retention and physical prediction remain required readings.

The quick work required before launch is mechanical verification of the actual new launcher/teacher: exact unchanged-path parity including a nonzero-LR update, gradient routing and finite losses, identical initialization/batch/fixation/RNG identities, and resume parity across the teacher identity. This is distinct from another scientific intervention or an early-result checkpoint-selection rule. No launcher for this proposed full run has been implemented or started by this note.
