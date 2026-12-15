# Falsification audit of the proposed F3 conditioning/noise explanation

2026-11-06. User explicitly authorized frozen CPU/GPU experiments to challenge the hypothesis. No training,
architecture changes, modifications to Claude's experiment folders, or automatic follow-up launches.

## Questions and separating measurements (declared before new GPU readings)

1. **Does the saved first-call statistic establish when individual outcomes are decided?** Recompute its pooled,
   within-family and within-factorial-cell association with generated event rates. Check draw identity and metric
   meaning. In the new run, capture the *actual* first evaluation of each sampled trajectory, its pure-noise input,
   intermediate estimates, and final event. A projected conditional-mean estimate is not an event probability.
2. **Does the particular sleep-direction component of initial noise control failures?** On the saved simulator
   pairs, project the exact initial/churned input onto the awake-minus-asleep successor direction. Report association
   with final awakening within the same scene and conditioning, not only across backgrounds. Strong association is
   not sufficient evidence of a bug: an exact multimodal conditional sampler also uses noise to select branches.
   Include an exact one-dimensional conditional mixture as a counterexample to that inference. A negative result
   excludes this measured direction, not all possible signal-leak mechanisms.
3. **Does a higher start improve the *conditional rule*, rather than just suppress one outcome?** Use identical
   contexts, beliefs, actions, fixations, and Gaussian draws, and both members of the sleep / energy / action pairs.
   Compare (a) production sigma_max=5 at 16 physical evaluations; (b) sigma_max=20 at 16 evaluations; (c) a deterministic
   four-evaluation prefix 20 -> 5 followed by the original 16-evaluation ladder and original tail churn. (c) preserves
   the entire original tail and distinguishes a changed tail discretization from a changed high-noise start. Prefix
   and production recipes are reported separately; more evaluations are a declared cost, not a matched-compute gain.
   With production churn, nominal max 20 calls the network at 21.25 (outside the training cap); that arm is explicitly
   flagged. The added deterministic prefix begins at exactly 20 and never evaluates above the training cap.
   The original sampler's glimpse stage is omitted **only because physical tokens never read it**. A full-sampler
   sham must reproduce physical outputs exactly before using the physical-only loop.
4. **Can the network denoise the corresponding true target at the same starting level?** First-call-only comparison
   between pure-noise starts and true simulator successor + the same noise, at both 5 and 20, each with its own valid
   conditioning. Oracle starts are diagnostic, not a deployable fix. Compare conditional-mean projections and frozen
   reader responses. This tests the proposed train/inference input mismatch directly, without claiming a training
   cause has thereby been isolated.

## Population, controls, budget

Frozen F3 checkpoint 10; the existing determinant-routes simulator bank, edited states and fitted readers.
Deterministic subset seed 110607: 48 day + 48 night SLEEP pairs, 64 ENERGY pairs, and 8 pairs per starting count
1/2/3 for each of COAL and WOOD (24 each). Total 208 pairs, both diagonal members, K=16 futures per member.
If eligible unique pairs are fewer, use all and disclose counts. No selection on generated outcomes. Saved baseline
uses K=8 with a different draw layout; new baseline is the causal reference, not asserted bitwise equal to old rates.
Common random numbers within each new comparison; uncertainty clustered by source episode.

Production physical-only sampler must equal the canonical full sample's periphery and lighting for identical inputs
and seed. Repeat inputs must reproduce. Frozen weights are unchanged. Preserve actual initial noise, first estimates,
per-step sleep readouts/projections, final physical tokens, and source/checkpoint hashes. Reuse the reviewed pair-state
constructor and original fixed evaluation gaze. No new token-reader fitting or semantic threshold tuning.

Interpretations: a higher start that lowers false wakes **and** preserves awakening when appropriate, strengthens
8-vs-9 contrast, and preserves wood/count behavior is useful evidence for an inference-recipe lever. It is not proof
that high-noise training allocation is the sole cause. A null/worse result refutes the proposed frozen higher-start
repair on this bank, not every possible training-noise change. Observational first/final correlation alone does not
exclude later sampler effects or establish a unique faulty component. The test explicitly may return this limitation.

One smoke (5 pairs: day/night sleep and three coal counts; used only for mechanics), then this single bounded run.
No automatic extension or follow-up.
GPU use begins only after a live process check confirms no research job is using it. CPU analytical checks and
primary-source reading run alongside the frozen inference work.
