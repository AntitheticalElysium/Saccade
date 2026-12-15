# Bright wake-up field localization, before field measurements

D1/control result motivating this: on 160 bright deterministic wake-up contexts, beta's native real-input reward is
~.996 while generated-input reward is ~.471. Uniform refitting does not repair it. The question is now whether
the denoiser already misses the global asleep -> awake transition under deployment conditioning, or whether
the failure only appears after iterative sampling / in a nonlinear outcome head.

Use P1-F and beta checkpoint 10, both native history/query policies. First 200 dev episodes. Positive cohort:
prior sleeping, prior energy 9, WAKE_UP not yet unlocked, prior/next light >=.7 (light selection is deterministic
clock evolution, no sensor static). Negative control: prior sleeping, energy 8, first wake-up not yet unlocked,
light >=.7 at both steps, no visible zombies within 3 cells / visible skeletons or arrows; awake state is verified
in labels and any unexpected events disclosed. Cap negative controls at 256 with seed 611140.

Independent linear functional of the next percept: ridge regression of awake indicator from (mean map periphery
token, lighting latent), 24 inputs, fitted on bright frames in the first 300 train400 episodes; final 100 validate.
Fixed regularizer .001, input standardization; no target-class tuning. This is a LINEAR functional of the latents,
not a probability reader. It must separate real asleep/awake on bright dev frames with balanced accuracy >=.95,
and the empirical target means of the two context cohorts must differ by >=.8, otherwise the instrument fails.
If it fails, do not interpret field outputs as awake-state evidence or upgrade the reader after seeing the field.

Check that the conditioning carries the threshold: native TSP reconstructs the previous frame's energy-8/9 HUD
cell, decoded against its real train400 templates, on both cohorts. This check uses only the actual preceding
percept and predicted belief already present in native context. Its accuracy is reported, never assumed.

Read the fixed functional on the real next percept, production samples, and denoised REAL successors at sigma
{.1,.377,1,3.5,6.67}, four independent Gaussian draws per prefix. Eight native context frames, same context/noise
seeds across models, raw and range-clamped denoised outputs reported separately. At high sigma, a persistent
conditional-mean bias with successful low-sigma and negative controls is evidence that the learned field under
this conditioning misses the observable transition; it is not a proof that no other conditioning/objective could
learn it. A linear functional admits a mean comparison; applying a nonlinear reward head would not.

The total-expectation argument requires the context predicate to be recoverable from the conditioning, so retain
the sleep/energy accessibility checks and their errors. Field scores are not event probabilities, do not establish
joint scene validity, and do not identify historical loss causality. No model training or module swapping.
