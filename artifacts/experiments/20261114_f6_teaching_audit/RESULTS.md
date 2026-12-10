# F6 teaching audit

Frozen F6 checkpoint 10, unchanged native four-step sampler, paired RNG, fixed uniform
fixations. On the existing 32 recovery and 24 hunger pairs, all last eight raw frames,
percept parts, actions, arrival rewards and terminations are identical within each pair.
The denoiser cache stores past Mamba memory tokens alongside physical observations.
We rebuild the cache with the identical visual stream for both branches, swapping
only which past Mamba outputs it receives. We independently swap the current Mamba
output. The held-out digit reader exactly decodes every real endpoint. Diagonal native
rates reproduce the archived F6 pair readouts. See ROUTES.json for scene-level data.

| Past Mamba in cache / current Mamba | Recovery rises | Hunger drops |
|---|---:|---:|
| Due / due | .46582 | .16016 |
| Delayed / delayed | .00000 | .15885 |
| Due / delayed | .00000 | .15885 |
| Delayed / due | .28125 | .16016 |

Holding the due current belief fixed, changing the cache from delayed to due raises
recovery by .18457, scene-bootstrap 95% [.13181,.23926] (10,000 resamples, seed 17372).
Holding in the delayed current belief, the same swap changes nothing. The two routes
interact. The pixel history fixture alone cannot time the event. Cached memory has a
measurable effect. Neither route shows a meaningful hunger contrast.

Third-pass instrument audits:
- At tau=0 the saved moved-map test compares a true-conditioned first forecast
  to copying, not to wrong action or an action-and-percept predictor without memory.
  The changing-digit “share predicted” in that measurement is 1-MSE/copy MSE on
  event-selected cases. It is not a probability of a correct change or a native
  timing contrast. Health rise and drop are visible-digit definitions. Asleep
  energy-rise error reduction is .1632 with the real memory and .0629 with swapped
  memory, an exception to a blanket belief insensitivity claim.
- The ramp arithmetic compares summed norms of belief-input gradients across
  levels, measured from the flow target under inference-style context. Effective
  relative norm is .27092 against weight 1 at every level. A flat ramp with the
  same mean coefficient gives 1.8225x its summed norms, not 3.69x. Neither number
  is a measured change in a shared-parameter Adam update.
- Already-earned WAKE_UP flag is present on 1,978/2,995 sleep-to-awake DEV transitions.
  These include damage-induced waking. The flag only pays once. On the separate
  32-scene quiet NOOP sleep bank, 25 starts have never earned it. By step 12, 46% of
  F6 draws are awake and alive in that cohort versus 100% of simulator draws.
  Thus even the reward-bearing subset has a real end-to-end timing deficit. This
  alone does not determine the value of choosing sleep against another action.

CUDA reproduction: from root, `MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=2
.venv/bin/python -m artifacts.experiments.20261114_f6_teaching_audit.routes`.
No model updates.
