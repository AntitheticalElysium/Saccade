# Read-only real-model objective design audit

User scope: stop synthetic proofs. Review objective families against WHITEBOARD
and actual Raw/TC/D/IC/PI code; specify an implementable objective and smallest
meaningful D4MJ experiment. No training, synthetic experiments, architecture changes,
new simulator collection, or sealed evaluation access in this audit.

## Specific new measurement before proposing training

Question: do bounded kernel features or within-root action centering by themselves
remove the nuisance/allocation problem seen by R55? This has not been measured in
the earlier Raw-energy-score study or the new native-outcome toy.

Reuse R55's opened diagnosis_futures_v1 selection (seed20261060, first240 roots).
Take the first32 roots with distinct episode seeds, in that existing selection
order. Encode their current and all4x17 one-step successor images using the frozen
canonical Raw backbone, extra per-token affine-free LN, FP16 rounding then FP32
arithmetic. CPU inference only; checkpoint and original sources remain unchanged.

Calibrate all metric bandwidths on the already-extracted native TRAIN Raw cache,
not on diagnosis frames. Sample2,048 inter-episode, same-position token pairs;
use their median Euclidean distance l. Fixed Gaussian random Fourier features
(64 dimensions at each of l/8,l/2,2l, equal kernel weight; seed2026101907).
These are frozen measurable evidence functions, not trained projectors.

Compare Raw squared distance and RFF squared distance on the exact same frames.
Report (a) scroll-aligned copy-change energy by the original R55 strata; (b)
energy of successor features centered across the17 actions at each fixed screen
position, by those same descriptive strata; (c) cross-key action-contrast signal
using paired keys, plus finite-sample variability. HUD strata retain R55's coarse
whole-HUD-if-any-displayed-value-changed definition and must be named accordingly.

The labels are diagnostic only, never targets/weights. Fractions are target-geometry
summaries, NOT actual parameter gradients, sufficient information or expected
improvement. Action centering at fixed screen coordinates includes camera/entering
effects; do not mislabel all action contrast consequential. Four keys give a noisy
conditional-law estimate; a negative cross-key estimate is not impossible variance.

This audit can reject a claim that simply switching score or centering actions
solves nuisance allocation. It does not certify the eventual learned state,
remove predictable illumination, estimate a new population event frequency, or
authorize training from this selected evaluation panel.
