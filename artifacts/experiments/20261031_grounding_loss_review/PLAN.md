# Is the grounding-loss change exposing noisy targets? Frozen diagnostic, 2026-10-31

Written before new measurements. No training, checkpoint edits or canonical-code changes.

Use four input-selected states already recovered by the shortcut investigation: first wood appearance/increment
and drink appearance/increment contexts (indices 0,48,96,144). Hold all world content fixed. Render each at daylight
1.0 and 0.08, with 16 independent renderer state_rng keys. Only rendering is evaluated after these changes; no
environment transition is taken. This is a controlled sensor/lighting intervention, not a naturally sampled day/night
performance estimate. Day renders must agree exactly over keys and HUD pixels must remain unchanged at night.

At original P1 and P1-F checkpoint 10, evaluate current-frame TSP and reconstruction. TSP's belief condition is held
at its real-prefix value; we measure only the direct current-frame encoder path, not all temporal training gradients.
For identical weights, images, fixation (map crop centre 5,4) and belief, compare three backward objectives:

- old full discretized-logistic NLL;
- NLL with scale detached, isolating its weighting of the mean from its separate path into the lighting encoder;
- faithful's mean MSE (its scale-fitting term is detached from all encoder parameters in the actual recipe).

Record mean-head absolute gradients and error, raw encoder parameter gradients by periphery/fovea/lighting module,
the common gradient and gradient variance across resampled sensor noise, and post-normalization token variability
at fixed world state. Day is the zero-noise control. No percentages of summed gradient norms are called shares of
the optimizer update; no model learning or generalization benefit is inferred from one backward pass.

The test can establish local objective-induced reweighting and noise sensitivity. It cannot identify the historical
cause of map regression, separate training guidance from loss changes, or show that a different recipe would fix
generation. Subsequent options are module/route diagnostics over saved checkpoints, noise-invariance measurements,
and small *matched* training comparisons with held-out predictive/semantic targets; a full P1 rerun is not necessary
for every mechanism question, but stronger causal training claims need an actual separating learning experiment.
