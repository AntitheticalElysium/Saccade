# Does AP1 already benefit from transporting the record?

Bounded diagnostic. Use the two frozen native and two spatial ridge checkpoints from 20261214_spatial_motion. Evaluate 96 seeded DEV fragments per model, 40 real observations each, 8 as warm-up, then all 32 one-step targets. This is an intervention on the *current denoiser input* of a trained model. No weight updates. No synthetic images or new movement labels.

- Native trace at its screen index.
- Remap the existing previous record once by sensed step, using the learned phase correspondence and null.
- Remap the recurrent trace every step before adding evidence. At newly uncovered places start with zero history. Leave non-geographic slots fixed. Use this trace only at the query.
- Offer the MLP a zero trace, with all other inputs intact.

Use the same past temporal keys, Mamba state, actual movement, real place writes and reads, actions, input noise and physical sampler ladder across methods. These are isolated tests of forward use, not joint retraining. Fixed real context fixations. Primary score is peripheral prediction MSE on overlapping map cells after motion. Also show entering, all map, stationary and status cells. Use paired episode bootstrap and show both seed directions. Check the learned correspondence against observed geometry only as a judge, no-motion identities, old trace reconstruction and the same frozen query at full four-stage sampling.

## Separation check after both pairs

Both immediate shifts raised error sharply. On the same trajectories and noise, distinguish shifting the evidence already in view from resetting unmatched cells. One arm shifts only matched cells and retains native inputs for uncovered cells. A second resets only the uncovered cells. A third transports at every previous observation but supplies the query in the last observed viewpoint, leaving prediction of the current shift to the denoiser. Require identical native baseline errors before interpretation. This follow-up was chosen after the original results.
