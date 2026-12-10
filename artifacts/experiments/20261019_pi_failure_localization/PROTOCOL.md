# Plain PI: two fixed localization diagnostics

2026-10-19. Authorized by the user after the 20261018 dynamics diagnosis. D parent and plain PI u3000 seeds 1/2 only; PI_ENTER and the actor pilot excluded. No world, encoder or actor training and no architecture modifications. New files only in this directory and `artifacts/eda/pi_failure_localization_v1`.

## 1. Anchored consequence accessibility

The unresolved question is whether an ordinary, fixed readout can recover resource and interaction consequences from the predictive belief more successfully than from the emitted HUD state. R54 established a health result on a different eight-frame danger panel; its heads were not retained. Reuse the later outcome study's cached TRAIN features and its episode-disjoint FIT/CAL/AUDIT allocation. Restrict to native 15-observation histories: 4,141 FIT draws, 539 CAL draws, 513 AUDIT draws. Preserve inverse-sampling weights for the original terminal oversampling. CAL is unused; no hyperparameter search or DEV calibration.

- Primary probe is an R54-style shared per-HUD-cell linear ridge predicting the next real HUD token (192 outputs). Inputs are current cell token (192), representation (192), HUD-cell one-hot (18), outgoing-action one-hot (17), and intercept. All primary stages have 420 nominal inputs and the same fixed loss, weights and ridge coefficient 1e-3 times weighted sample mass. Features are standardized using weighted FIT statistics; intercept is unpenalized. Targets retain the existing FP16 Raw feature stage. Do not LayerNorm predicted expected tokens.
- Belief representation is the cell's 256-dimensional predictive belief concatenated with the 256-dimensional action-token belief, compressed to 192 by weighted FIT-only PCA. Emitted representation is the actual next emitted HUD token (192). Both receive the same current-state anchor. Controls: anchor/action only; actual successor token as a fitted positive control; original frozen reader on real/emitted states. A fixed, uncompressed 512-dimensional belief sensitivity is also fitted, so a PCA failure is not mistaken for missing information.
- This is a local HUD/action-belief accessibility test, not proof about every spatial latent or arbitrary nonlinear readers. A positive probe proves accessible predictive information under this protocol. A negative does not prove information destruction. Different native ranks remain explicit despite matched primary readout width.
- CPU ridge fitting only. A frozen GPU forward recovers the missing action-token features and native emitted HUD, with exact cached-belief parity. No existing feature files or heads are overwritten.
- Primary evaluation is 3,200 fresh-history transitions from the existing 200 distinct DEV episodes; 16 one-step predictions per episode, not an H16 forecast from one root. Targets are existing simulator counter changes. Score graded delta MSE/MAE, AUROC/AP for signed changes, and inventory-gain discrimination; do not threshold an expectation into a purported event probability. Bootstrap the 200 episodes, not cells/frames.
- Reuse phase-tracker equations from the completed feasibility study where appropriate. That study's roots have zero exact overlap with this panel; do not join labels by row number. Any newly applied candidate tracking is evaluation-only and must validate the true phase remains possible. Keep history sufficiency distinct from belief/readout failure. Do not rerun the old broad feasibility experiment.

## 2. Latest-frame feedback intervention

At each original rollout depth 1..16, compare three one-step inputs to the same frozen checkpoint:

1. `native`: the original model-generated history, maintained at its original FP32 feedback precision.
2. `latest_real`: exactly that native history with only its last observation replaced by the matched recorded real observation.
3. `all_real`: the matched 15 real observations, reproducing the completed fresh-history control.

The intervention output is NOT fed into later intervention histories. Earlier imagined frames are held fixed to the native branch. This isolates a one-step input intervention rather than conflating it with repeated corrections. All arms use identical actions, noise and Gumbel draws, original batch shapes, BF16/IEEE execution, eval mode, no_grad, and original parameter flags. Native outputs must match saved recursive FP16 trajectories at every depth; all-real semantic outputs must match the earlier matched-execution cache. H1 must be bit-identical across all arms. Dummy-future causality, zero BN, unchanged module/checkpoint hashes and RNG state are checked.

Score per-depth local health/food/drink/energy/inventory errors, mob occupancy distributions under both frozen readers, danger adjacency and movement versus exact simulator labels at H1/4/8/16. These are conditional one-step forecasts at different rollout depths. Do not score the intervention outputs as a coherent joint future, accumulate their events into an H16 probability, or present the teacher advantage as uniquely avoidable exposure error. The last real frame supplies new information; synthetic mixed histories may also introduce incompatibilities.

The saved 32-key simulator fan remains available for the initial-root forecast, but its later states are not the recorded current states supplied to `latest_real`/`all_real`. Therefore later intervention arms are scored against the matched factual successor, not incorrectly against that fan.

## Interpretation boundaries

Use fixed 4,000 episode bootstrap draws for paired error differences; report rare-event counts. Historical evidence stays separate when contexts, targets or readers differ. No new architecture, longer training or actor success follows automatically. Report measurements, supported localization and remaining hypotheses separately. Host GPU activity is checked before frozen inference; do not stop or modify another run. Preserve original documents, checkpoints, registered protocols and sealed sets.
