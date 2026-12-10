# Independent mechanistic spatial audit (CPU only)

Declared 2026-10-17 before new feature extraction, autograd or probe fitting.
All writes are confined to this directory and `artifacts/eda/mechanistic_spatial_audit_v1`.
No active checkpoint, evaluation reader, notebook or registered protocol is changed.

## Existing-measurement boundary

R55 measured Raw target change against copy; R59 and the independent BN audit measured static decoding; R63–65 measured erasure trajectories, generated-state errors and corrected decision/location metrics. Historical gradient anatomy concerns D-family models. None reports new MoP hard-head assignments or event-conditioned local gradients, nor a matched direct real-history backbone-to-future predictor. Do not rerun those completed measurements.

## A. Objective and exposure

Use MoP seed 1 at 1k, 2k, 4k and 10k. First unselected B128 four-frame cohort of the existing TRAIN JointSampler audit cache; no event-based replacement. Forward-only backbone passes at missing checkpoints, private CPU FP32 projector/predictor copies. Cache pre-projector tokens, not generated states. Training-mode BN sees the entire unchanged 512-frame cohort. No running moments are persisted to source checkpoints. Repeatability uses fixed patch picks/directions for SIGReg.

Measure actual min-K patch errors, hard winner utilization/entropy/margins/router agreement, target and input MSE gradient paths, router and weighted patch SIGReg cotangents and projector-parameter gradients. Verify gradient addition. Norm ratios are not allocation shares; report additive gradient projections and cosines. Exact labels are joined only where existing oracle coverage permits; unknown labels stay unknown. Health-drop labels come from validated reward decomposition, not attack attribution. Sleep initiation/action and exact attack readiness must be distinguished. This is a checkpoint-local FP32 assay, not historical optimizer replay, ViT parameter gradients or CLS-vs-patch shared-parameter competition.

Reconstruct metadata-only JointSampler draws where feasible, joining to existing exact native TRAIN layouts and health labels; report coverage and overlaps. Reuse previous D recipe/exposure counts; compare event-conditioned evidence only on defined common support. No simulator replay or new event annotation is required.

## B. Native factual future prediction

Freeze all 285 four-frame TRAIN windows (279 episodes) in the existing MoP training cache that lie wholly inside valid support-v2 oracle long-pool rows. Reuse Raw long-pool tokens and MoP cache. Predict each of the two scored next-frame mob maps from the preceding TWO real backbone frames plus current and historical actions. Apply the same extra per-token LN and FP16 rounding to both arms. No learned patch projector. DEV is the existing 200 native support-v2 DEV episodes, two matched consecutive transitions around their stored root; all encoders in eval mode and no DEV normalization fitting.

Use the same dual ridge kernel for both encoders, with shared state, state-by-action interactions, action prior and intercept. TRAIN episode-grouped three-fold CV selects regularization from a fixed six-value grid (1e-5 through 1), scored on future zombie/cow average precision; DEV is reporting only. Also report no-action state kernel, action prior, current exact screen-occupancy copy, exact-label history/action predictor, and real-next-frame static-reader ceiling. These label baselines are diagnostic controls, not deployable privileged policies. Report full next occupancy and current-empty/current-occupied subsets as screen-cell arrival/vacating, not world-coordinate motion. Episode bootstrap paired differences; rare-event counts accompany metrics. This measures accessibility to this fixed probe, not complete information content or coherent stochastic dynamics.

## C. Paired action consequence prediction

Use existing native TRAIN all-17-action latent forks only for fitting, and historical readout-ladder DEV roots only for reporting; never sealed judgement stores. Fixed metadata-seeded TRAIN episode/root selection (up to 512 roots) and up to 200 DEV roots. Two real root-history frames for each frozen encoder. Native fork labels are one-step health loss under ONE shared key; DEV labels are the single paired key's exact rendered H1 health loss. This cross-collector transfer is reported explicitly as a limitation; no claim of matched native distribution.

Fit the same episode-CV dual ridge from history to the vector of 17 action losses (separate action-specific slopes, hence genuine state-by-action interactions). Compare action-prior and no-state controls, root-mean-centered predictions, and per-root action ranking on roots with both damaging and safe actions. Primary metric is mean within-root AUC (ties handled), plus regret for the selected action and paired episode uncertainty. Report opportunity and episode counts. A state-only score constant over actions cannot pass this test. Feature extraction and fitting may be capped if metadata reveal too few eligible independent outcomes; document any such change before looking at probe scores.

## Interpretation

Separate observations, falsified narrow hypotheses, and unresolved mechanisms. No architecture changes or optimization recommendations. No inference that static mob retention establishes stochastic correctness or decision improvement. All departures and failed controls remain in the result record.
