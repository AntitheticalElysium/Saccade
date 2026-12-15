# Resolve the failed count-aggregation control without fitting on DEV

Registered before fitting, 2026-10-19. Summing clipped local probabilities was miscalibrated even with real-successor
features, so it did not answer whether belief exposes *any-presence propensity* while location is uncertain. Fit one fixed
frame-level ridge to binary next-frame presence for zombie/cow/skeleton, with the original FIT3669/CAL-unused/AUDIT455
draws, weights and lambda1e-3 mass. No hyperparameter search, feature selection or DEV calibration.

Use the same exact layouts, frozen FP32 map features and 200 opened DEV episodes as STOCHASTIC_ACCESS. Features:
action-only prior; current Raw map mean+standard deviation+action anchor; anchor+map-belief mean+global action belief;
anchor+real-successor map mean+standard deviation positive control. Player cell excluded in every pool/label. These
pooled fixed heads do not exhaust the full belief's information or prove loss from a negative. Clip ridge probabilities
to[0,1]. Measure AUROC/AP and proper Brier, especially when that entire type is absent in the current view; report counts
and episode bootstrap intervals. Compare native bank/real-reader any-presence probabilities, with finite-M Brier correction.
No world/encoder/predictor parameters, thresholds, calibration sets or existing files change. These are probabilities,
not a sampled spatial world or a solution to innovation. The failed aggregate control stays explicitly inconclusive.
