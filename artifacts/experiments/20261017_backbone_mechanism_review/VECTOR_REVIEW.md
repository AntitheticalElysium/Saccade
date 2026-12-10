# Saved-vector sensitivity review — secondary, post hoc

This reads completed Part-B average gradients, metric gradients and saved diagonal preconditioners. No model was called. It does not replace the registered primary reading, reconstruct AdamW updates or identify the cause of downstream D performance.

The eight-checkpoint primary-effect reconstruction passed: maximum norm-scaled difference 7.59e-11, against the unchanged 1e-5 guard. FP32 averaging and coordinate multiplication can differ slightly from averaging per-cohort effects.

Positive effects locally worsen A1/A3 or fixed-reader MSE; negative effects locally improve them. Raw versus saved-preconditioned magnitudes have different scales, so the tables compare resolved signs and normalized directions.

## Resolved sign changes caused by changing the diagnostic metric in parameter space

| Metric | Term | Raw helpful → preconditioned harmful | Raw harmful → preconditioned helpful | Same resolved sign | Involves unresolved |
|---|---|---:|---:|---:|---:|
| A1 | cls_pred | 0 | 2 | 6 | 0 |
| A1 | cls_sigreg | 0 | 0 | 8 | 0 |
| A1 | patch_mse_input | 1 | 0 | 7 | 0 |
| A1 | patch_mse_target | 0 | 2 | 6 | 0 |
| A1 | router_ce | 0 | 2 | 6 | 0 |
| A1 | patch_sigreg | 0 | 0 | 8 | 0 |
| A3 | cls_pred | 0 | 2 | 6 | 0 |
| A3 | cls_sigreg | 1 | 1 | 6 | 0 |
| A3 | patch_mse_input | 0 | 1 | 7 | 0 |
| A3 | patch_mse_target | 3 | 0 | 5 | 0 |
| A3 | router_ce | 2 | 0 | 6 | 0 |
| A3 | patch_sigreg | 1 | 0 | 7 | 0 |
| probe | cls_pred | 0 | 0 | 8 | 0 |
| probe | cls_sigreg | 1 | 0 | 7 | 0 |
| probe | patch_mse_input | 0 | 0 | 8 | 0 |
| probe | patch_mse_target | 2 | 2 | 4 | 0 |
| probe | router_ce | 0 | 0 | 8 | 0 |
| probe | patch_sigreg | 0 | 0 | 8 | 0 |
| A1_mob | cls_pred | 0 | 1 | 7 | 0 |
| A1_mob | cls_sigreg | 0 | 0 | 8 | 0 |
| A1_mob | patch_mse_input | 1 | 0 | 7 | 0 |
| A1_mob | patch_mse_target | 0 | 2 | 6 | 0 |
| A1_mob | router_ce | 0 | 2 | 6 | 0 |
| A1_mob | patch_sigreg | 1 | 0 | 7 | 0 |
| A3_full_nonplayer | cls_pred | 0 | 2 | 6 | 0 |
| A3_full_nonplayer | cls_sigreg | 2 | 1 | 5 | 0 |
| A3_full_nonplayer | patch_mse_input | 0 | 0 | 8 | 0 |
| A3_full_nonplayer | patch_mse_target | 0 | 2 | 6 | 0 |
| A3_full_nonplayer | router_ce | 0 | 0 | 8 | 0 |
| A3_full_nonplayer | patch_sigreg | 2 | 0 | 6 | 0 |

## Where the directional effects arise

Every row averages the signed additive group contribution divided by the sum of absolute group contributions within each checkpoint. Cancellation can make the entries sum near zero. These are metric-gradient dot products, not the groups with the largest gradient norms. Exact per-checkpoint effects and all sign-change cases are in `vector_review.json`.

| Metric | Direction | Term | Harmful / 8 | Median normalized effect | Embeddings | Blocks 1–4 | Blocks 5–8 | Blocks 9–12 | Final norm |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A1 | raw | cls_pred | 2 | -0.0678 | -11.1% | -34.1% | -6.0% | -1.6% | -0.0% |
| A1 | raw | cls_sigreg | 7 | +0.1133 | +54.4% | +17.1% | +2.7% | +0.8% | +0.0% |
| A1 | raw | patch_mse_input | 1 | -0.0685 | -57.4% | -5.3% | -3.1% | +0.2% | -0.0% |
| A1 | raw | patch_mse_target | 2 | -0.2086 | -19.4% | -29.2% | -13.8% | -5.4% | -0.0% |
| A1 | raw | router_ce | 2 | -0.0566 | -33.6% | -10.2% | -5.1% | -3.2% | -0.0% |
| A1 | raw | patch_sigreg | 8 | +0.2716 | +53.6% | +28.4% | +6.7% | +2.5% | +0.0% |
| A1 | saved preconditioned | cls_pred | 0 | -0.0553 | -4.9% | -55.8% | -22.2% | -8.9% | -0.0% |
| A1 | saved preconditioned | cls_sigreg | 7 | +0.0396 | +16.5% | +37.7% | +14.6% | +5.3% | +0.0% |
| A1 | saved preconditioned | patch_mse_input | 2 | -0.0273 | -13.0% | -20.6% | -19.7% | +1.0% | +0.0% |
| A1 | saved preconditioned | patch_mse_target | 0 | -0.1704 | -3.7% | -39.4% | -34.1% | -19.6% | -0.0% |
| A1 | saved preconditioned | router_ce | 0 | -0.0318 | -7.2% | -31.3% | -19.1% | -19.5% | -0.0% |
| A1 | saved preconditioned | patch_sigreg | 8 | +0.0977 | +14.8% | +48.9% | +23.3% | +12.9% | +0.0% |
| A3 | raw | cls_pred | 2 | -0.0713 | -34.3% | -7.2% | -4.2% | -1.3% | +0.0% |
| A3 | raw | cls_sigreg | 1 | -0.0471 | -63.2% | +2.6% | -5.0% | -0.4% | +0.0% |
| A3 | raw | patch_mse_input | 3 | -0.0189 | +11.1% | -19.9% | -1.9% | -0.6% | +0.0% |
| A3 | raw | patch_mse_target | 2 | -0.0138 | -33.4% | +5.4% | +1.0% | -0.6% | +0.0% |
| A3 | raw | router_ce | 1 | -0.0265 | -40.2% | -10.3% | +3.4% | +0.9% | +0.0% |
| A3 | raw | patch_sigreg | 4 | -0.0230 | -23.9% | +11.5% | +8.3% | +3.2% | -0.0% |
| A3 | saved preconditioned | cls_pred | 0 | -0.0173 | -20.0% | -36.2% | -19.9% | -11.7% | +0.0% |
| A3 | saved preconditioned | cls_sigreg | 1 | -0.0125 | -31.4% | -14.9% | -21.4% | -0.2% | +0.0% |
| A3 | saved preconditioned | patch_mse_input | 2 | -0.0138 | +0.1% | -26.0% | -2.6% | +3.0% | +0.0% |
| A3 | saved preconditioned | patch_mse_target | 5 | +0.0030 | -10.6% | +7.8% | +15.6% | +6.4% | +0.0% |
| A3 | saved preconditioned | router_ce | 3 | -0.0031 | -5.7% | -19.6% | +8.7% | +1.9% | -0.0% |
| A3 | saved preconditioned | patch_sigreg | 5 | +0.0153 | -9.9% | -1.0% | +14.0% | +9.9% | +0.0% |
| probe | raw | cls_pred | 4 | -0.0018 | +4.6% | -11.2% | -0.2% | +2.2% | +0.0% |
| probe | raw | cls_sigreg | 2 | -0.0368 | -34.3% | -12.9% | -2.0% | -0.5% | +0.0% |
| probe | raw | patch_mse_input | 5 | +0.0444 | +17.2% | +6.5% | +2.6% | +0.9% | -0.0% |
| probe | raw | patch_mse_target | 4 | +0.0076 | +12.1% | +0.1% | -2.4% | +4.6% | -0.0% |
| probe | raw | router_ce | 2 | -0.0286 | -27.9% | -7.9% | -4.7% | -1.8% | +0.0% |
| probe | raw | patch_sigreg | 2 | -0.0469 | -30.3% | -14.1% | -3.9% | -1.7% | +0.0% |
| probe | saved preconditioned | cls_pred | 4 | -0.0027 | +2.0% | -18.2% | +3.6% | +15.4% | +0.0% |
| probe | saved preconditioned | cls_sigreg | 3 | -0.0077 | -10.2% | -14.7% | -7.1% | -2.5% | +0.0% |
| probe | saved preconditioned | patch_mse_input | 5 | +0.0110 | +6.6% | +11.1% | +14.4% | +7.6% | -0.0% |
| probe | saved preconditioned | patch_mse_target | 4 | +0.0017 | +2.9% | +0.2% | -11.6% | +17.6% | -0.0% |
| probe | saved preconditioned | router_ce | 2 | -0.0089 | -7.1% | -15.1% | -12.6% | -7.3% | -0.0% |
| probe | saved preconditioned | patch_sigreg | 2 | -0.0136 | -6.2% | -23.1% | -12.5% | -8.6% | -0.0% |
| A1_mob | raw | cls_pred | 1 | -0.0332 | -30.6% | -33.7% | -10.7% | -3.9% | -0.0% |
| A1_mob | raw | cls_sigreg | 8 | +0.1461 | +63.6% | +20.8% | +4.8% | +1.0% | +0.0% |
| A1_mob | raw | patch_mse_input | 1 | -0.1037 | -68.3% | -13.8% | -1.0% | +0.5% | +0.0% |
| A1_mob | raw | patch_mse_target | 2 | -0.0973 | -7.2% | -31.8% | -14.0% | -5.4% | -0.0% |
| A1_mob | raw | router_ce | 4 | +0.0190 | +6.8% | +2.5% | -7.5% | -3.8% | -0.0% |
| A1_mob | raw | patch_sigreg | 7 | +0.2349 | +46.6% | +25.9% | +3.4% | +1.0% | +0.0% |
| A1_mob | saved preconditioned | cls_pred | 0 | -0.0239 | -8.9% | -53.8% | -26.1% | -11.2% | -0.0% |
| A1_mob | saved preconditioned | cls_sigreg | 8 | +0.0484 | +18.1% | +56.2% | +19.2% | +6.1% | +0.0% |
| A1_mob | saved preconditioned | patch_mse_input | 2 | -0.0198 | -28.0% | -33.5% | +4.1% | +10.3% | +0.0% |
| A1_mob | saved preconditioned | patch_mse_target | 0 | -0.0831 | -2.2% | -41.0% | -32.2% | -18.9% | -0.0% |
| A1_mob | saved preconditioned | router_ce | 2 | -0.0212 | +3.1% | -0.1% | -24.9% | -17.5% | -0.0% |
| A1_mob | saved preconditioned | patch_sigreg | 8 | +0.0696 | +11.7% | +51.9% | +17.7% | +8.7% | +0.0% |
| A3_full_nonplayer | raw | cls_pred | 3 | -0.1324 | -33.3% | +3.9% | -6.1% | -0.6% | +0.0% |
| A3_full_nonplayer | raw | cls_sigreg | 3 | -0.0501 | -26.6% | +2.5% | -2.7% | -1.0% | -0.0% |
| A3_full_nonplayer | raw | patch_mse_input | 2 | -0.1052 | -25.6% | -22.8% | -0.3% | +0.5% | +0.0% |
| A3_full_nonplayer | raw | patch_mse_target | 4 | -0.0181 | +5.0% | -3.3% | -8.4% | -3.3% | -0.0% |
| A3_full_nonplayer | raw | router_ce | 3 | -0.0448 | -1.0% | -13.3% | -4.7% | -2.7% | -0.0% |
| A3_full_nonplayer | raw | patch_sigreg | 2 | -0.0702 | -61.7% | +3.0% | +0.9% | +1.0% | -0.0% |
| A3_full_nonplayer | saved preconditioned | cls_pred | 1 | -0.0401 | -12.3% | -31.4% | -23.5% | -2.3% | +0.0% |
| A3_full_nonplayer | saved preconditioned | cls_sigreg | 4 | -0.0042 | -16.9% | -0.3% | -9.5% | -3.5% | +0.0% |
| A3_full_nonplayer | saved preconditioned | patch_mse_input | 2 | -0.0209 | -8.0% | -28.1% | -4.0% | +3.5% | +0.0% |
| A3_full_nonplayer | saved preconditioned | patch_mse_target | 2 | -0.0459 | +2.5% | -12.5% | -30.2% | -18.6% | -0.0% |
| A3_full_nonplayer | saved preconditioned | router_ce | 3 | -0.0268 | +3.1% | -9.5% | -11.6% | -10.1% | -0.0% |
| A3_full_nonplayer | saved preconditioned | patch_sigreg | 4 | -0.0014 | -24.8% | -3.7% | +10.6% | +16.2% | -0.0% |

The raw/preconditioned comparison is a secondary sensitivity declared after the primary run began. The five metrics include two separately named sensitivities; they cannot substitute for legacy A1/A3. Four-cohort averages cannot recover per-cohort raw effects from these saved files. No uncertainty interval over encoder training or the historical trajectory is supplied.
