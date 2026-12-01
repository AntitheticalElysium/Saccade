# Older spatial history does not rescue P1.5's increments when attenuated

Frozen P1.5 checkpoint 10. All 192 selected DEV histories reproduce the factual DO successor exactly under the recorded environment key. NOOP leaves the count and faced terrain unchanged on every pair. For each cohort, 48 histories × 8 draws per action and condition. The older contribution means everything before the eight recent percepts, recomputed independently at all eight cache writes and the final draw. The intervention leaves the belief branch alone for each of DO and NOOP.

| DO exact increment | Full | Keep 75% of older target history | Keep 50% | Non-target sham, 50% |
| --- | ---: | ---: | ---: | ---: |
| Stone 2→3 | 59.6% | 59.4% | 58.3% | 59.6% |
| Stone 1→2 | 95.3% | 95.3% | 94.8% | 95.3% |
| First wood | 90.1% | 89.8% | 89.3% | 90.1% |
| Coal 1→2 | 17.2% | 16.7% | 15.6% | 17.2% |

Stone 2→3 with half the older target contribution changes DO increment by −1.30 pp [−3.26, +0.78], with −0.26 pp [−1.47, +1.30] at 75%. Both exclude the declared +5 point rescue on this bank. DO block clearing is exactly 97.66% in all four conditions. NOOP false changes decline from 2.08% to 0.26% with half the older target contribution. Halving it moves the denoiser's projected target record by a median L2 of 0.392, beside 0.438 in the edited sham slot. The second, S2 HUD reader gives the same direction. Across the four cohorts the maximum reconstructed factual belief RMS against the existing evaluation is below 0.02. These are paired parent-episode intervals for one frozen world. The earlier full native panel used a different sampling budget and seed, so use this experiment's own native condition for differences.

The prediction that the **direct read of older record history suppresses these increments** did not survive the test at the measured doses. A gate that simply turns down this contribution has no supporting rescue. Indirect effects through Mamba's full history, and effects of the record on training, remain outside this test. No model training or change to S2 was performed.

Reproduce with `record_copy.py bank` on CPU with `JAX_PLATFORMS=cpu`, and `record_copy.py run` on CUDA with the project Python and `MAMBA_DETERMINISTIC=1`. See RECORD_PLAN.md, RECORD_BANK.json and RECORD_DIAGNOSTIC.json for thresholds, paired IDs, per-arm rates and uncertainty.
