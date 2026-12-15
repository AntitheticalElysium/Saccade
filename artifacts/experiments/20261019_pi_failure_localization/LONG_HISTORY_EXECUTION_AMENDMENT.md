# Matched FP32 extraction for the frozen history control

2026-10-19, before any longer-history result is accepted. Retain all rejected BF16 logs. The cache-bound extension failed
native parity despite matching checkpoint digests and, where checked, input values. A separate repeated-native diagnostic
matches the old cache exactly on eight repeated calls, including action-stride/allocation controls. This does not identify
the remaining cross-script execution sensitivity. Do not weaken the old diagnostics' exact parity checks or attribute it
to a scientific memory failure.

Bound the issue by making this follow-up a fully matched **FP32/IEEE** measurement: extract short, long and synthetic-prefix
features afresh in the same process from identical source frames/actions, without reusing BF16 belief caches. Keep the
Raw observation targets at their original FP16 stage. Use the same uncompressed interface, CPU FIT, targets/episode splits,
weights and fixed ridge regularization in all three arms. No parameter training, BN calibration or architecture changes.

Check original versus delegated native input embeddings and native output features bit for bit *within this FP32 run*,
including a repeat after the longer-history call. Save the difference to historical BF16 features descriptively, never as
a failed/passed scientific metric. Actual comparisons use the new matched short baseline. Pure belief extraction needs
one deterministic feature vector per root; DEV batch eight is shared across D/PI and all history arms. TRAIN batches are
at most 32. No stochastic rollout is being compared, so duplicating eight identical PI feature rows is unnecessary.

Historical BF16 scores and the new FP32 short baseline are distinct executions. Any longer-history gain must beat its own
same-process short and synthetic-prefix controls. A negative still cannot refute long-context training or other time
indexing. No new world training is authorized by a failed numerical check itself; training remains conditional on the
scientific results under the user's broader mandate.
