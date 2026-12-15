# Matched continuous-representation diagnostic

Registered after the native-profile history models passed DEV (~.327 nats), before
TEST access or these control fits. The current-frame diagnostic remains at the prior
(~.472). This separates target learnability from the failed discrete bottleneck.

Run one matched diagnostic at the now-verified continuous representation capacity,
not further learner searches. Retain the exact attention/frame/query initialization
of `target_learnability.py` and add a Linear(32,12) observation decoder. Three
fixed arms, seeds11/29/47, 4,000 updates, all same batches/optimizer/initial weights:
observation-only encoder, observation+native-outcome with coefficient1, and
observation+native-outcome with the originally registered learned multipliers.
Both observation and native heads are fitted at ordinary, identical proper-loss
scale with detached representation in every arm. Send each arm's declared losses
to the encoder using detached head weights. All differences are gradient routing
and the declared constraint multipliers; no extra supervision.

Calibrate the same .01-nat per-action tolerance on TRAIN-CAL using the already-fit
three history query models. No hidden labels. No reference/controls are selected
on TEST. Archive full RNG/optimizer state and hashes. This added control asks
whether ordinary native supervision suffices at relaxed capacity, and whether
constraints outperform an equally weighted sum there. It is NOT a successful
one-bit constrained fit, not evidence that all nuisance is absent from the hidden
32-vector, and not a direct LeWM/SIGReg architecture comparison. Report these limits.

No further fits after these fixed diagnostics. All TEST evaluation follows their
completion and is reported together, including failures and negative controls.
