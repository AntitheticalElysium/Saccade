# Post-gate cache audit instrumentation, no reference changes

The initial read-only frozen audit imposed an ad hoc .01 maximum absolute
cross-batch BF16 tolerance (recomputed B2 versus original extraction B16). It
failed; its traceback is preserved in `frozen_audit_initial.log`. No reference,
data, qualification or gate result has been modified; no continuation started.

The diagnostic now records the cross-batch maximum and RMS differences and also
reconstructs the exact original B16 extraction batches for both selected queries,
seeds and history conditions. The meaningful alignment check requires exact
same-batch cache parity, while the causal dummy-future check still requires zero
difference. This distinguishes numerical batch-size dependence from an actual
frame/action/cache mismatch rather than increasing the failed tolerance. This
is a read-only implementation audit, not an extra reference-fitting attempt.

## Outcome and preserved failure

The same-batch, FP16-rounded comparison also failed exact reproduction. The
second traceback and measured differences are preserved in
`frozen_audit_exact_initial.log`. Final instrumentation records
`exact_cache_reproduction=false`; successful script completion does not mean
that this check passed. It also records identical within-process repeated
outputs, zero dummy-future influence, and zero backbone BatchNorm modules.

One fixed seed1 full-history batch was subsequently checked with BF16, BF16
without autocast's weight cache, and FP32. BF16/cache RMS difference .00150457,
max .02110291; disabling autocast's cache does not change it. FP32/cache RMS
.00434780, max .05078125. This rules out a simple attribution to autocast weight
caching or accidental FP32 extraction in that batch. The remaining cross-process
execution discrepancy is unresolved; do not call it only a batch-size effect,
declare it harmless, or silently relax the original audit check.

No reference head was refitted, no stored reference cache was changed, no gate
was changed, and no encoder/recurrent continuation was launched. Fixed-cache
reference scores remain exactly reproducible from their preserved predictions;
the failed numerical reproduction limits claims about native checkpoint behavior
and is another reason not to promote this run.
