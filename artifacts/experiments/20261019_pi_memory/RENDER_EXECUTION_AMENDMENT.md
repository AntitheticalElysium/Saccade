# Preserve exact pixels with an independent render check

2026-10-19, before world updates. The extended replay's all-in-one JAX scan differs from the recorded RGB by one unit
in one channel of one pixel at panel root 52, relative frame 78. The independently compiled original `replay.frame`
renderer on the exact state reproduces the stored frame exactly. Every existing visible/counter/position overlap is
exact. See `pixel_rounding_investigation.json`. This is execution-dependent render rounding, not permission to accept
an inexact state replay or substitute freshly rendered pixels for recorded inputs.

Retain the failed log/cache. On any scan-render mismatch, independently advance to each affected state and require the
original single-frame renderer to match **every stored pixel exactly**. Record both scan discrepancy and exact independent
verification. Unaffected frames still require exact scan equality. All model inputs remain the recorded RGB. No world
training, labels, roots, thresholds, or target data are changed.

Second pre-training execution finding: root106/frame51 also differs in the independent renderer, at a **single** channel
whose unrounded value is exactly103.5 (stored103, recomputed104). The existing old-panel overlap's visible state is exact.
See `pixel_rounding_single_investigation.json`. The stronger all-pixels-exact requirement is not achievable across these
JAX execution contexts. For an independently rendered mismatch, require absolute integer difference at most1 **and** every
affected unrounded channel within1e-4 of a half-integer, with stored/recomputed values its two adjacent integers. Preserve
all counts/examples and report that pixel replay is rounding-equivalent, not exact. Any other discrepancy still fails.
Require exact existing visible/counter/position overlaps. Model inputs remain the original recorded RGB throughout.
