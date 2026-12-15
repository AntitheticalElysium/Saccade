# Price exact HaSH with selective writes

Keep the same keys, write mask, positive weights and read-before-write rule.
Compare a symmetric dense RLS update with a deferred covariance update
on the same accepted rows. The latter represents the current inverse
correlation as P_base - U U^T, updates the read weights immediately,
and merges the pending factors in batches. Use the actual sparse
place-code support when computing P_base times a key.

Probe synthetic schedules with several accepted counts at the 2,048-unit
setting and compare read outputs on real DEV observation traces under a
fixed mask. The masks are experimental inputs. They do not define the
agent's selection policy or establish how many writes it needs. Price
learning positive weights on the accepted writes with a fixed scaffold.
Both gradients and current read outputs must match the same dense
calculation to numerical precision in the controlled checks.

## Exact training computation on supplied writes

The sequential backward trace leaves little budget at 64 steps and
exceeds it at 256. Test a chunk-level Cholesky calculation of the same
prefix reads. Leading submatrices of the lower Cholesky factor are the
factors of the past-only systems. Mask contributions at or after each
target. Check read and gradient parity and perturb future writes to
check causal isolation. Time both P1 microbatch shapes. This batching
requires the chunk's write choices and weights to be available.
