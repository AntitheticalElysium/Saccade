# Post hoc reference sensitivity and scalar qualification

The fixed first audit completed. Its pure kernel reference is much worse than
copying despite beating a history-blind baseline. This does not justify rejecting
either matrix or scalar objectives: it first questions reference adequacy.

Before any further fits/results, add exactly one reference sensitivity: the same
fixed .01 ridge, same three episode folds, same full-history/action kernel, fitted
to corrections to the last observation's test vector. Zero correction recovers
copy, a legitimate reference candidate (not the history-blind baseline).
No hyperparameter sweep, DEV use or new feature/model extraction.

For this copy-residual reference and the parameter-free copy reference, repeat
the same skill spectrum/episode-half direction transfer/statistical diagnostics.
Use32 whole-episode bootstrap resamples on the same8 positions. Report pointwise
scalar intervals separately from simultaneous coordinate-wise spectral guards;
do not compare an unadjusted scalar interval to a uniform full-direction bound as
if they supplied equal protection. All predictions remain cross-fitted/fixed in
the bootstrap, so reference-refitting uncertainty is omitted. Preserve originals.
