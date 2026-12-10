# Instrument development record

The first GPU smoke stopped before any forecasts: constructing the model under
`inference_mode` creates inference tensors without version counters, so the
parameter-version frozen-weight check raised. The script, pins and failure log
are preserved in `smoke_failure_01/`. Changed only the top-level decorator to
`no_grad`; individual inference functions remain under `inference_mode`.
No scientific protocol, source selection, weights or interpretation changed.

The first CPU analysis invocation stopped at import (`ModuleNotFoundError:
No module named 'sklearn'`), before any statistics or reader fits. Installed
scikit-learn1.7.2, joblib1.5.2, threadpoolctl3.6.0 under
`/tmp/saccade-mamba-reader-deps` only, then reran the unchanged sealed analysis.
The shared virtual environment was not modified.

The supplementary AUC bootstrap initially reconstructed MLP probabilities as
float64. Conditional zombie-versus-cow probability ratios were nearly tied, so
this changed their ordering relative to the original float32 metric. Preserved
that output/script in `postprocess_precision_check/`. Corrected the bootstrap to
retain each reader's original precision and require its point estimate to equal
the primary reported AUC exactly (tolerance1e-10). Added unrenormalized zombie
scores as a precision-robust supplementary cow discrimination readout. This
changes no reader, primary AUC, classification accuracy, or native forecast.

Final GPU checks: six preselected backgrounds (indices0/49/99/149/199/249) have
bitwise-invariant memory under condition-row permutation, and bitwise-identical
memory for identical inputs placed at different batch rows. The analytical
reward/continuation toy matches closed-form expectations within1.5e-8. These
checks protect against batch-position artifacts and reward marginalization bugs.

During interpretation, the supplementary whole-map creature metric had46.4%
false positives on real safe successors. Source inspection identified a mask
bug in `run.creature`: it included the player's cell31, excluded by S1's KEEP
during reader training. The primary selected adjacent cell is never31. Preserved
all sealed code and original outputs, and corrected the supplementary mask in
`reader_scope.py` by rereading saved latents and real successors only. No new
futures, refits, or changed world weights. All primary local decisions must match
exactly and do. Corrected safe false positives0%, zombie recall100% across62
valid map cells; the original whole-map metric is not used for conclusions.
