# Reproducing the Saccade experiments

Use the project venv and the 6 GB GPU profile. Run the following from the repository root, one GPU process at a time. The canonical trainer is unchanged. The inputs are historical local checkpoints and recorded episodes. Their identities are in [run/inputs.json](run/inputs.json). For the standalone mathematical work, use [VERIFY.md](VERIFY.md).

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1 TRITON_CACHE_AUTOTUNING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
a=artifacts.experiments.20261211_linear_capacity
.venv/bin/python -m "$a.panel" fit
for mode in native pca32 pca64 pca128 random64 jl128 stable-packed stable-read_only; do
  .venv/bin/python -m "$a.panel" "$mode"
done
for mode in native pca64 pca128 pca192 pca224 pca256 jl128 stable-packed stable-read_only; do
  .venv/bin/python -m "$a.panel" "$mode" --stress
done
for mode in native stable-packed stable-read_only; do
  .venv/bin/python -m "$a.panel" "$mode" --replicate
done
.venv/bin/python -m "$a.diagnostics"
.venv/bin/python -m "$a.whitening"
.venv/bin/python -m "$a.load_sweep"
.venv/bin/python -m "$a.occupancy"
.venv/bin/python -m "$a.stats"
.venv/bin/python -m "$a.plot"
```

The native panel records its slow network's continuous writer activations for the geometry, load and streaming tests. Those large intermediate files can be regenerated. The high-load replication uses disjoint episodes and a different checkpoint. Simulator terrain labels supply the post-hoc archived/exact/shifted/new scoring masks; no new semantic label enters a write, read or fixation.

```bash
.venv/bin/python -m "$a.stream"
.venv/bin/python -m "$a.dream"
.venv/bin/python -m "$a.route_parity" --stable
.venv/bin/python -m "$a.table_parity" --stable --fp32
.venv/bin/python -m "$a.table_parity" --stable
.venv/bin/python -m "$a.packed_checks" --stable --direct
.venv/bin/python -m "$a.packed_dreams" --stable --direct
.venv/bin/python -m "$a.packed_dreams" --stable --direct --long
.venv/bin/python -m "$a.tag_ablation"
.venv/bin/python -m "$a.packed_dreams" --stable --direct --long --draw 1
.venv/bin/python -m "$a.multi_draw"
.venv/bin/python -m "$a.dream_summary"
for mode in parity native carry pca128; do
  .venv/bin/python -m "$a.chunk_carry" "$mode"
done
```

The `stable-` prefix requests the corrected identity metadata on the router. Historical results without it remain available to explain the shape-dependent floating-point tag failure. The staging harness intentionally handles whole episode lanes for chunked table evaluation and does not implement general differentiable production training with the table. The live prototypes support resets, forks and overflow. Temporary checkpoints produced by the training cost microbenchmarks are discarded.

The first supplemental unlimited-table GPU launch conflicted with a timing process and failed with an OOM. The completed table controls and the compressed-model timing were rerun alone. An initial forced-overflow probe had a test-only fixation shape error and was rerun. The stress intervals use the sampled episodes as the resampling unit. Timings depend on GPU clocks and workload, and the short training timing is a projection.
