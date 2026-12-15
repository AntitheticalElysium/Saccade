# Resource smoke, before fitting or evaluation

The first resource attempt at136 simultaneous paths exceeded the GPU's5.71GiB physical capacity. Its log and source are preserved as `smoke_batch136_oom.log` and `source_snapshot/features_gpu_batch136.py`. No reader fitting or scientific comparison had started. Use68 paths per call, with the declared eight samples evaluated as two four-sample microbatches. Pre-generate a root's complete eight-sample noise tape so microbatching preserves its marginal samples and common randomness across actions and PI seeds. Context, horizon, targets and total sample budget are unchanged.

An earlier unmatched parenthesis failed parsing before execution; its log is `smoke_parse_failure.log`.

All three TRAIN-belief caches completed successfully. The original extractor then failed while hashing the encoder's scalar BN counters: the world-only byte-view helper did not support zero-dimensional integer buffers. This is our integrity-helper error, not a model/BN mutation or a scientific result. Preserve `features.log` and the completed per-world metadata. `encode_reward_gpu.py` uses a scalar-safe encoder digest, checks exact cached-root parity, encodes the actual controls and publishes the final completion flag. The successful native feature extractions are not repeated, and the pinned `features_gpu.py` remains unchanged.

The first fitting entry point stopped at import before any update because its script directory did not expose the repository package. `fit_import_failure.log` preserves the failure. The entry point now adds the repository root explicitly. The encoder controls had completed and are reused. No diagnostic head had been fitted before the context amendment or these bookkeeping repairs.
