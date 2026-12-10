# Read-only production review; isolated implementation candidates

2026-11-05. User requested Direct/Flow comparison and concrete optimisations that
preserve model behaviour. Do not modify Saccade, F2.1, dependencies, jobs or Claude's
experiments. The GPU is occupied by the protected F2.1 worker/evaluation queue;
no competing CUDA work will run. All prototypes live in this directory only.

1. Recover archived Direct/Flow generation AND actual training-phase times;
   preserve cached-latent, batch/schedule and optimiser-exclusion qualifications.
2. Test four bounded, implementation-only candidates on CPU with the current
   architecture and immutable F2 weights:
   - avoid replicating the temporal mask over spatial locations by grouping
     locations with attention heads, keeping the four-dimensional SDPA interface;
   - compute the shared pixel scale once for TSP and reconstruction;
   - prune unused glimpse computations from the cascade's physical stage;
   - omit checkpoint RNG stashing only inside RNG-free denoiser blocks.
3. For each: test outputs, input/parameter gradients where relevant, cached
   histories and RNG state. Exercise trained nonzero weights, not AdaLN-zero
   initialization. Record FP64/FP32 discrepancies and CPU timings explicitly as
   CPU timings. Compare the complete sampler for pruning, with common draws.
4. Do not promote CPU timings, operation counts or algebraic equivalence into
   GPU speed/quality claims. A candidate fails qualification if it changes the
   objective, fixation policy, context, noise schedule, dtype, or RNG draws.
   Preserve failures. Stop after these four; report actionable changes and the
   remaining GPU qualification constraint rather than chaining architecture tests.

Sources: local executable paths, archived GPU cost tests, official PyTorch
checkpoint/SDPA/compiler documentation and upstream Mamba. No scientific model
change, training run, or modification to the active evaluation queue is authorized.
