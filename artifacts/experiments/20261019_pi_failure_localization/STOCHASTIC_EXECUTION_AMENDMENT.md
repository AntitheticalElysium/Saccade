# Match native sampler precision to the diagnostic features

2026-10-19, before extraction/fitting. The existing native sample cache is BF16; the new diagnostic features are FP32.
Avoid confounding that difference: recompute the native one-step probabilities with the same FP32 backbone and checkpoint
in the new pass. D is its deterministic reference; PI uses eight independent native completions from a fixed CPU
Gaussian/Gumbel generator, reset identically per seed. Freeze both original semantic readers and use the original
FP16-rounded state interface at decoding. The completed historical BF16 rollout is not relabeled as FP32.

The completion head is frame-local given belief/action belief (noise embedding, per-frame spatial attention, FF, and
matching); it can therefore evaluate the current root frame alone without rerunning the recurrent backbone per sample.
Inspect/pin that source, and check the root-only versus full-time computation on a fixed first batch with identical noise.
Report tensor error and semantic parity; do not assume an exact floating-point equality from mathematical factorization.
All subsequent score contrasts use the freshly computed FP32 native probabilities. This remains a one-step marginal
diagnostic, not recursive generation or actor training.
