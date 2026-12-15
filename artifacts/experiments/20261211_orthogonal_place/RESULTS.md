# Continuous place memory with mutually unbiased bases

Saccade now has a working research writer that uses the explicit real bases in Guo et al. to bind its own denoiser features to learned place addresses. It runs inside the four-store AP1 trainer and the live dream loop. The canonical deployment change from this experiment is the separate full-width recursive least-squares optimization in commit `96287f66`. The trained comparisons below address the decision to replace ridge.

## How the paper enters the model

The place router first identifies a donor view through its existing learned pose and cell correspondence. The bank must then reconstruct the donor's continuous, layer-specific feature vector. Correct identification and faithful reconstruction have different success criteria. Exact orthogonal addressing provides an expensive reference. Each of four stores can keep 702 distinct view means within the bytes previously used for ridge. It also gives a test of the interference-free limit. [Guo et al., *Linear Attention Has Superlinear Capacity*, v1, §§2, 4.2 and Appendix B](https://arxiv.org/pdf/2612.03155v1).

The compact writer uses the first 702 directions from the paper's real 256-dimensional bases, rotated so the first basis is the identity. Each pair of directions in different bases has inner product of magnitude 1/16. A complete basis has the same vector sum as the others. Even in our partially used final basis, every direction individually has unit norm and coordinate sum one.

On the first eligible write from a new place, each store takes an unused direction in the current basis. It chooses the one that gives the smallest distance between the incoming feature and the feature already decoded along that direction. On a repeat it reuses that place's binding. In matrix notation the update is

```
v        = current denoiser store's continuous view features
g        = code for this learned address
eta      = current learned write weight / cumulative weight at this address
W_next   = W + eta * g * (v - transpose(g) W)
```

An old code's read changes in proportion to its inner product with the new code. The choice of a small observed correction therefore minimizes the largest immediate raw disturbance to the previously occupied complete basis. This is an online allocation rule. It uses the actual view features and the current coefficient matrix. Every read retains Saccade's learned prior, evidence mass, correspondence, and per-layer gated read-in. The world still learns its values and how to use them. No terrain labels enter the bank.

The paper uses these bases as a value vocabulary in its capacity construction. We use that same geometry for storage addresses while the model learns its continuous values. The normalized correction is a fast-weight delta update. Its application to repeated continuous observations, the first-write choice of code and the comparisons through Saccade's denoiser are extensions. The paper's guarantee over permutations of a finite vocabulary does not transfer to arbitrary continuous views. [Schlag, Irie & Schmidhuber, ICML 2021](https://proceedings.mlr.press/v139/schlag21a.html).

## What the geometry changes on real writes

We replayed 2,564 first writes beyond width 256 from four native stores over 12 high-load episodes. Each method saw the same locations, original denoiser features and original learned write weights. For each write we measured the largest perturbation to any previously bound view. We separately measured the change expected at the learned read-in by applying the trained projection and gates and the address's prior shrinkage. We resampled whole episodes, keeping their four stores together.

| Measure at each new write | Published basis vs sum-preserving random basis | Published basis vs learned ridge |
| --- | --- | --- |
| Largest disturbance of an old raw view | −67.61% [−68.02, −67.13] | Different prior conventions. See injected measure. |
| Largest disturbance after the gated read-in | −67.63% [−68.03, −67.16] | −61.11% [−63.68, −58.75] |
| RMS disturbance after the gated read-in over older views | −0.51% [−1.24, +0.23] | +70.60% [+62.39, +79.91] |
| Relative reconstruction error for the observation immediately written | Same shrinkage in both codebooks | 0.050% compact vs 47.24% ridge |

Ridge concentrates a write's disturbance on relatively few old associations. The structured writer distributes it more evenly and can fit the newly observed feature closely. A lower peak disturbance and better typical retention are separate claims. The independent pixel and dream comparisons below test the latter directly. [Event measurements](run/interference.json) · [Native ridge on identical writes](run/native_damage.json).

A smaller perturbation can still damage a correct prediction. We therefore measured the increase in squared error relative to each older address’s actual weighted observations. The largest normalized error increase per write fell **50.62% [48.26, 53.50]** versus balanced random and **57.23% [46.38, 65.34]** versus native ridge. Smaller increases were more widespread. At tape end, the median relative reconstruction error across episode-store pairs was 37.40% for the structured bank, 38.04% for balanced random and 41.03% for ridge. Against the most recent features at each address it was 41.97%, 42.36% and 45.54%. [Retained evidence](run/retained.json).

We also gave the random basis an allocator that explicitly minimizes its worst interference with old views, using its own nonuniform overlaps. Even with that advantage the structured bank reduced the largest old-view perturbation by 65.54%. Three further random basis draws reproduced the peak effect. [Optimized comparator](run/peak_control.json) · [Additional random draws](run/random_controls.json).

## Source-specific controls

On the frozen high-load monitor, assigning the paper's codes in chronological order raised archived pixel error by 2.75% against native ridge. Choosing an unused code by the correction it required lowered error by 19.36%. Directly paired, the allocation change reduced error 21.51% [7.14, 33.15]. A random orthogonal basis constrained to preserve the common direction, given the same allocation rule, reached a similar average. Structured versus balanced random was +0.78% [−5.94, +9.59]. The complete 702-row orthogonal table reduced error by 20.64% on this panel. Alternative code selection based on the learned gated read-in gave no further resolved improvement.

Under a common ridge fit on captured high-load payloads, median relative reconstruction errors were 42.9% for the published construction, 47.4% after flipping signs, 46.4% for independent random bases, and 42.6% for sum-preserving random bases. Flipping the signs preserves all absolute overlaps. The common direction matters as well as the magnitude of overlap. On the RGB panel the constraints separate less reliably. The random sum-preserving code even beat the paper code under the fixed ridge updater. These are useful controls when attributing the average gain. [Matched geometry and allocation comparisons](BENCHMARKS.md) · [Tape reconstruction errors](run/diagnostic.json).

## Test conditions

- Two continuations per writer began from the same historical four-store world, after its original 3,000-update training and an earlier 60-update AP1 trainer fork. Each used a fresh world AdamW, the recovered look-token head and its optimizer, active 80% learned gaze and refreshes every 16 updates. They crossed the production chunk-length boundary with 96 updates of 64 steps followed by 16 updates of 256. That gives 163,840 TRAIN observations per arm. This is a continuation comparison. The deployment eye-release schedule and a from-scratch AP1 fit are outside it.
- The two TRAIN seeds saw 514 and 545 episodes including partial episodes. Respectively 13,719 and 11,838 frames occurred after reaching 256 places, with 2,609 and 1,726 new overflow addresses. Their fullest episodes reached 549 and 577 distinct poses. The source geometry affected actual training examples. [Counted training exposure](run/exposure.json).
- All factual comparisons share actions, history, gaze and denoising noise. Pixel error is measured on raw observation crops predicted through each world's own learned decoder. A second metric compares generated latents to the same reference encoder. We also refitted each terrain reader on TRAIN. Using the same evaluator across checkpoints cannot remove training-induced encoder or read-in changes. Crossed writers on the same trained weights isolate that alternative for the orthogonal table.
- The panel includes 64 ordinary DEV episodes, 24 DEV episodes selected for observed terrain changes, 16 DEV episodes selected for heavier address load and 16 high-load monitor episodes excluded from training. All exclude previously reported DEV roots. The high-load monitor informed the adaptive refinement. A separate frozen-world check includes an additional disjoint monitor cohort. The FINAL split remains sealed. For standard comparisons we score each 16th frame in the specified interval. The changed cohort additionally scores every frame where a previously witnessed replacement returned. An archived cell was last seen more than eight steps ago. The 4,083 changed targets count occurrences, including repeated encounters with the same place.
- The visual comparisons use a fully noisy target and a half-signal target, with weights 0.10 and 0.55. Intervals resample whole episodes. They describe query sampling within these panels and do not estimate variation over training seeds. Directions and signs for the ablations were fixed. Comparisons examined while developing the allocator are exploratory.
- The live shadow dreams have 12 roots, four draws per root and 32 frames. Both versions receive recorded actions and motion. In one version the actual outcomes and fixation tape are supplied. In the other, the eye chooses looks and the world samples rewards and continuation. Both feed their own generated visual history back. The latter logs a premature terminal and continues for a common 32-step visual horizon. Task performance under autonomous motor control remains unmeasured.

## What changed in the jointly trained world

| Archived or changed-cell pixel error against trained ridge | Seed 73034 | Seed 94673 |
| --- | --- | --- |
| High-load monitor, 341 archived targets | −27.49% [−41.79, −15.17] | −16.90% [−38.43, −1.16] |
| Independent high-load DEV, 390 archived targets | −4.00% [−10.16, +0.06] | −3.93% [−14.25, +2.17] |
| Ordinary DEV, 1,036 archived targets | +1.18% [−0.61, +3.00] | −1.13% [−2.75, +0.67] |
| Revisited terrain whose change was already observed, 4,083 targets | −0.05% [−2.42, +2.62] | +2.48% [+0.41, +4.50] |
| High-load monitor with 10% of motion increments dropped | +18.06% [−0.88, +39.33] | +25.14% [+9.67, +46.58] |

The uncompressed 702-slot table reduced high-load archived pixel error by 23.23% and 17.55% across the two continuation seeds. With the trained ridge world's weights held fixed and only the bank changed to the table, the corresponding improvements were 18.69% and 17.84%. Thus an appreciable gain survives holding perception, denoising and the pixel decoder fixed. The compact writer occupies 37.5% of the table's persistent per-stream bytes. Directly against the adaptive sum-preserving random writer after training, the compact writer's point estimates favored it on high-load pixel error, with intervals spanning zero for both seeds. We can attribute reduced worst interference to the structured directions. Average prediction loss alone does not resolve a unique winner among the two adaptive bases.

The compact writer's ordinary-revisit pixel errors were 58.09% and 56.61% lower than each world's own empty memory. On previously witnessed terrain changes, the corresponding improvements were 24.43% and 26.98%. Those controls show that both worlds use what the memory supplies. A strong empty-memory effect can coexist with a small or negative advantage over another working memory.

On 64-step updates the compact bank took 2.268 and 2.251 seconds versus 2.269 and 2.306 seconds for native ridge. On 256-step updates it took 8.441 and 8.442 seconds versus 8.788 and 8.937 seconds. These are steady measurements on the RTX 3060 Laptop GPU, excluding the first update of each length. Complete fork timings include initialization and compilation. The compact bank peaked near 3.49 GiB in the trainer versus about 3.61 GiB for ridge. The cost of playing the world one frame at a time is measured separately.

A second frozen checkpoint reproduced the high-load benefit on the same 341 targets, at −17.40% [−32.59, −6.47] versus its own native ridge. On 16 additional, previously uninspected monitor episodes (212–295 distinct poses, 439 archived targets) the paired effect was −0.37% [−6.09, +4.96]. This replication supports a load-dependent advantage. It also limits how confidently the larger number can be extrapolated to ordinary play. The two historical origins descend from the same underlying pretrained world.

The 32-step dream result changes sign across training seeds. With the learned eye and self-sampled outcomes, full-horizon pixel error changed by +3.45% [−9.66, +19.91] and −15.46% [−43.24, +20.12]. With fixed gaze and recorded outcomes the results were +9.94% [−3.63, +27.39] and −14.13% [−42.54, +28.24]. Each measurement pairs four draws on 12 episodes. Neither condition establishes a reliable long-horizon advantage. The full table's own-gaze results also changed sign across seeds. [All rollout horizons and terminal counts](BENCHMARKS.md).

## Where confident recall fails

A fixed translation of the entire trajectory left all 341 audited archived correspondences correct. With 10% of motion increments silently removed, 317 got a donor and only 32 pointed to the correct physical cell. The median similarity on wrong matches was 0.99969. At a 2% drop rate the router found 328 donors, of which 95 pointed to the correct cell. Code geometry changes how well a binding is stored. It cannot repair a wrong place identity. This is a diagnostic stress under fabricated unflagged sensor loss. Real robot odometry and recovery via recognition remain open. [Physical correspondence audit](run/address_stress.json).

## Engineering and validation

Live fast weights, address directory and write statistics use 2,799,304 bytes per lane. The orthogonal control uses 7,469,288 and the native four-bank ridge state uses 7,471,104. The compact research implementation uses a shared 718,848-byte FP32 codebook and Saccade's existing growing sightings history. The 62.5% bank-state saving is not an equivalent reduction in total process memory. Live storage rounds at each write. The training chunk rounds at chunk boundaries. A CPU streamed replay of 273 distinct places differed from the chunked read by 0.050% in relative norm. The experimental directory has a hard guard at 702 distinct tags. Stable tags presume a recurrent learned place address. A continuously drifting tag need not repeat.

An independent event-by-event implementation reproduced the adaptive chunked read to 1.41e−7 relative and gradients to 9.91e−6 on the tested small-width overflow fixture. Replacing the future hidden payloads, poses and gaze left the prefix exactly unchanged and gave zero gradient to the future. Forking a live dream and writing to it preserved the parent state. The canonical streaming integration passed all 96 tests. [Gradient receipt](run/bank_gradients.json) · [Causality receipt](run/causality.json) · [Production integration](INTEGRATION.md).

### Using the source geometry to accelerate the actual writer

Each overflow basis factors exactly into input signs, a Walsh-Hadamard transform, an output permutation and output signs. The 3,072 bytes of factors reproduce all 114,176 entries of the two used overflow blocks, including the partial block. The search kernel uses these factors. The reference and optimized live readers retain the shared dense codebook for read and update operations. On all 2,564 recorded new-address decisions it selected exactly the same code as FP32 dense scoring. Maximum relative score discrepancy was 2.39e−7. At four stores and 256 available directions the search took 0.0656 ms, against 0.2289 ms for FP32 dense scoring and 0.1639 ms for FP16 tensor-core multiplication with FP32 output. [Kernel benchmark](run/structured_cuda.json) · [Tape check](run/search_parity.json).

| Bank update and read on the same high-load tape | One stream, 1,024 steps | Four streams, 768 steps |
| --- | --- | --- |
| Native rank-one ridge | 4.52 ms | 9.83 ms |
| Full orthogonal table | 4.89 ms | 10.69 ms |
| Compact reference | 8.53 ms | 14.40 ms |
| Compact with grouped queries and structured search | 5.40 ms | 10.89 ms |

These are complete bank operations including routing, with incoming denoiser features already computed. The last row combines batched reads with the faster allocation search. The separate matched live parity replay visited 369 distinct places on one stream and 259–311 on four streams. The two compact implementations made identical assignments and ended with identical coefficient matrices. The relative read discrepancy was at most 1.08e−6 under alternating BF16/FP32. The published dream numbers used the reference stream. [Complete bank timings](run/live_cost.json) · [Matched optimized replay](run/fast_live.json).

The shareable bundle includes the two-page brief, anonymous paired episode sums and a standalone NumPy verifier. The verifier reproduces 34 comparisons without world weights, GPU or corpus. [Empirical replay](output/Saccade_empirical_replay.zip).

[Paired benchmarks](BENCHMARKS.md) · [Experiment plan](PLAN.md) · [Reproduction](REPRODUCE.md)
