# Corrected backbone mechanism Part B

Declared 2026-10-17 before corrected Part B results. This is the bounded correction of the already authorized, read-only measurement in `20261016_spatial_encoder/BACKBONE_MECHANISM_PROTOCOL.md`. It changes neither training nor the completed Part A. The original Part B failed with CUDA OOM before any checkpoint result; preserve its error and report it as a failed measurement, not a negative result.

## Question and boundary

WHITEBOARD §8 asks for reconstruction-free imagination that separates nuisance, history and chance and improves decisions. Sections 18–22 distinguish static decodability, the deployed projector, the backbone and downstream dynamics. R68 established a downstream deficit for the **MoP-s1 backbone recipe** against matched Raw-D, with approximately equal static decoding ceilings. It did not identify the cause. Earlier 97–99% patch-SIGReg projection shares concern the patch projector; they are not ViT gradient shares.

This assay asks which weighted loss components point toward worse local backbone transport/position-associated geometry at saved MoP checkpoints. It measures first-order sensitivity, not whether any term caused the D performance difference. No encoder/world training, optimizer step, finite parameter update, architecture ablation, simulator replay or new evaluation collection is authorized by this protocol.

## Fixed scope

- MoP seeds 1 and 2, checkpoints 1k, 2k, 4k and 10k: eight checkpoints, with no result-based selection.
- The original four unchanged B128, T4 TRAIN JointSampler cohorts, generated with sampler seed `20261110`; identical episode/start/action tapes across all checkpoints. Each cohort is one separate statistical BN batch. Do not concatenate the four cohorts or replace rare-event-poor batches.
- Preserve CLS SIGReg seed `77 + batch_index` and patch SIGReg seed `88 + batch_index`. Save the actual directions and patch picks, so checkpoint/device changes do not redraw the random problem. The patch regularizer uses 512 picked patches per frame index and coefficient `.09 * 128 / 512 = .0225`.
- Weights, saved optimizer moments and all original buffers are read-only. All mutable modules and buffers are private copies. Reset private BN buffers from the checkpoint for each independent cohort; no updated buffers are written back.
- The primary experiment is CPU FP32 with the CPU reference Mamba implementation; no GPU is used. Preserve the exact loss functional and all three complete train-mode BN populations below. Record the reference backend and dtype. This is a numerical adaptation from the original GPU BF16 trainer, not bitwise reproduction of its arithmetic; results characterize the CPU FP32 diagnostic at the saved weights.
- Write the new implementation as `artifacts/experiments/20261017_backbone_mechanism_review/part_b_v2.py`; IDs, logs and results go only under `artifacts/eda/backbone_mechanism_v2/`. Never overwrite `artifacts/eda/backbone_mechanism_v1/repr.json`, the original protocol, failed Part B logs, existing checkpoints, NOTEBOOK or WHITEBOARD.

The bounded invocation, from the repository root, is:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python artifacts/experiments/20261017_backbone_mechanism_review/part_b_v2.py --out artifacts/eda/backbone_mechanism_v2 --threads 4
```

The wrapper fixes the eight checkpoints, four original cohorts and CPU FP32/reference-Mamba execution above; its CLI must not introduce result-based checkpoint, cohort or device selection. This protocol records the launch command; it does not itself launch the run.

## Backbone-only parameters

The attributed vector contains only `LeWMEncoder.backbone.*` parameters: patch embedding, CLS/position embeddings, the twelve ViT blocks and final ViT LayerNorm. Exclude `LeWMEncoder.projector.*`, the world, patch projector, patch predictor and IDM parameters from this vector. The CLS projector and world still participate in computing the **CLS-to-backbone** gradient path; excluding their parameters does not delete their influence on the ViT.

Report a disjoint partition: embedding/CLS/position parameters; blocks 1–4; blocks 5–8; blocks 9–12; final ViT norm. Pin names, shapes and counts. Map saved AdamW moment entries to those exact names using the original optimizer construction order, not an assumed standalone-backbone parameter order. Missing moments are an explicit unavailable result, not zero-filled evidence.

## Memory-bounded computation

Factor the chain rule at the ViT's final hidden-state outputs. This preserves normalization cohorts while avoiding a simultaneous full-batch ViT/predictor graph.

1. **Head/leaf cotangents.** Obtain the complete cohort's native final CLS and patch outputs with bounded, framewise backbone forwards. Make private CLS/patch leaves and compute all head losses on the full declared cohort. Preserve train-mode BN exactly: encoder CLS projector sees 512 rows, patch projector sees 512 × 81 = 41,472 rows, and the Mamba prediction projector sees 128 × 3 = 384 rows. Never normalize separate backbone/predictor chunks as if they were separate BN batches. Predictor chunks are allowed because its LayerNorm and zero dropout are sample-local, provided losses retain their full-cohort denominators.
2. **Streamed ViT parameter VJP.** Scatter each term's CLS and patch cotangents back to the appropriate full-token positions. Recompute the ViT forward on bounded frame chunks and sum vector–Jacobian products into the backbone parameter vector. Use every frame once per required VJP; no window or token is dropped. ViT normalization is frame/token-local, so the streaming boundary must not change the BN populations in stage 1.

The six weighted components are:

| Component | Weight/path |
|---|---|
| CLS prediction | full online-target next-CLS MSE, including both prediction and target paths |
| CLS SIGReg | `.09` |
| Patch MSE input path | actual hard-winner minimum MSE, target detached |
| Patch MSE target path | the same winners, candidate detached |
| Router CE | `.1`; winner indices treated as fixed non-differentiable labels |
| Patch SIGReg | `.0225` on the fixed patch sample |

Freeze the hard winners from the actual forward when splitting patch paths. The two split **gradients** must sum to the full undetached patch-MSE gradient. Their scalar values each equal the full MSE, so adding those scalar values would double-count the objective. Construct the direct total loss with the unsplit patch MSE exactly once.

Record leaf-cotangent and parameter-VJP addition residuals against the direct total. Before the bounded run, test the operator identities on tiny examples in both FP32 and BF16: split-input/target gradient addition, direct-total versus component cotangents, streamed versus unstreamed VJPs, and predictor chunking with full-population BN. Declare dtype-specific tolerances before these checks, report their actual residuals, and preserve a failing check. The BF16 tiny checks establish operator identity under reduced precision; they do not turn the actual CPU FP32 run into a GPU BF16 reproduction. Do not call a resource failure, unsupported derivative or failed parity check a scientific negative.

## Gradients and saved second-moment preconditioning

For term `t`, cohort `b`, checkpoint `k`, let `g[t,b,k]` be the backbone gradient. Define the saved diagonal factor independently for each backbone parameter:

`P[k] = 1 / (sqrt(v[k] / (1 - beta2 ** saved_step[k])) + epsilon)`.

Use that checkpoint's saved step, second moment, beta2 and epsilon. Report `u[t,b,k] = P[k] * g[t,b,k]` as a **saved-second-moment-preconditioned diagnostic gradient**, never as the actual AdamW update. It omits the historical first moment, weight decay, current-moment update and actual globally coupled clipping. No parameters are stepped.

For each cohort and the arithmetic mean across four cohorts, report on both raw `g` and preconditioned `u`:

- total norm and each term's norm;
- additive projection `dot(g_term, g_total) / ||g_total||²`, norm ratio and cosine; the projection shares must sum to one when the denominator is nonzero;
- the same summaries in the disjoint parameter groups;
- cross-cohort direction consistency `||sum_b g_term|| / sum_b ||g_term||`, and its preconditioned counterpart.

The original implementation accumulated a four-cohort sum. The mean differs by exactly a factor of four, leaving projection shares, cosines and effect signs unchanged; label both scales if reproducing original-style magnitudes. Do not describe a four-gradient sum as evidence that all four cohorts agree. Flag zero/near-zero totals and cancellation instead of dividing into an unstable percentage.

## Fixed metric panel and first-order effects

Freeze the original `_panel` selection before any corrected gradient values are read: diagnosis `split_v2.json` FIT roots, their factual first successor if alive, sorted source order. Keep its existing camera-shift/persistence rules and tie handling. Store root/episode IDs, selected pairs, frame IDs, labels and exact actual counts. There are at most 280 FIT roots: the nominal caps of 256 moved pairs and 512 frames are upper bounds, not guaranteed sample sizes. Do not pad or resample to manufacture those counts.

Metric features are eval-mode backbone patch outputs with the same extra per-token LN as the original panel; no learned patch projector enters a metric. The first-order panel is a FIT subset version of the Part A quantities, not the derivative of the complete all-roots Part A statistic.

- **A1 legacy replication:** aligned-copy error divided by screen-copy error on the same persisting, camera-moved panel cells. Higher is less compatible with neighbor-token copying.
- **A3 legacy replication:** the additional variance explained by screen position within `(tile, zombie/cow bits)` classes, retaining the original player-cell inclusion. Higher means more **position-associated** variation; it does not isolate positional embeddings or nuisance.
- **Static mob-probe loss:** fit one shared ridge reader across flattened map positions at each checkpoint, then hold its weights fixed while differentiating its panel MSE. This is in-panel supervised accessibility, not held-out task performance. The original protocol's “separately fitted per cell” explanation is incorrect.

Predeclare two additional, separately named secondary controls before any corrected gradient is inspected:

- **A3_full_nonplayer:** compute A3 using `(tile, full_mob_bits)` classes, where `full_mob_bits = L & 15` represents the 16 presence combinations of zombie, cow, skeleton and arrow; exclude player cell 31. Keep the original panel, group-statistic definition and denominator handling. Report the changed support, number of occupied label groups, cell counts and independent episode counts; full labels can leave much sparser groups.
- **A1_mobonly:** compute the legacy aligned/screen transport ratio on the same moved, persisting, nonplayer cells, additionally requiring nonzero full mob bits at the aligned source and destination. Persistence already requires equality of their full mob bits. Report eligible cells, moved pairs, roots and independent episodes, both globally and per cohort/checkpoint where relevant, together with numerator and denominator. Empty support or an effectively zero screen-error denominator is unavailable, not a favorable transport result.

These controls test the sensitivity to coarse mob labels/player inclusion and to terrain-dominated transport. They do not replace the legacy metrics, rewrite the unchanged Part A, or supply the primary sign rule after the legacy results are known. Their own effects, support and sign consistency are reported as secondary evidence, with the same numerical safeguards.

For each metric `M`, term and cohort, report:

`effect[t,b,k,M] = -dot(gradient_theta(M), u[t,b,k])`.

Positive means the hypothetical local descent direction raises the metric: worse A1/A3 or worse static probe loss. Report unscaled effects, the sum/mean, `effect / sum(abs(effect))`, and `abs(sum(effect)) / sum(abs(effect))`. The latter exposes cancellation; normalized effects are not causal percentages. Show all four per-cohort signs, magnitudes, mean, spread and positive/negative counts alongside every checkpoint aggregate. The metric gradient can use the same leaf/VJP factorization; preserve global ratio/group-statistic derivatives.

## Predeclared readings, preserved and clarified

Retain the original requirement that the **same term and metric** have a harmful sign at both encoder seeds and at least three of the four checkpoints. Conservatively, the primary consistency statement requires at least three **paired checkpoint indices** where both seed-specific four-cohort mean effects are strictly positive. Also publish each seed's separate 0–4 count and the paired intersection, so no choice between readings is made after seeing values. Effects indistinguishable from numerical parity error are flagged as unresolved, not rounded into a harmful sign. Per-cohort agreement is reported as a robustness qualification; it is not silently substituted for the original checkpoint rule.

Before any corrected attribution is inspected, fix the numerical sign guard to `1e-5 * ||gradient(M)|| * ||u_term||`: effects within this band are unresolved. This is a conservative floating-point safeguard for near-orthogonal directions, not a confidence interval or a universal bound on CPU/CUDA differences. Keep unrounded effects and normalized directional cosines. Apply the same guard to per-cohort signs and retain the original strict-positive counts for transparency.

Preserve the original three outcomes:

1. **Original negative conjunction:** no material Part A MoP-s1/Raw difference on both A1 and A3 **and** no consistently harmful term. Its interpretation is limited to this transport/position mechanism and this assay. A negative Part B alone does not satisfy that conjunction; already measured Part A differences must remain in the record.
2. **Concrete suspicion:** the original material Part A difference criterion is met, and a term has the consistent harmful local effect above. Report a gradient/geometry suspicion, not identified causality for D persistence, motion or decisions, and not authorization for a training ablation.
3. **Anything else:** mixed/weak evidence as originally specified. A term with a large gradient projection but no consistent harmful metric effect is not identified as the mechanism. Cohort cancellation, seed disagreement or numerical ambiguity remains explicit.

Completed Part A already found that MoP-s1 transport improves from 1k to 4k while the earlier semantic-readout failure worsens, and MoP-s2 has no established final transport deficit. These observations limit a simple progressively worsening translation-consistency story; the corrected Part B cannot erase them. Full is contextual Part A evidence only and is not attributed by this MoP-only Part B.

This completes a bounded measurement of a narrow hypothesis. It neither changes R68's measured matched downstream result nor proves loss of all predictive information, coherent stochastic imagination, a general encoder failure, or a repair. Any NOTEBOOK interpretation follows only after the corrected results and mechanical checks are available.
