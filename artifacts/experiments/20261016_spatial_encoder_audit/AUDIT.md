# Independent R56 spatial-encoder evaluation audit

2026-10-16. CPU diagnostics only; no GPU work, optimizer updates, checkpoint changes, or edits to R56's code/readers/launchers. Stage 2 was left running. The audit's files are isolated in this directory and `artifacts/eda/spatial_encoder_audit_v1/`.

```mermaid
flowchart LR
    P[One 7×7 RGB tile: 147 values] --> E[Patch embedding: 192 values]
    E --> V[12-layer ViT and learned final LN]
    V --> R[Raw: extra affine-free LN]
    V --> S[Spatial: learned Linear–BN–GELU–Linear]
    R --> Q[Same-capacity ridge probes]
    S --> Q
    P --> C[RGB / random-encoder controls already decode well]
    Q --> D[Decodability of these feature stages]
    D --> N[Predictive sufficiency remains a separate question]
```

## Answers

1. **Partly fair as a comparison of complete deployed states and predictors; not a clean attribution to the encoder backbone or patch supervision alone.** Probe capacity, fitting, data selection and labels are shared. Feature stages, normalization, predictor training conditions and encoder replication are not identical. The claimed episode separation is false.
2. **Most of the striking static decodability is available without predictive representation learning.** On a matched small CPU panel RGB alone scores 96.28% tile accuracy; a wholly untrained ViT scores 95.66%; Raw@10k scores 97.15%. High decoding also persists with genuinely disjoint episode seeds. Predictive training offers a modest aggregate decoding gain in this control; these numbers do not identify a causal percentage of learned predictive structure or establish dynamics sufficiency.
3. **Several evaluation defects must change the interpretation of Stage 2, but the audit found no reason to discard or interrupt its training.** Repair/recompute evaluation and uncertainty before accepting a verdict. BatchNorm buffers are loaded correctly; a matched-corpus control did not support a serious BN failure.

## What was read

The complete NOTEBOOK (12,547 lines) and WHITEBOARD (736 lines) were read across independent audit passes. We reviewed current D4MJ LeWM architecture, status and evaluation contracts, encoder/projector/objective, recipe and sampler; R2/R56 implementation and preregistration; diagnosis-store generation; and the experiment directory inventory and selected historical evidence/READMEs. No new architecture literature review was conducted.

Relevant historical boundaries are consistent with this audit: [R2](../NOTEBOOK.md#r2--representation-is-the-drift-of-persistent-content-contextual-20261015_whiteboardrep_layerspy-rep_driftpy), the source-player corrections in NOTEBOOK around lines 1025 and 10750, earlier rare-event AP/precision results around 10289, and the readout-transfer correction around 11451. Historical results were treated as context; the numerical controls below were run afresh.

## Exact Tier A tensor contracts

Both arms receive native uint8 `[N,63,63,3]`, add a singleton time axis, convert to NCHW float32, divide by 255, and normalize by ImageNet mean `(0.485,0.456,0.406)` / std `(0.229,0.224,0.225)`. The ViT is depth 12, width 192, three heads, 7-pixel patches, and zero dropout. All 81 patch tokens include the backbone's learned final LayerNorm.

| Boundary | Raw | Spatial |
|---|---|---|
| Checkpoint path | canonical joint encoder `step-002000.pt` or `step-010000.pt` | requested spatial checkpoint's `encoder` |
| State after backbone | `F.layer_norm(tokens,(192,))`, affine-free, default eps 1e-5 | saved `patch_proj`: Linear 192→2048, BatchNorm1d 2048, GELU, Linear 2048→192 |
| Final state norm | extra per-token LN | no extra final LN |
| Feature extraction mode | encoder `.eval()`, FP32 | encoder and projector `.eval()`, FP32; saved BN running statistics |
| Probe feature storage | FP16 on CPU | same |
| Tile and mob input | map tokens `S[:,:63,:]`, flattened to `[cells,192]` | same shape, different feature stage |
| HUD input | `S[:,63:,:]`, flattened `[frames,3456]` | same shape, different feature stage |

Code: [PatchState](../20261016_spatial_encoder/spatial_eval.py#L42), [LeWM encoder](../../../d4mj/lewm.py#L56), [projector](../../../d4mj/lewm.py#L13). The source-level line numbers in these links can also be found directly in the named files.

Every supervised A1 probe is closed-form ridge on CPU float64 with a fitted bias; the bias is regularized too. The penalty is `0.01 * trace(XᵀX) / dimension`. Features are not centered or standardized by the probe. Tiles use 17 one-hot outputs; zombie/cow use separate scalar binary-label ridge fits; HUD jointly predicts the four displayed normalized health/food/drink/energy values. There are 193 inputs including bias for each map probe and 3457 for HUD. Identical seeded map subsampling caps fitting at 400,000 cells. There is no arm-specific optimizer, early stopping, capacity tuning or threshold selection on test labels. K-means is fitted separately per encoder with K=1024; A3 uses the same seeded 20,000 test cells.

The full protocol uses the root frame plus each future's alive prefix, duplicates the root once per future, and produces **23,649 fit / 10,154 test frames** for each arm. Labels come from exact visible simulator state, not the probe predictions. A1 tile labels are visible tile one-hot argmax, mob channels are zombie/cow presence, and HUD labels are rounded displayed values divided by nine. No diagnostic labels enter representation/predictor training.

These are equal-capacity *readers*. Spatial's learned nonlinear projector changes the effective input map, geometry and ridge conditioning; equal reader capacity does not make this a backbone-only comparison.

## Fresh CPU controls

Reproduce with `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python artifacts/experiments/20261016_spatial_encoder_audit/controls_cpu.py`.

Data: the exact 400 R56 selected roots; each root's context-end frame plus alive factual-future frames at steps 4/8/12/16, **1,999 frames**. Original split is the same first 280 / last 120 roots. A second split groups those selected roots by episode seed, using a fresh fixed permutation and no shared seeds. All states use identical labels, samples, FP16 quantization, ridge fitting and fit-only mob thresholds. RGB has only 147 features and therefore fewer probe parameters. Random features were never optimized. The small panel has fewer fit cells than the 400k cap; it is **not** a complete Tier A rerun, and it has no selection/confirmation claim.

| Features | Original split tile % | Episode-disjoint tile % | Original split zombie / cow ROC AUC |
|---|---:|---:|---:|
| RGB pixels, 147 dimensions | 96.28 | 97.38 | .9994 / .9971 |
| Untrained patch embedding + LN | 95.34 | 96.74 | .9992 / .9971 |
| Untrained final ViT + Raw LN | 95.66 | 97.16 | .9972 / .9973 |
| Raw@10k patch embedding + position + LN | 94.91 | 96.33 | .9985 / .9971 |
| Raw@10k final state | 97.15 | 97.85 | .9934 / .9972 |
| Spatial@2k backbone + Raw LN | 96.65 | 97.69 | .9932 / .9991 |
| Same Spatial@2k after learned projector | 94.48 | 95.37 | .9871 / .9850 |

Two additional independent random patch embeddings give 95.29–95.38% tile accuracy under the original split (96.51–96.77% under episode separation). The trained Raw convolution is rank **147/147**, singular values **0.03938–0.52345**: the pre-LN linear map is injective on the 147 pixel values. LN can remove information, so injectivity is asserted for that linear map, not its normalized output.

Raw's final-state improvement over RGB is **0.86 percentage points** on the original split and **0.47 points** on the episode-disjoint split; over this untrained final ViT it is **1.49 / 0.69 points**. Do not turn these differences into an estimate of the amount of predictive structure. They measure static ridge decoding under one protocol, without uncertainty, and the two data partitions have different class mixtures.

R2's layer 0 is *trained* embedding plus position, not an untrained baseline. CLS loss backpropagates through shared embedding and attention parameters. “No gradient to patch tokens” should read “no direct patch-level prediction/regularization objective”; the exported final patch outputs themselves are not the canonical training targets. R2 also standardizes probe dimensions, uses a different ridge penalty/sample cap, excludes the player slot, and discards an entire future if it dies. Its 96.4% versus R56's 97.3% are not the same protocol.

Evidence: [controls_v2.json](../../eda/spatial_encoder_audit_v1/controls_v2.json), [script](controls_cpu.py), [log](controls_cpu_v2.log). The earlier completed control JSON was retained as `controls.json`; v2 adds player-slot stratification and tie-aware AUROC sensitivity without changing the results above. The supplemental precision/recall fields use `score >= threshold`; production Tier B uses strict `score > threshold`. Threshold values are fitted in the same way, but those supplemental decision counts are not an exact reproduction of the production inequality. This distinction does not affect the tile, AP or ROC-AUC results reported here.

## Rare classes and reader calibration

The official Tier A JSONs report micro tile accuracy and ROC AUC, without class support, macro recall, AP, or threshold precision/recall. On the complete test-label panel classes 0, 6 and 16 have **zero examples**; class 10 has only **548 / 639,702 cells**. Broad claims about all 17 tile classes are unsupported.

The small control exposes this distinction:

| State | Tile micro % | Macro recall over present classes % | Zombie AP | Cow AP |
|---|---:|---:|---:|---:|
| RGB | 96.28 | 82.40 | .9835 | .9921 |
| Untrained final ViT | 95.66 | 78.29 | .9640 | .9904 |
| Raw@10k final | 97.15 | 75.19 | .9773 | .9888 |
| Spatial@2k backbone + Raw LN | 96.65 | 76.68 | .9828 | .9899 |
| Spatial@2k projected state | 94.48 | 48.47 | .9140 | .8921 |

For example, Raw has zero class-15 recall on 129 test examples despite 97.15% micro accuracy; Spatial's projected state has zero recall on several supported classes. These are fixed-ridge decodability findings, not proof that the information is absent or that the 10k result will reproduce the 2k result.

The original 0.5 threshold was inappropriate for highly imbalanced ridge scores. The current code correctly chooses thresholds using **fit** labels only. However, population-rate matching is not conditional probability calibration. Existing MoP-SIG@2k controls read mobs on **84.38%** of real-next cells with certain presence and **34.40%** at branching cells whose true rate is **41.60%**. VIC's certain-presence control is only **65.35%**. Thus apparent model underproduction includes reader measurement bias. These decoded-real rates are sensitivity references, not mathematical ceilings on generated reads. B4 compares decoded generated census to exact real census without the corresponding decoded-real census at each depth.

The correction should retain real-next controls, report AP and precision/recall at the actual thresholds, add threshold sensitivity and decoded-real depth controls, and report rare-label denominators. A high health R²/correlation alone does not validate attack recall at the 0.5-unit change threshold.

## BatchNorm and evaluation mode

There is a real mode asymmetry: Spatial trains its encoder/projector under BF16 autocast with train-mode patch BN across **128×4×81 patches**. Raw-predictor extracts frozen FP32 eval features outside autocast and autocasts the predictor. Evaluation extracts FP32 eval features for both. These differences merit a check; they are not, by themselves, confirmed failures.

We loaded MoP-SIG@2k and took one exact TRAIN `JointSampler` draw using seed+1, B128×T4. A copied projector used train mode; the original eval projector's state remained bitwise unchanged. Source manifests, checkpoint/probe hashes, episode IDs and starts are recorded. Full shard rehashing was skipped in this control. The MSE below is the router-weighted expected-prediction MSE for frame 2→3 (zero-based) only, not the full two-transition winner-take-all training objective; the JSON also preserves best-head MSE.

| CPU precision | Train/eval state RMS difference relative to train RMS | Mean health-read shift, shown units | Expected target MSE eval / train BN |
|---|---:|---:|---:|
| float32 | 6.96% | .05585 | .114441 / .114421 |
| bfloat16 | 6.98% | .05879 | .114451 / .114453 |

BN has `num_batches_tracked=2000`, running std mean .56184 versus batch .56282. Eval output is batch independent (single-frame versus whole-batch max difference **0**). Mob-threshold disagreements are about .06–.11% of cells. This control provides **no evidence of broken running statistics or a major predictor-error explanation on this TRAIN batch and transition**. It does not validate every diagnosis distribution, seed or 10k checkpoint, or claim CPU/CUDA numerical equivalence. Do not recalibrate BN on held-out diagnostic frames to improve these results.

Evidence: [BN JSON](../../eda/spatial_encoder_audit_v1/bn_diagnostic.json), [BN script](bn_diagnostic_cpu.py).

## Confirmed defects and their consequences

| Defect | Verified evidence | Interpretation / smallest evaluation repair |
|---|---|---|
| Root split is described as episode split | `spatial_eval.py:120–122`; collector `20260926_diagnosis/futures.py:92–108` | 1002 roots / 143 episodes; selected fit280/121 seeds, test120/82 seeds; **76 shared seeds and 113/120 test roots from fit episodes**. Split probes by seed and rerun downstream readers/evaluation. No encoder-training leakage was demonstrated. |
| Tier B inherits that split | `tierb_eval.py:83–85` | Its held-out-root statement is true; independent-episode generalization is not established. |
| A2 ignores mobs when defining persistence | `spatial_eval.py:178–189` | Full test mask admits **7,801 mob-changing cell pairs among 563,434 terrain-equal pairs (1.38%)**. Correct mob equality before calling drift “nuisance.” |
| Source-player cells are included | Same mask excludes destination 31 only | **3,440** admitted pairs have source 31. Exclude both source and destination player; recompute A2 and check the Stage 1 selection rule. The audit did not determine whether selection flips. |
| HUD salience uses only four stats | `spatial_eval.py:138,205` | Inventory-only displayed changes enter “unchanged.” Use all shown HUD/inventory values for this A2 label; A1's four-stat targets are otherwise correct. |
| AUROC does not average tied ranks | `spatial_eval.py:94–99` | Confirmed formula defect; on this small panel corrected-versus-original AUROC differs by less than 1e-6. It does not explain Raw's near-perfect AUC here. |
| Nuisance denominator is not identically sampled across arms | unseeded global `torch.randint`, `spatial_eval.py:210` | Reuse predetermined cell pairs for cross-arm comparison. Materiality not quantified. |
| Analyzer entry point cannot import DV16 | `stage2_analysis.py:17–19,52` | Direct CPU execution reproduces `ModuleNotFoundError: No module named 'dv16'`; experiment import paths omit `/experiments/`. This is a postprocessing failure, not a training failure. |
| Main Stage 2 runner does not invoke analyzer | `run_stage2.sh:16–22` | It ends after Tier B and `echo stage2_done`. Its completion marker does not mean the primary statistical verdict was computed. Preview invokes analyzer but hits the import defect. |
| B3 report changes estimand | `tierb_eval.py:60–67` pools action pairs; `stage2_analysis.py:87–95` averages root AUCs | Choose/label one estimand and match the point estimate to the bootstrap. |
| Intervals ignore episode grouping | `stage2_analysis.py:61–98` clusters B1 by root, resamples B3 roots | DV16's 200 roots span143 episodes;99 roots lie in42 repeated episodes, max4 roots/episode. Resample episode-seed groups; existing significance can be overstated. |
| B2/B4 guard is unfinished | `stage2_analysis.py:99–106` copies aggregates and says “B2/B4 to be checked” | No paired uncertainty/non-inferiority check implements the preregistered “not worse beyond noise” clause. Save per-root/episode contributions; withhold an overall success verdict until guards are evaluated. |

## Methodological concerns, not confirmed bugs

- **Feature-stage attribution:** Raw's LN side tokens versus Spatial's trained nonlinear projector are legitimate deployed interfaces, but their comparison cannot isolate backbone learning. The common-LN preprojector control above materially narrows the apparent decoding deficit.
- **Ridge geometry:** the common trace-scaled penalty does not equalize per-dimension anisotropy. A fixed-probe loss can reflect conditioning rather than irrecoverable information loss. Report common-stage probes and modest fit-only regularization sensitivity before stronger claims.
- **Predictor learning problem:** Raw-predictor trains 10k updates on a stationary pretrained target; Spatial's predictor co-trains for 10k against moving targets. Spatial clips encoder, CLS world, projector and predictor gradients jointly; Raw clips predictor alone. Same architecture/loss/data/update budget does not isolate frozen encoder quality.
- **Seed meaning:** Spatial seeds before bundle/projector/predictor construction; Raw reseeds immediately before predictor construction, so same seed does not mean identical predictor weights. Spatial has two encoder seeds; Raw retains its one canonical encoder and replicates predictor seeds. These are useful runs, but not a fully paired encoder-seed effect.
- **Scope:** two-frame context and B3's noop-plus-four-moves task do not test long hidden timers, the established SLEEP blind spot, actors, or coherent joint stochastic samples. Both arms share the context limitation.

## Practical interpretation of Stage 2

Let the authorized training finish. Preserve the current checkpoints and negative results. Before accepting its scientific verdict, fix the evaluation split/masks/postprocessing in a separate reviewed change, keep old outputs, and rerun evaluation from the existing checkpoints. Verify whether corrected Stage 1 readings still select MoP-SIG; report the answer rather than silently changing the selected arm. Add common-stage and rare-class results, retain real-next reader sensitivity controls, cluster uncertainty by episode, and implement the B2/B4 guard. None of these findings requires another GPU training campaign to establish that the present evaluation has limitations.

A positive result would support the selected projected Spatial interface plus its jointly trained predictor under this budget. A negative result would not establish that patch-supervised backbones are intrinsically worse: projection, conditioning, reader transfer and moving-target predictor training remain separating explanations. Static probe performance alone establishes neither result.
