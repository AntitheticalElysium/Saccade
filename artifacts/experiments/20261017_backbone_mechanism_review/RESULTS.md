# Corrected Part B — completed independent CPU measurement

2026-10-18, Sydney. Eight registered checkpoints completed; process exit 0.

```mermaid
flowchart TD
    A[Saved MoP weights: two seeds, 1k / 2k / 4k / 10k] --> B[Same four TRAIN cohorts; complete train-mode BN populations]
    B --> C[Six weighted loss paths through the true ViT backbone]
    C --> D[Raw gradients and saved-second-moment scaling]
    D --> E[Local effect on fixed FIT geometry and reader metrics]
    E --> F[Measured: both SIGReg paths oppose relative token transport]
    E --> G[Mixed: position-associated variance and static reader loss]
    F -. causal link not identified .-> H[R68: worse matched-D persistence and motion; no established consequence gain]
    H -. broader capabilities still untested here .-> I[Coherent reconstruction-free imagination that improves decisions]
```

**Result:** the original protocol's **concrete local-geometry suspicion** criterion is met. Patch SIGReg points toward worse camera-aligned transport at all four paired checkpoints; shared CLS SIGReg does so at three. Neither position-associated variance nor static mob-reader loss supplies a consistent harmful term under the same paired-checkpoint rule. This identifies a local optimization conflict; it does not identify the cause of R68's downstream deficit or establish a repair.

The complete primary tables are in [SUMMARY.md](../../eda/backbone_mechanism_v2/SUMMARY.md), with machine-readable values in [summary.json](../../eda/backbone_mechanism_v2/summary.json). The [corrected protocol](CORRECTED_PART_B_PROTOCOL.md) was fixed before production attribution results. The original failed implementation, protocol, Part A results and checkpoints were preserved.

**What was fixed and verified.** The original Part B ran out of GPU memory before producing a checkpoint result. Its purported aggregate ViT gradient also included the separate CLS projector, and its description incorrectly equated current gradients divided by saved second moments with actual AdamW updates. The corrected [runner](part_b_v2.py) streams exact chain-rule vector–Jacobian products through **only** the ViT's 198 tensors / 5,383,104 parameters. Head computations preserve the complete BN cohorts: 512 CLS rows, 41,472 patch rows and 384 world-predictor rows. Private BN buffers reset to saved checkpoint values before each cohort. The target/input patch-MSE gradients add to the original undetached gradient, with the scalar objective counted once.

This was **CPU FP32 with reference Mamba**, an explicit numerical adaptation from historical GPU BF16 training. No GPU, optimizer step, weight update, world-model training or new evaluation collection was used. Tiny FP32/BF16 operator checks and actual-checkpoint head checks preceded production; they establish the decomposition, not bitwise CPU/GPU parity. Across all 32 production TRAIN cohorts, the maximum first-micro ViT gradient-addition relative error was **1.34e-6**; the metric counterpart was **1.76e-6**. Every recorded BN counter delta was `[1,1,1]`. The independent [integrity check](../../eda/backbone_mechanism_v2/integrity.json) passed 71 source/cache checks and all eight checkpoint initial/result/current hash comparisons. Original Part A files match the independent pre-fix review baseline. Failed private preflights remain in the run directory.

**Which gradients actually reached the backbone.** The old **97–99% patch-SIGReg** figure concerns the patch projector. It cannot be transferred to the ViT. Across the eight checkpoint means:

| Additive projection on the aggregate ViT gradient | Raw gradient | Saved-second-moment scaled |
|---|---:|---:|
| CLS prediction + CLS SIGReg | 47.9–73.6% | 51.0–72.3% |
| Patch SIGReg | 18.7–38.0% | 20.6–36.7% |

These are signed additive projections, not energy fractions, learning contributions or causal percentages. Individual loss paths can oppose one another. Backbone attribution contains substantial shared-CLS pressure, so the projector result did not explain the backbone effect.

**The registered scientific reading.** Positive means that an infinitesimal descent direction raises the metric. Signs must exceed the predeclared `1e-5 * ||metric gradient|| * ||direction||` numerical guard. This is a floating-point screen, not a statistical interval. The primary rule requires the **same term and metric at at least three identical checkpoint indices in both seeds**.

| Metric / term | Harmful checkpoints, s1 | s2 | Paired harmful indices |
|---|---:|---:|---|
| Transport A1 / patch SIGReg | 4/4 | 4/4 | 1k, 2k, 4k, 10k |
| Transport A1 / CLS SIGReg | 3/4 | 4/4 | 2k, 4k, 10k |
| Position-associated A3 / any term | — | — | None reaches 3/4 |
| Frozen static mob-reader MSE / any term | — | — | None reaches 3/4 |

Both CLS prediction and the patch-MSE **target path** point toward improved A1 at all eight checkpoints under saved scaling. Thus this assay does not implicate the undetached target path as a harmful transport pressure. It does not falsify other forms of co-adaptation.

The directional cosines below expose strength and cohort variability. They are normalized local derivatives, not predicted finite-step changes or performance losses.

| Seed / encoder checkpoint | CLS SIGReg A1 direction | Harmful cohorts / 4 | Patch SIGReg A1 direction | Harmful cohorts / 4 | Sum of all six A1 directions |
|---|---:|---:|---:|---:|---|
| s1 / 1k | −.0062 | 2 | +.0487 | 2 | Helpful |
| s1 / 2k | +.0228 | 2 | +.1019 | 3 | Harmful |
| s1 / 4k | +.0488 | 4 | +.1212 | 3 | Harmful |
| s1 / 10k | +.0410 | 3 | +.0473 | 3 | Helpful |
| s2 / 1k | +.0329 | 3 | +.1535 | 4 | Harmful |
| s2 / 2k | +.0628 | 4 | +.0750 | 4 | Harmful |
| s2 / 4k | +.0787 | 4 | +.1063 | 3 | Harmful |
| s2 / 10k | +.0383 | 3 | +.0935 | 3 | Helpful |

Patch SIGReg is harmful in **25/32 individual cohorts**, not all 32. Other loss terms compensate, and the six-term sum improves A1 at three checkpoints. Even that sum is a diagnostic direction, **not** the actual AdamW update: historical momentum, current moment updating, weight decay and globally coupled clipping were not reconstructed.

**Independent falsification checks.** A secondary, post hoc [saved-vector review](VECTOR_REVIEW.md) makes no additional model calls. Removing saved second-moment scaling causes **zero A1 sign changes for either SIGReg term** across all eight checkpoints. The transport result is therefore not created by that scaling. Reconstructed primary effects agree within **7.59e-11** after norm scaling, comfortably inside the unchanged guard.

The harmful patch-SIGReg transport effect spans the network. Its average signed group contributions, normalized within checkpoint by the sum of absolute group effects, are approximately **15% embeddings, 49% blocks 1–4, 23% blocks 5–8 and 13% blocks 9–12** after saved scaling. Final norm contributes negligibly. The embedding group combines patch, CLS and positional embeddings: it does **not** isolate positional embeddings. These are additive derivative decompositions, not proof that early layers caused D's failure.

The prespecified **mob-only transport** control also has harmful means for both SIGReg terms at all eight checkpoints. This supports relevance beyond terrain, but its support is small: **38 persistent mob cells, 28 moved pairs, 24 episodes**. The full-label, nonplayer position-variance control supplies no consistent harmful term. It therefore does not rescue an absolute-position/nuisance explanation from the mixed legacy A3 result.

**Limits that actively challenge a simple causal story.**

- Part A's actual final MoP-s1 A1 ratio is **.0802 versus Raw .0705**, a +.0097 difference with paired interval [.0049,.0144]. Both ratios are far below one. A1 compares aligned error with screen-copy error; either numerator or denominator can change it. It is not itself mob-motion accuracy.
- Part A A3 differs by +.0235 [.0228,.0257], but groups only tile/zombie/cow and includes the player. It measures position-associated variation, not pure positional encoding or nuisance.
- The fixed derivative panel has **99 moved pairs / 57 episodes and 280 static frames / 88 episodes**, not the nominal caps of 256 and 512. Its main transport mask has 5,128 cells and is mostly terrain. Its static reader has 63 zombie and 129 cow positives among 17,640 cells. That reader is fitted on FIT and held fixed only for differentiation; its MSE is in-panel accessibility, not information absence, held-out AP or decision performance.
- **Timing contradicts progressively worsening transport as a complete explanation:** MoP-s1 Part A A1 improves **.1317 → .0811 → .0653 from encoder 1k → 2k → 4k**, while prior semantic-readout performance deteriorates. MoP-s2's final transport ratio .0666 has no established deficit against Raw. Harmful local regularizer pressure can coexist with improvement over training.
- CLS SIGReg is also present in Raw's recipe. This MoP-only assay has no matched Raw-gradient control and cannot identify which pressure is unique to patch training. It also does not attribute Full's much larger Part A transport deficit.
- Eight correlated checkpoints from two encoder seeds and four fixed TRAIN cohorts are not eight independent replications of the downstream result. The sign rule is the registered consistency criterion, not a confidence interval over training histories. CPU FP32 results do not establish identical GPU BF16 signs.

**Implication for the wider WHITEBOARD objective.** R68 remains the stronger downstream evidence: final MoP-s1 backbone tokens make matched D persistence worse at 12k (−.152, interval [−.206,−.102]) and arrivals worse at 36k (−.079 [−.144,−.019]), with no established within-root consequence difference (−.032 [−.102,+.039]). Those downstream update counts are a different clock from the encoder checkpoints here; D used the frozen final encoder throughout.

| WHITEBOARD §8 capability | What this measurement contributes |
|---|---|
| Explicit, coherently sampled chance | Unmeasured; static retention or transport is not stochastic dynamics. |
| Discard nuisance | A concrete transport conflict; no isolated nuisance mechanism. |
| Remember history-resolvable state | Unmeasured; no memory/context intervention. |
| Persist epistemic content across imagined steps | Copy-geometry pressure is relevant, but no recursive rollout or persistence-of-samples test. |
| Faithful decisions at affordable cost | No new decision/actor result; R68's lack of consequence gain remains. |

The new finding is a **backbone-level regularization/transport conflict**, broader than the patch-only path. The earlier projector attribution did not establish it. It is sufficient to retain a narrow encoder-mechanism suspicion rather than claim the protocol's negative closure. It is insufficient to claim that SIGReg caused the 1k–4k degradation or D deficit, that predictive information was destroyed, or that changing a loss/normalizer would improve imagination. No model change follows from this measurement alone; the current matched downstream interpretation and Raw baseline remain warranted. No additional training was launched.

Reproducibility: [run manifest](../../eda/backbone_mechanism_v2/run_manifest.json), [complete results](../../eda/backbone_mechanism_v2/grad.json), [run log](../../eda/backbone_mechanism_v2/run.log), [panel support](../../eda/backbone_mechanism_v2/panel_metadata.json). Original evidence: [Part A](../../eda/backbone_mechanism_v1/repr.json), [WHITEBOARD §8/§22](../WHITEBOARD.md), [NOTEBOOK R68](../NOTEBOOK.md).
