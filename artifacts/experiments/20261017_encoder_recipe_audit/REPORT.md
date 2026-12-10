# Does the encoder study test the original hypothesis?

2026-10-17. Independent read-only audit of WHITEBOARD §§18–21, training source, manifests, saved checkpoint metadata and historical curves. No GPU, model forward passes, reader fitting, training, simulator calls or active experiment edits.

```mermaid
flowchart LR
    R[Canonical Raw encoder: CLS joint 10k] --> P[Frozen Raw + new patch predictor: 10k]
    R --> D[Fresh D dynamics: 36k, T6]
    D --> L[Long D: +6k, T16]
    L --> C[Control D: +3k, T16]
    C --> I[IC: independently +3k]
    C --> PI[PI: independently +3k]
    N[Fresh MoP / Full encoder + patch predictor: jointly 10k] --> J[Stage 2 Spatial world]
    N --> F[Frozen final interface + fresh predictor: FD control]
```

**Answer:** Stage 2 tests particular joint-training pipelines against a frozen-Raw pipeline under a shared small predictor. It does not isolate whether patch-level encoder training improves a fixed, capable downstream dynamics learner. Historical D/IC/PI provide useful capability references, but their advantages cannot be attributed to the encoder: architecture, context, objective, sampling, exposure and training history differ substantially. The original encoder hypothesis remains open.

## Exact lineage and budgets

The operative Raw checkpoint is `lewm_m4_canonical/raw/joint/step-010000.pt`, not the September6 support-only pair. Canonical Raw and TC trained on the **same merged expert-v1 + support-v2 archive**, with 8,325 TRAIN episodes: 256 expert plus 8,069 support. Their embedded merged manifest hash matches the current sources. All 1,280,000 logged windows per arm were TRAIN; their complete ordered episode/start streams and final sampler RNG states match. There is **no canonical-Raw→new-campaign corpus-version mismatch** established here. The older support-only Raw/TC lineage is distinct. [Metadata/log audit](../../eda/encoder_recipe_audit_v1/original_joint_lineage_cpu.json)

| Model/stage | State and training | Updates × batch × next-frame targets/window |
|---|---|---:|
| Canonical Raw / TC encoder pretraining | Fresh ViT12/192, patch7; projected CLS → six-layer Mamba; four-frame windows | 10k ×128 ×3 = **3.84M CLS targets**, each |
| New MoP / Full joint | Fresh same encoder; same CLS path plus four-layer/192 patch transformer, K4; two-frame predictor context | 10k ×128 ×2 = **2.56M patch-frame targets**, plus CLS path |
| Matched Raw predictor | Frozen canonical Raw backbone-LN; same new patch transformer/K4 | Another 10k ×128 ×2 = **2.56M** |
| Scratch historical D | Frozen Raw81×192; fresh factorized spatial-attention/slot-Mamba dynamics; T6 | 36k ×40 ×5 = **7.20M** |
| D long-context continuation | Inherits scratch D; T16 | +6k ×40 ×15 = **3.60M** |
| Unconditioned control D used by current reference | Inherits long D; T16 | +3k ×16 ×15 = **0.72M** |
| Each IC or PI adaptation | Independently inherits that exact D parent; T16 | +3k ×16 ×15 = **0.72M** |

Thus the current D reference has **45k downstream updates /11.52M target occurrences**, beyond Raw's encoder pretraining. Each IC/PI branch has **48k inherited updates /12.24M occurrences**. The often-mentioned42k endpoint predates the additional3k control continuation. All145 D-parent tensors match its `paired_u0000` wrapper bitwise; the reference bypasses the wrapper's new completion module. Both adaptation seed sets share the same trained seed7 D ancestor. They are not independent scratch-world replications, and PI does not inherit trained IC. [Checkpoint chain](../../eda/encoder_recipe_audit_v1/historical_lineage.json)

These are repeated target presentations, not unique transitions, independent episodes, equal FLOPs or equal semantic-event exposure. Every patch-frame target contains81 tokens. All stages on this particular D/IC/PI lineage use **teacher-forced one-step losses**; long windows do not imply recursive training.

## Recipes that update counts conceal

**Raw/TC pretraining.** Uniform sampling over3,094,788 eligible consecutive four-frame TRAIN windows; B128. AdamW5e-5→5e-6,500 warmup, weight decay .001, clip1, bf16. Both predict uncentered, non-detached CLS targets with MSE. Raw regularizes projected CLS with .09 SIGReg; TC centers only the values passed to SIGReg over the four frames. Raw has no direct final-patch-output loss, but CLS gradients train its patch embeddings and attention. Calling the spatial backbone “untrained” is incorrect.

**MoP/Full.** Fresh initialization, not fine-tuning Raw@10k. Same corpus, four-frame sampler and nominal schedule. Patch loss is minimum-over-K MSE + .1 router CE, with patch SIGReg; targets are non-detached. Full additionally has photometric invariance and inverse dynamics. Its32 augmented windows join128 clean windows before BN, so even the algebraically unchanged CLS path sees a changed normalization population. The checkpointed joint predictor trains while its representation evolves. Spatial checkpoints lack canonical-style saved dataset/sampler contracts, so stream matching is source-supported rather than independently logged.

**Matched Raw predictor / FD.** These train on fixed eval-mode states with predictor-only clipping. Their predictor initialization matches each other, but not the joint predictor's. Raw uses backbone-LN; joint Spatial/FD deployed states use a learned nonlinear projector with BN. Consequently Stage 2 changes the exported feature stage as well as encoder training. The Raw-predictor has a separate10k encoder-pretraining phase; joint Spatial does not have an additional frozen-state fitting phase. Two Raw predictor seeds share one trained Raw encoder, whereas Spatial has two encoder seeds.

**Historical D/IC/PI.** D uses width256, six factorized spatial-attention/slot-Mamba blocks, not the new four-layer/192 transformer. Its point loss is **MSE + .1 MAE + .01 mean per-frame maximum squared element error** over all81 tokens. That maximum-error term is materially different from the new patch objective. AdamW uses1e-4 with1k warmup then constant LR, weight decay .01, clip1 and bf16 model/FP32 point loss; each continuation starts a fresh optimizer/warmup. D's0.711 escape reference uses eight observed frames and then up to15 recent frames, rescanned from zero carry; Stage 2 uses two. IC adds inferred-chance CE and a constrained transport operator; PI adds persistence, gate BCE and scroll CE. These improvements are not encoder comparisons. [Exact architecture, optimizer and sampler appendix](sampler_recipe.md)

## Sampling and event exposure are genuinely different

D's T6 fit samples a curated pool of22,528 main plus8,071 terminal-ending windows. Long training explicitly preserves a26.38% terminal branch and end-aligns those windows. The last3k control also restricts rows to replayable support-v2 segments; that is source/replay availability selection, not attack/outcome selection or label-conditioned gradients.

IC/PI instead sample uniformly from367,619 bright-first-frame L16 entries, covering6,109 of the long pool's7,755 episodes. Only81.77% of later frames meet the same brightness criterion. There is no additional terminal mixture. The windows overlap and can duplicate factual transitions.

A new metadata-only check quantifies actual terminal successors:

| Sampler | Windows containing a terminal successor | Terminal targets / all next-frame targets |
|---|---:|---:|
| JointSampler T4, new patch path | **0.261% expected** | **0.130%** |
| D T6 training pool | **26.632%** | **5.326%** |
| D T16 terminal mixture | **26.380% expected** | **1.759%** |
| IC/PI bright L16 ledger | **0.625%** | **0.0417%** |

The33.49% IC/PI terminal-row metadata share is not terminal-event frequency: only2,299 eligible windows include the terminal transition. These rates establish exposure differences; they neither measure zombie attacks nor prove terminal oversampling caused D's advantage. Exact comparable mob/attack exposures have not been established. [Calculation and limits](../../eda/encoder_recipe_audit_v1/terminal_exposure.json)

## Controlled conclusions versus confounded ones

**Controlled:** canonical Raw/TC differ in regularizer centering under matched initial identity and actual data stream. New MoP/Full/Raw-predictor share the new patch predictor architecture, nominal update schedule and source sampler, and corrected evaluations use common episode-held-out units. Their measured pipeline negatives remain valid at this recipe and budget.

**Not isolated:** encoder training versus joint adaptation; backbone versus projector; two-frame versus longer-history dynamics; min-K MSE versus D's loss; uniform versus terminal-enriched/bright sampling;10k versus45k downstream history; or independent full-training seed replication. Full is a bundled pretraining intervention, not a pure patch-loss ablation. D/PI superiority does not prove either that Raw is sufficient or that the new encoder is worse.

**What we learned about encoders:** patch-trained backbones retain static visual information; the learned deployed projector can reduce its accessibility and robustness. RGB/untrained controls show why static decoding does not establish predictive structure. Neither a strong static probe nor failure of the small Stage 2 learner resolves downstream predictive sufficiency. FD is a useful final-interface learnability test; even FB would answer the encoder comparison only for that particular two-frame learner, which currently lacks the intended capability on Raw.

## Cheapest rigorous next comparison — proposal only

Use a **two-arm, frozen-backbone encoder comparison**: canonical Raw-s1 versus MoP-s1, exported identically as LN(last-layer81 patch tokens). CPU reconstruction of the current seed1 encoder exactly matches Raw's recorded initial tensor digest; the new campaign did not separately save step0. This makes it the cleanest available contrast for the **patch-training recipe**: patch prediction, patch SIGReg and the coupled projector gradients. It does not isolate the predictive loss alone. Full can answer a separate *combined-recipe* question; substituting it alone would not isolate patch prediction. Projected-state comparisons remain interface diagnostics. [Initial-identity check](../../eda/encoder_recipe_audit_v1/initial_encoder_identity.json)

Train the **same existing D-class downstream model freshly in both arms**, with identical hashed initialization, native episode/start/action tape, target masks, optimizer, precision, clipping, context and update checkpoints. Match readout capacity, fitting budget and episode folds, and report each encoder's decoded-real ceiling. Do not warm-start only the candidate from a Raw-trained world. Cache only the matched TRAIN frame union for the new encoder and reuse compatible Raw features. Freeze weights **and buffers**. Choose one sampler in advance; reproducing the D terminal mixture is a reasonable positive-control recipe, but neither arm may receive selective bright/event filtering.

For the decision-relevant question, fix **T16/B16 for both arms** so the history can include six-step cooldown evidence. This is an existing architecture, not a proposed redesign. The budget below extrapolates from T6 curves and must be treated as a pilot, not guaranteed convergence:

| Stage | Historical basis / rule |
|---|---|
| **6k** | Mechanical/learning-progress check. Scratch D's old hit diagnostic was still weak here; no encoder-negative verdict. |
| **12k** | First substantive comparison. Exact scratch-D hit diagnostic rose2.1%→49.5% from6k→12k; approach-adjacency AUC .671→.764. |
| **Conditional18k** | Predeclare a common extension if progress/uncertainty warrants it; adjacency reached .842 at18k. No automatic42k commitment. |

The historical12k T6 run presents2.4M next-frame targets—close to Stage 2's2.56M. Thus “too few updates” alone is not an explanation. At fixed T16/B16,12k presents2.88M targets. IC/PI's +500–1500 motion gains are warm-start evidence, not a justification for a3k fresh-world budget. Longer L1 training and IC continuations also preserve important negatives. [Curves, provenance and limits](LEARNING_CURVES.md)

Use opened DEV for staging, not repeated selection on sealed evaluation. Require Raw to beat the relevant trivial baseline on **camera-aligned persistence, arrivals/vacating and within-root action consequences** before interpreting a candidate failure as an encoder result. Report absolute scores and differences, not census or token MSE alone. If Raw still fails the capability gate, report a downstream-recipe/budget limitation; do not condemn patch training or keep extending by default. Lock any confirmatory endpoint before using reserved evaluation, and replicate downstream seeds before a robust conditional claim. General encoder-training claims would additionally need another paired Raw pretraining seed.

This comparison tests whether changing encoder training helps a controlled downstream learner. Even a positive is a component result: the WHITEBOARD objective still requires coherent stochastic samples, recursive fidelity and improved choices. This audit launches no training.

Source-pinned evidence is in this directory and `artifacts/eda/encoder_recipe_audit_v1/`; `MANIFEST.json` records file identities and audit limits. WHITEBOARD, NOTEBOOK, checkpoints and Claude's experiments were left untouched.
