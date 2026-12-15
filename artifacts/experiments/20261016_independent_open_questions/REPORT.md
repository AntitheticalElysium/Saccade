# Independent audit: projector accessibility and sleep consequence coverage

2026-10-16. Grounding: WHITEBOARD §§16–19 and NOTEBOOK R56–R61. Frozen existing checkpoints and already opened data only; CPU only. No simulator collection, model optimization, checkpoint changes, registered-protocol changes or sealed-set access. All new outputs are isolated here and in `artifacts/eda/independent_open_questions_v1/`.

```mermaid
flowchart LR
    B[Backbone: strong static mob decoding] --> P[Learned nonlinear projector]
    P --> L[Linear reader: degraded]
    P --> N[Fixed nonlinear reader: substantial recovery]
    P --> W[World predictor: incoherent locations and weak decisions]
    F[TRAIN: observed already-sleeping damage] --> C[Entering-sleep counterfactual coverage unestablished]
    C -. causal contribution untested .-> W
    D[Existing DEV forks: delayed sleep hazard verified] --> C
```

**Finding:** substantial mob information remains accessible in the deployed state. The current evidence establishes degraded linear accessibility and appearance robustness, not general irreversible erasure. Separately, the “384 ready-zombie transitions” argument does not establish coverage of choosing SLEEP versus an alternative. Existing multi-step forks already demonstrate the delayed consequence, so collecting another evaluation panel is unnecessary.

## Projector: one new, fixed separating probe

R59's normalization conclusion survives: pooled TRAIN recalibration changes zombie AP only .487→.498; the saved moments closely match TRAIN. Evaluation-batch moments apply a different, sequence-dependent function and are not a legitimate TRAIN-only repair. Post-GELU hidden-state AP .995, same-width PCA .873 and deployed-state .509 localize a linear-readout problem to nonlinear warping followed by the learned compression. They do not prove information-theoretic loss. These completed experiments were not repeated. [Prior audit](../20261016_spatial_bn_audit/BN_AUDIT.md)

The old negative MLP is inconclusive: its inner training had only 39 zombie-positive cells across 16 episodes; validation had 13 across six. Its validation AP .325 already trailed ridge .530, and TEST .230 trailed .509. It failed to recover a known available linear readout and had no same-reader backbone positive control. Its split and FIT-only standardization were sound; this is a weak negative control, not a leakage defect.

I predeclared one distance-weighted **5NN** probe, FIT-only covariance whitening, with no optimizer or hyperparameter search. It reused the R59 cache: **600 FIT frames/71 episodes; 565 TEST frames/40 disjoint episodes**, all 37,800 FIT and 35,595 TEST map cells. FIT contains 106 zombie positives; TEST 158 across 27 episodes. The two inputs are the same 192-dimensional backbone-LN and original saved-BN deployed state; both use the prior FP16 round-trip. Labels and episode boundaries are unchanged. [Protocol](PROTOCOL.md), [implementation](knn_cpu.py), [results](../../eda/independent_open_questions_v1/knn.json)

| Episode-held-out AP | Backbone 5NN | Deployed 5NN | Existing deployed ridge | Shuffled-label deployed 5NN |
|---|---:|---:|---:|---:|
| Zombie | .905 | **.766** | .487 | .00450 |
| Cow | .958 | .865 | .875 | .00842 |

Zombie TEST prevalence is .00444. The shuffled control is at prevalence, supporting that the positive result reflects accessible label information. However, the paired 500-draw episode interval for **5NN minus ridge** zombie AP is **[-.021,+.471]**: do not claim established population-wide reader superiority. Zombie AUC is lower with 5NN (.883 versus ridge .982), so this is not recovery on every criterion. Backbone-minus-deployed 5NN AP has interval **[+.058,+.250]**, leaving a clear operational gap on this panel. [Matched comparison](../../eda/independent_open_questions_v1/knn_comparison.json)

This rejects a blanket “the final state contains no useful mob information” interpretation. It does not establish complete retention, invertibility, predictive sufficiency or useful imagination. The sleep subset has only **two zombie cells in one TEST episode**; deployed 5NN retrieves neither. It supplies no robust sleep rescue. R61's larger sleeping-frame linear-probe failure remains relevant, with the reader qualification retained. No BN→LN recommendation follows: global BN staleness is not the established bottleneck, and changing normalization does not test the learned compression separately.

## Sleep: count states, actions and outcomes separately

The historical mask uses learned sleep, mob and health readers; “ready” means no reader-observed health drop for six frames, with missing history initialized to99. It also excludes fatal successors. [Selection code](../20261015_whiteboard/sleep_cooldown.py)

| Audit of the reported 384 pool occurrences | Result |
|---|---:|
| Unique source episode-times | **350** |
| Independent TRAIN episodes | **332** |
| Replayed adjacent-zombie occupancy + renderer sleep signature | 350/350 |
| Displayed next-frame health falls | **331/350** |
| Exactly seven displayed health lost | 312/350 |
| Exact simulator zombie cooldown available | **0/350** |
| Exact matching TRAIN all-action fork roots | **1** |

The renderer signature is an independent pixel check, not an exact simulator sleep flag. Of the 350 unique states, 152 have no earlier displayed health drop anywhere in their available episode prefix; 20 actually have a drop within the preceding 0–5 frames, and 11 fall outside full-prefix pixel-derived sleep-age1–5 after resolving window censoring. Thus the selection is useful observational evidence of sleeping damage, not verified hidden readiness. [Counts and lineage](../../eda/independent_open_questions_v1/sleep_coverage.json)

These states are **already asleep**. Only five recorded actions are SLEEP; the simulator overrides every requested action to NOOP while asleep. At the single exact matching TRAIN fork, all 17 actions lose seven health. Action variation here is not treatment variation. Moreover, each trained PI seed actually saw only **137 distinct selected episode-times** through its main target sampler, with 240/242 repeated exposures. Reproducing the sampler matches both saved final RNG states bit for bit. These are PI exposures, not R56 encoder exposures. [Sampler verification](../../eda/independent_open_questions_v1/sleep_pi_sampler_verification.json)

The broader pool does contain **2,037 unique awake→sleep onsets near adjacent zombies in 2,010 TRAIN episodes**, including 137 with fatal successors. But only **24** have an exact matching TRAIN all-action fork. SLEEP and NOOP have identical immediate health at all24; nine have a move that avoids two damage. This is expected: mobs update **before** the action starts sleep. One-step comparisons miss the later vulnerability. [Onset audit](../../eda/independent_open_questions_v1/sleep_onset_coverage.json), [simulator order](../../../.venv/lib/python3.12/site-packages/craftax/craftax_classic/game_logic.py)

**New existing-data finding:** already opened DEV forks supply the missing multi-step action comparison. Among DV16's selected200 roots, 111 roots/84 episodes are awake, adjacent to a zombie and energy<9. They have 32 shared-key first-action forks and common recorded continuations:

| Death probability | SLEEP | NOOP |
|---|---:|---:|
| H1 | .099 | .108 |
| H8 | **.897** | **.281** |
| H16 | **.983** | **.571** |

SLEEP is worse at H16 on85/111 roots. With all-NOOP continuation the H16 difference remains .991 versus .694. The broader opened DEV condition contains1,790 roots/309 episodes. These selected-root simulator effects establish a delayed consequence under the stored continuations, not population risk or the causal effect of TRAIN coverage. DEV lacks exact cooldown. Diagnosis has19 exact-ready, awake-adjacent, energy<9 roots, but no paired alternative-action H16 futures there. No DEV labels were used for fitting in this independent audit; the historical sleep reader itself was fitted using400 DEV roots. [Fork audit and per-root records](../../eda/independent_open_questions_v1/sleep_counterfactual_dev.json)

## Defects, interpretation and the five questions

**Confirmed small implementation defect:** historical `sleep_cooldown.py:101` overstates DEV “frames since last drop” by one; TRAIN counts are unaffected. Its prediction pass scores300 occurrences/285 unique states/272 episodes, despite the docstring promising all384. These do not invalidate corrected Stage2. The larger issue is interpretation: the384 proxy count cannot establish exact readiness, counterfactual coverage or hidden-cooldown identification. No new checkpoint/BN-loading defect was found.

**Stage2 interpretation:** preserve R60's registered **mixed** two-seed verdict: seed1 has no primary gain; seed2's escape gain fails both guards. Neither arm establishes a coherent, decision-useful world. The new accessibility result narrows “lost information” to a reader-dependent claim. The coverage audit removes evidence previously used to dismiss action-consequence coverage, but does not prove that coverage caused the prediction failure. Strong static backbone decoding is not predictive sufficiency; the shared Raw/Spatial decision floor cannot be explained solely by the Spatial projector. R60's localization is still an operational result under its fixed reader.

| WHITEBOARD §9 question | What this audit changes |
|---|---|
| 1. Separate nuisance/history/chance/epistemic content without labels | Appearance-sensitive reading and unobserved cooldown remain entangled; no structural separation established. |
| 2. Compact chance: sufficiency and granularity | Nothing here establishes generality or coherent samples. Correct counts alone do not establish correct locations. |
| 3. Reconstruction-free retention of rare, fast content | Substantial projected-state information is recoverable nonlinearly; robust sleep access and predictive retention remain unresolved. |
| 4. Memory addressing during imagination | Untested here. The two-frame predictor and static probes cannot adjudicate persistent memory versus an adequate evolving belief. |
| 5. Decision cost without many rollouts | Existing forks establish a delayed, action-dependent target. Its cheap readout remains a separate question from generating coherent trajectories. |

## One discriminating follow-up, not run

One bounded **TRAIN-only H8 counterfactual-coverage intervention**: keep an existing belief frozen and fit the same action-conditioned consequence-head architecture separately from identical initialization in each arm; compare factual-only supervision with matched SLEEP/NOOP fork labels at the same TRAIN roots. Match updates and target-count budget; use common continuation actions/environment keys and stratify exact root cooldown. Predeclare episode separation and score SLEEP-minus-NOOP risk on the already opened DEV subgroup, explicitly as exploratory evaluation. Never use its labels for fitting or normalization, and do not alter registered Stage2 metrics. A gain would establish that delayed action coverage helps this readout on frozen features, not that the world has become coherent. A negative would leave head adequacy and representation/history unresolved. No world-model training, BN replacement or new evaluation collection is proposed.

## Reproduction and preservation

New model-related computation was a single fixed CPU 5NN diagnostic (25 seconds, four threads) and bootstrap comparisons with existing saved scores. Sleep work joins existing labels, pixels, metadata, forks and sampler states; no new simulator or model rollouts. Run scripts with `CUDA_VISIBLE_DEVICES='' EVAL_DEVICE=cpu` and bounded OMP/MKL threads. Evidence hashes and checkpoint/cache integrity checks are recorded in `MANIFEST.json`. WHITEBOARD, NOTEBOOK, active experiment code, checkpoints and registered evaluation outputs were left untouched.
