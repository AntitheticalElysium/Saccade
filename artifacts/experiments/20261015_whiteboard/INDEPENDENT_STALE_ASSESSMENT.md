# Independent validation of the stale-representation diagnosis

2026-10-16. Scope: R34–R38 and the later oracle reconstruction used to support them. CPU diagnostics only; no training, architecture changes, or edits to Claude's experiments, NOTEBOOK.md or WHITEBOARD.md.

**Verdict:** copying aged Raw features can degrade this frozen model's inputs, but the original claim that stale position/context uniquely causes the relational failure is not established. Transformation inference, a defective oracle reconstruction, and mixed rendering account for important parts of the measured gap. A representation investigation is justified; the necessity of replacing Raw tokens has not been demonstrated.

## What was checked

1. Inspected R34's reconstruction and R35–R38's inference boundaries.
2. Independently audited the later `recontext_stale.py` reconstruction against exact visible descriptors and a source-derived camera oracle: 240 seeded roots, 1,175 surviving futures, 17,625 transitions.
3. Ran six matched CPU inference conditions at age 14 on 176 selected windows, 70 simulator-seed episodes, both frozen PI u3000 models. Models, observations, actions and noise were identical between conditions. No simulator labels entered training.
4. Saved per-window outputs and calculated 2,000 paired episode-cluster bootstrap intervals. The analysis contract was saved before reading model outcomes. These are exploratory, selected-cohort intervals, not a new sealed confirmation.

The movement oracle uses action, sleep, prior adjacent terrain and mob occupancy, following the actual simulator update order. Absolute player positions are not stored. The map-matching camera differs from that rule on only two transitions, both in one ambiguous window; that entire window was excluded from model comparisons.

## Confounders found numerically

**R34's inferred transforms are not exact.** On the matched 176-window panel, its token-based camera estimator is wrong on **83/2,640 transitions (3.14%)**, affecting **30/176 windows (17.05%)**. There are 81 errors among 1,058 real scrolls. This is a new-cohort measurement, not an estimate of the error rate in R34's original training-window panel. Posterior mob assignments and edit masks remain another unvalidated part of R34's alleged content-preserving intervention.

**The later oracle reconstruction had a separate physical-content defect.** It transported the player sprite as background and did not reliably refresh the current player cell. At the final stale frame, **1,036/1,175 windows** contained wrong player-presence cells. There were also **625 one-step copied terrain mismatches**; **323/6,097 mob swaps** crossed terrain classes. The changed mask checked terrain before rather than after swapping the whole patch.

This player bug belongs to the historical oracle reconstruction, not automatically to R34/R38. Claude independently acknowledged and corrected it in **R41, commit 9cb3b87f**; that entry reports the actual PI posterior refreshes the vacated cell. R34/R38 used PI's inferred masks. Their residual inference errors require their own evidence.

**The original no-scroll split was not a rendering-only control.** The reconstructed span consumes transitions `14-m:14`, whereas its scroll classification uses `15-m:15`. It includes the target transition and omits one reconstructed transition. Even a correctly classified no-scroll span permits moving mobs, swaps and contextual changes.

## Corrected matched inference

The `semantic_fixed` condition refreshes every copied cell whose post-transport descriptor differs: terrain, all seven mob/arrow channels, player presence/facing/sleep, or HUD/inventory values. Provenance is tracked through all copies and swaps. It has **zero descriptor mismatches at every reconstructed frame**, while retaining **92.6%** of map cell-frames as copies. Thus the result is not obtained by making the input nearly fresh.

`pixel_identical` additionally requires byte-identical current local pixels for every copied token. `semantic_recontext` copies the semantic-corrected local patch embeddings and recomputes the encoder's upper layers at current positions, retaining old local rendering.

All 176 windows; entries are model seed 1 / seed 2:

| Input | Toward-player chance probability | Feature L2 error at real terrain edits |
|---|---:|---:|
| Fresh | 0.235 / 0.270 | 1.737 / 1.790 |
| Historical oracle construction | 0.175 / 0.203 | 4.134 / 3.474 |
| Player-descriptor correction only | 0.214 / 0.236 | 3.142 / 2.584 |
| All visible descriptors corrected | 0.223 / 0.244 | 3.139 / 2.573 |
| Copy only pixel-identical patches | 0.235 / 0.269 | 1.756 / 1.808 |
| Corrected content, upper encoder recomputed | 0.219 / 0.247 | 2.866 / 2.807 |

Toward-player probabilities cover 146 qualifying zombie observations in 128 windows / 52 episode clusters. They are the existing chance-head diagnostic, not observed movement or policy performance. Terrain-edit errors cover only 39 cells / 39 windows / 17 episodes. They measure latent feature fidelity, not directly successful physical consequences.

**Pursuit:** the historical construction's deficit is −0.060 [−0.099, −0.028] / −0.066 [−0.106, −0.033]. Correcting physical descriptors reduces it to **−0.012 [−0.043, +0.010] / −0.025 [−0.061, +0.002]**. Neither remaining interval excludes zero; neither proves equivalence. Window-weighted analyses agree in direction and uncertainty.

The primary analysis excludes target-step scrolling, removing output-camera alignment as an immediate confound: 128 windows, 99 zombie observations, 40 zombie-bearing episode clusters. Original deficit: −0.0166 / −0.0196, both intervals below zero. After descriptor correction: **+0.0022 [−0.0057, +0.0110] / −0.0051 [−0.0172, +0.0071]**.

**Feature prediction:** a corrected-copy penalty remains: **+1.40 [+0.24, +2.97] / +0.78 [+0.26, +1.33]**. These inputs deliberately retain old lighting/night/sleep appearance, so this residual does not isolate positional age. Recomputing the upper encoder is inconsistent across seeds and does not resolve the residual.

The pixel-identical control reduces the feature penalty to **+0.019 [−0.015, +0.073] / +0.018 [−0.007, +0.057]**. However, it copies only **16.7%** of map cell-frames, and only **11/165 current zombie feature vectors differ from fresh**. It cannot establish that positional staleness is harmless to moving-mob reasoning generally. Its strong claim is bounded: no large effect in this exact-pixel subset. Claude's later R42 pixel-exact class also contains no zombies.

Health gate AUC is descriptive only: 21 selected positive windows. Fresh 0.970/0.973; semantic-corrected 0.961/0.962; pixel-identical 0.970/0.973. This is not evidence about an actor, cooldown tracking, or damage magnitudes.

## What survives R34–R38

- **Established:** the frozen model is sensitive to how copied and freshly encoded observations are combined. Literal whole-patch swaps can transport the wrong background. One additive position-offset correction and one 1,000-update stale-augmentation recipe did not repair the measured procedures.
- **Supported narrowly:** mixed old/current appearance degrades feature prediction even after visible physical content is corrected. The independent results agree with the direction of Claude's corrected R42, replacing the larger historical R39/R40 numbers.
- **Not established:** stale position is the main source of lost relational reasoning; copying always loses physical content; fresh-input competence proves correct temporal identity/cooldown memory; or the failed augmentation rules out learning a compatible contextual representation.
- **Not established:** the measured feature-error penalty causes the original H16 decision deficit. These tests are one-step readouts of reconstructed real histories, not controlled interventions on complete recursively imagined trajectories.

R35's strong fresh-input health AUC establishes conditional predictive competence. Without a history ablation or timer/identity substitution, it does not prove the temporal mechanism. R38 used inferred reconstructions, so it cannot be read as a clean impossibility result about age invariance; the specific ghost-player bug above nevertheless should not be assigned to it.

## Alternative explanations and decision

The best-supported issue is **compatibility between persistent features, regenerated features and the frozen downstream computation**. The test mixes old local appearance with fresh replacements; an internally consistent imagined frame at a common appearance state is a different intervention. It remains possible to improve compatibility through learning or coordinated feature updates without replacing the encoder.

Lighting is partly a deterministic clock; nighttime static adds genuine nuisance randomness. Failed previous-delta, linear or MLP predictors do not prove the entire rendering signal is unpredictable from arbitrary sufficient history. Also, a nonzero Raw-token distance is not by itself a physical-state error.

**Exploring a new representation is reasonable, but these results do not select one or prove it necessary.** The original stale-position headline should be narrowed. The measured evidence supports investigating appearance/content compatibility and transformation correctness, while preserving the distinction between feature fidelity, physical dynamics and actual decision value.

## Evidence and source closure

- `independent_stale_transform_audit.py` and `artifacts/eda/whiteboard/independent_stale_transform_audit.json`: data-only physical-content audit.
- `independent_stale_oracle_cpu.py`: six-arm CPU inference, 2,112 saved per-window/arm/model rows; inference took 973.5 seconds after input preparation.
- `independent_stale_review_analysis.py` and `artifacts/eda/whiteboard/independent_stale_review_summary.json`: complete paired statistics and provenance counts.
- `artifacts/eda/whiteboard/independent_stale_oracle_cpu_contract.json` and `independent_stale_review_contract.json`: run and analysis designs.
- `independent_stale_pixel_coverage.json`, `independent_stale_inferred_camera.json`, `independent_stale_oracle_integrity.json`: diagnostic coverage, inferred-camera error and checkpoint/source identities.

The run imported `recontext_stale.py` at **f02d1f8d**, SHA256 `e611c894626b9bd63a1ace0f65a2dd8e48c070ff1c6e51c7e40b7c2980bc3048`. Claude changed that dependency afterward in R41. The exact historical source was recovered from git and saved as `artifacts/eda/whiteboard/independent_stale_pinned_recontext_stale.py`; its hash matches the pre-inference contract. The runner's source guard correctly rejects the changed dependency rather than silently continuing under a new construction. Reproduction must use the recorded dependency, or explicitly register a new version. The complete input cache is retained locally; its hash is in the statistics JSON.
