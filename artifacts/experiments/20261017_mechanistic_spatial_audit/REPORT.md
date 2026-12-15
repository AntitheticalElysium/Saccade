# Independent mechanistic audit — 2026-10-17

```mermaid
flowchart LR
    D["Native TRAIN events\nstable exposure through 1k–4k"] --> O["Joint patch objective\nmin-K MSE + router + SIGReg"]
    O --> P["Projector gradient\nmostly marginal SIGReg pressure"]
    O --> H["Four active heads\nno global head collapse"]
    F["Frozen Raw / MoP backbone\nreal two-frame histories"] --> R["Matched CPU readers\nno supported MoP advantage"]
    R --> U["Predictive accessibility unresolved\nreader capacity + sparse action coverage"]
    P --> Q["Cause of 1k–4k decline\nnot identified by correlation"]
    H --> Q
```

**The clearest new results rule out a changing event stream and global head starvation as explanations of the 1k–4k decline.** They also show that marginal Gaussian regularization dominates the local patch-projector gradient. That is a measured optimization pressure, not a demonstrated cause of semantic degradation. The direct predictive probes provide no credible MoP advantage, but their controls prevent interpreting their negatives as information absence.

No GPU, simulator replay, encoder/world optimization, checkpoint changes, active-file edits or sealed evaluation access. Only fixed diagnostic ridge fits and private-copy autograd were run. Existing notebook measurements were inventoried first. The original declaration is [PROTOCOL.md](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/experiments/20261017_mechanistic_spatial_audit/PROTOCOL.md); the one local-reader extension and its post hoc status are preserved separately. NOTEBOOK and WHITEBOARD were not edited.

## What the objective actually rewards

Source [spatial_encoder.py:168](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/experiments/20261016_spatial_encoder/spatial_encoder.py:168):

`CLS prediction + .09 CLS SIGReg + mean_patch min_head MSE + .1 router CE + .0225 patch SIGReg`.

Both input and target patch representations receive gradients. The four heads compete separately at each screen cell; the router learns the winning index, which is not a labelled simulator outcome. There is no explicit reward for preserving mob identity/count, coherent joint samples, attacks, health changes or action ranking. Full adds augmented-view patch agreement and action classification; its BN cohort includes 128 clean plus 32 augmented windows. Those additions are confirmed from source/logs, but **the new autograd assay is MoP seed 1 only** and does not attribute Full's failure.

The assay uses one unchanged, unselected B128×T4 TRAIN cohort at 1k/2k/4k/10k. Private train-mode BN sees all 41,472 patch rows in one call. Predictor microbatches retain global loss denominators. Source classes and checkpoint identities are pinned; no ViT backward is needed. Gradient-path addition checks pass within 5.1e-7 relative error.

| Local assay | 1k | 2k | 4k | 10k |
|---|---:|---:|---:|---:|
| Patch min-K MSE | .0719 | .0456 | .0313 | .0214 |
| Weighted patch SIGReg loss | .2343 | .1855 | .1508 | .1246 |
| SIGReg additive projection onto total patch-projector gradient | 97.29% | 98.14% | 98.04% | 99.09% |
| Winner entropy / log(4) | .835 | .867 | .865 | .864 |
| Router agrees with actual winner | 91.3% | 91.1% | 91.4% | 92.5% |

The gradient number is `dot(g_term,g_total)/||g_total||²`, so the four term projections sum to one. It is **not** a norm ratio, fraction of AdamW's historical update, or shared-ViT/CLS gradient allocation. Clipping and auxiliary-loss competition remain distinct. Dominance is not an output-bias artifact: 95.5%/96.8% of SIGReg's squared projector-gradient norm at 1k/4k lies in the final **weight** matrix; its norm there is 5.35×/6.35× the combined patch-MSE gradient. It was already dominant at 1k, so this alone does not explain the later onset. A second independent direction draw, holding patch picks fixed, gives 97.21%/97.95% at 1k/4k. The two SIGReg gradient directions have cosine .457/.585: dominance survives, but its exact direction is noisy. Both draws use the same cohort; no between-cohort uncertainty is estimated. The historical CLS path is also substantial, so these numbers cannot be promoted to an encoder-update percentage. [Grouped gradients and sensitivity](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/eda/mechanistic_spatial_audit_v1/objective_followup.json).

All heads remain active: at 1k winners are [4089,11318,3703,1626]; at 4k [4518,10482,4082,1654]. Almost every HUD cell uses head 1 throughout. This rejects global one-head collapse on this cohort; it does **not** establish that the heads represent correct stochastic mob outcomes. Input-versus-target MSE projector-gradient cosine changes from −.021 to −.132, a modest local opposition, not evidence that target co-adaptation caused erasure.

**Events:** exact layouts cover only 36 complete windows / 72 scored transitions. Among those known ordinary-map cells, mob-related cells are 2.85% of cells but approximately 5.91%/5.85% of MSE at 1k/4k. Their per-cell error falls .1286→.0490. Thus mobs do not become negligible *per cell* in this sample, and lower latent error coexists with worse previously measured semantic readability. That does not prove the remaining dimensions encode useful dynamics.

Four sleep-colour-signature onsets in four episodes are only 1.56% of scored frame/cell positions yet account for 17.34%→22.41% of patch MSE at 1k→4k. This is a strong event-specific allocation skew on this cohort; sleep changes appearance and state simultaneously, so it is not an identified nuisance-only component. The two scored negative-health outcomes provide insufficient independent support for an attack-gradient claim. The saved health-event mask covers all HUD cells, not specifically the health icon. Exact attack readiness and successful DO/attack execution are unavailable. [Per-checkpoint records](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/eda/mechanistic_spatial_audit_v1/objective_4000.json).

## Actual exposure versus historical D

Metadata-only reconstruction reads native actions, rewards and termination for all 8,325 TRAIN episodes, without touching archive images. Health changes use the previously validated reward decomposition. Joint seed 1 reproduces canonical Raw's first batch and final sampler RNG; historical D6 and D16 reproduce their saved final RNG states. MoP/Full omit sampler state, so their exposure streams are source-reconstructed rather than independently checkpoint-certified.

Across seed-1 intervals 0–1k / 1–2k / 2–4k, ordinary health-drop rates are **1.491% / 1.515% / 1.474%**; requested SLEEP rates **2.610% / 2.623% / 2.615%**. Conditional current-zombie prevalence on exact-label-covered transitions is **43.37% / 43.31% / 43.29%**. Seed 2 is similarly stable. This gives no support to a late loss of event exposure as the cause of the trajectory.

| Stream | Scored targets | Nonterminal health-drop presentations | Rate |
|---|---:|---:|---:|
| Joint 10k, seed 1 | 2.56M | 38,197 | 1.492% |
| Historical D6 at 6k | 1.20M | 19,905 | 1.659% |
| Historical D6 at 12k | 2.40M | 39,740 | 1.656% |
| Historical D6 at 36k | 7.20M | 119,365 | 1.658% |
| Historical D16 continuation, +6k | 3.60M | 100,148 | 2.782% |

D6's **gross** health-drop rate is 6.98%, versus Joint's 1.62%, but most of that excess is terminal deaths. Treating the ratio as attack exposure would be wrong. D6 already learns its consequence diagnostic at 6k with fewer ordinary damage presentations than Joint10k. Simple event counts therefore do not explain the performance gap. D6 repeatedly samples roughly 150k distinct transitions, versus Joint10k's 1.74M: repetition, history length, objectives and conditional state-action coverage remain confounded.

On 58,732 exact native transition pairs with positive probability under all three samplers, weighted nonterminal-drop rates are Joint 2.376%, D6 2.214%, D16 2.400%. These selected-support rates are not corpus estimates. Exact mobs cover only 30.3% of Joint target presentations; saved learned sleep labels cover about 35%. Requested DO5/SLEEP6 are not confirmed attacks/sleep initiation, and health loss is not uniquely zombie damage. [Exposure records](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/eda/mechanistic_spatial_audit_v1/exposure_joint.json), [D reconstruction](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/eda/mechanistic_spatial_audit_v1/exposure_historical_D.json).

## Do MoP histories expose better predictive information?

Both encoders are frozen at 10k. Inputs are real two-frame histories of **backbone tokens, extra per-token LayerNorm, FP16 rounding**; the learned patch projector is absent. Training normalization/centering and regularization selection use TRAIN episodes only. All DEV episodes are held out; no diagnostic BN adaptation occurs.

**Native future mobs:** 285 TRAIN windows / 279 episodes and 200 native DEV episodes, with exact occupancy labels and matched actions. The first whole-frame linear/bilinear ridge fails even its privileged label-history control; that negative cannot diagnose the encoder. The declared local control shares weights over cells and learns future arrivals from exact label histories: zombie AP .074 versus copy .00255; cow .138 versus .00468. Its action-conditioned feature readers remain weak, with no supported MoP advantage. However, each action has only 14–92 TRAIN frames, and the fixed 192→32 projection restricts static decoding unequally—particularly MoP cows. Therefore neither this deficit nor the first failed probe establishes absent predictive information. Full-dimensional real-next static AP remains Raw .910/.994 and MoP .906/.987. [All controls, intervals and negative evidence](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/experiments/20261017_mechanistic_spatial_audit/PROBE_FINDINGS.md).

**Within-root consequences:** fit a root-centred, action-specific linear ridge to all 17 paired H1 health losses using 512 native TRAIN fork roots / 497 episodes; report on 200 historical DEV roots / 139 episodes. Unlike an additive action prior, this reader can express state-dependent action rankings. Only 31 TRAIN roots offer both damaging and safe actions; the damaging-choice DEV collector offers 196. This severe coverage/collector mismatch is explicit.

| Paired H1 reader | Mean within-root AUC | Mean selected-action health regret |
|---|---:|---:|
| TRAIN action prior | .538 | .725 |
| Raw histories | .536 | .655 |
| MoP histories | .548 | .680 |

MoP−Raw AUC difference is +.011, episode-bootstrap 95% interval **[−.058,+.076]**; neither arm beats the action prior with resolved uncertainty. TRAIN episode-CV AUCs are also near .5. This is a negative for the fixed lightweight readout, not an encoder equivalence result. Two frames can omit attack phase, and one paired random key does not identify outcome probabilities. Native TRAIN and legacy BC DEV are different collectors; health loss includes fatal outcomes, unlike survivor-conditioned attack metrics. Exact native renderer templates validate all successor health labels and all 200 DEV root-health alignments. [Paired results](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/eda/mechanistic_spatial_audit_v1/paired_results.json).

## Scientific conclusions

- **Established:** event exposure is stable; global head collapse is absent on the fixed cohort; weighted SIGReg dominates the measured projector gradient; sleep onset receives disproportionate MSE; ordinary damage counts are much less different from D than gross damage counts suggest.
- **Narrow explanations contradicted:** the decline is caused by a disappearing event stream; all four heads starve into one; a fourfold ordinary-attack-exposure explanation based on gross damage rates. The last explanation also incorrectly equates health drops with attacks.
- **Unresolved:** which gradient pressure changes decision-relevant geometry, whether target adaptation is causal, whether Full shares the same gradient anatomy, and whether a capacity-adequate controlled reader can exploit MoP-specific predictive information. The current probe negatives do not close those questions.

No new production implementation defect is established. The existing FD result already shows that ongoing joint adaptation is unnecessary for the final-interface failure; the present gradients do not reverse that finding or identify its historical cause. The new probes are exploratory, seed-1, fixed-reader tests; their intervals condition on the selected data and reader, rather than encoder-training variability.

Relative to WHITEBOARD's five open questions: this adds evidence on **separating nuisance from consequence** and **reconstruction-free retention**, but neither solves them; head utilization does not validate a **general chance variable**; **memory addressing** and **decision sampling cost** were not tested. No measurement here demonstrates coherent stochastic dynamics or improved decisions. The completed joint Stage 2 results remain negative on those capabilities, while claims about the cause of the 1k–4k decline remain open. This report does not judge the running Stage B outcome. No architectural fix is recommended from these data.
