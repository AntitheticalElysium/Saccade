# Frozen native-history probe findings

These assays show **no credible MoP advantage in future-mob prediction**. They do **not** show absence of predictive information. B1 fails its privileged control; B2 makes that control useful, but sparse action groups and a restrictive32-D projection limit conclusions about the encoders.

## Panel and controls

Exactly285 cached TRAINwindows/279episodes yield570 transitions;200 distinct native DEVepisodes yield400 transitions. All splits are episode-disjoint. Existing exact support-v2 layouts supply labels; selected TRAIN action vectors agree exactly with the Raw pool. TRAIN has276/327 next zombie/cow cells. DEV has122 zombie cells in57episodes and204 cow cells in89episodes. Current-empty arrivals:64 zombies/40episodes and117 cows/79episodes. Vacating:59/117 currently occupied zombie cells and116/203 cow cells. These are **screen-cell changes including camera motion**, not world-coordinate motion.

Both arms use the same real2-frame histories, previous/current actions, target frames, extra per-token LN and FP16 rounding. MoP is seed1@10k **backbone only**; its learned patch projector is absent. TRAIN MoP tokens and all Raw tokens were reused. Only800 MoP DEVframes were encoded, with encoder/backbone/CLS-projector in eval mode, no autograd or running-stat updates. Existing MoP cache provenance matches the current checkpoint SHA. [Stage/mode extraction](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/experiments/20261017_mechanistic_spatial_audit/native_probe_cpu.py:127), [transition alignment](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/experiments/20261017_mechanistic_spatial_audit/native_probe_cpu.py:176).

## Measured AP

| Reader | Zombie full | Cow full | Zombie arrival | Cow arrival |
|---|---:|---:|---:|---:|
| Exact screen copy | .2382 | .1874 | .00255 | .00468 |
| B1 Raw global action-conditioned | .0103 | .0124 | .00893 | .00662 |
| B1 MoP global action-conditioned | .0106 | .0129 | .00903 | .00646 |
| B1 exact-label history/action | .0592 | .0785 | .00959 | .02999 |
| B2 Raw local action-conditioned | .0151 | .0648 | .00400 | .02036 |
| B2 MoP local action-conditioned | .00992 | .0195 | .00343 | .00792 |
| B2 Raw local, no current action | .1870 | .1655 | .00393 | .00951 |
| B2 MoP local, no current action | .1243 | .0665 | .00425 | .00553 |
| B2 exact local-label history/action | .3994 | .3130 | .07419 | .13842 |

B1's global TRAIN-CV mean AP was.01095/.01069 Raw/MoP; both selected the largestλ=1. Its exact-label-history CV was only.0692, so its negative encoder comparison is inconclusive. The stronger local assay was fixed after recognizing this TRAIN failure; B1 DEV results had already been seen, which is explicitly recorded. No DEV hyperparameter search was performed.

B2 shares weights across screen positions: fixed orthonormal192→32 projection; own+four-cardinal neighbors×two frames; player-relative sign products;982 features including validity/previous action. Seventeen independent current-action heads use only14–92 TRAINframes/action (14–86episodes; fewer per CVfit). Its TRAIN-CV mean AP is.0327/.0152 Raw/MoP; omitting current-action head splitting improves this to.1470/.0951. The exact local-label control reaches.3422 CV and beats copy on DEV arrivals: zombie ΔAP+.0716 [.0304,.1638], cow+.1337 [.0838,.2111]. Thus the source panel contains learnable transition signal; feature-reader failure remains.

## Paired uncertainty and projection limit

MoP−Raw paired AP differences (500 DEVepisode bootstrap draws):

| Assay | Zombie full Δ [95% interval] | Zombie arrival Δ [95% interval] | Cow arrival Δ [95% interval] |
|---|---|---|---|
| B1 global/action | +.00029 [−.00104,.00199] | +.000095 [−.000800,.000804] | −.000163 [−.00203,.00086] |
| B2 local/action | −.00517 [−.02079,−.00016] | −.00057 [−.00626,.00161] | −.01244 [−.03837,−.00383] |
| B2 local/no current action | −.06266 [−.13520,−.00442] | +.00032 [−.00102,.00195] | −.00398 [−.01211,−.00106] |

The B2 projection restricts static access unequally. Real-next static AP through32 dimensions is Raw.400/.925 versus MoP.443/.519 (zombie/cow); through the full192 dimensions it is Raw.910/.994 versus MoP.906/.987. Current static32-D TRAIN-CV mean AP is.610/.396, and DEV current AP is Raw.406/.921 versus MoP.443/.528. Therefore the local MoP cow deficit cannot be isolated from this reader/projection restriction. The lower action-conditioned AP than the pooled reader is consistent with sparse action-specific feature fitting; it does not establish useless action information.

These are fixed-reader accessibility assays on previously examined DEVepisodes. No negative establishes complete information absence, and factual behavior-action labels do not establish counterfactual within-root action ranking or coherent stochastic dynamics. Intervals condition on the fitted reader/projection/panel; they do not represent retraining uncertainty.

## Verification and records

Code/IDs were frozen before each assay's fits. [B1 episode CV](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/experiments/20261017_mechanistic_spatial_audit/native_probe_cpu.py:224), [B2 fit-only centering and primal/dual ridge](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/experiments/20261017_mechanistic_spatial_audit/native_local_probe_cpu.py:50), [B2 episode-CV selection](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/experiments/20261017_mechanistic_spatial_audit/native_local_probe_cpu.py:85), [fixed projection/source freeze](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/experiments/20261017_mechanistic_spatial_audit/native_local_probe_cpu.py:119), [AP/bootstrap](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/experiments/20261017_mechanistic_spatial_audit/native_probe_cpu.py:266). Bootstrap AP agrees exactly with explicit episode replication; folds, geometry, projection orthonormality and code/source hashes pass. No GPU, world updates, simulator replay, active-file edits or further fits.

B1's first pass stopped at a routine static-ceiling81-token/63-label shape error before any DEV score was seen; the corrected map-only reader reused unchanged features. Failed code/IDs/log and original protocol remain preserved.

Machine-readable records: `artifacts/eda/mechanistic_spatial_audit_v1/native_result.json`, `native_local_result.json`, `native_local_supplementary_ci.json`, `native_verification.json`, `native_local_verification.json`; raw predictions, frozen IDs, logs and projection are alongside them. B2 declaration: [native_local_protocol.md](native_local_protocol.md).
