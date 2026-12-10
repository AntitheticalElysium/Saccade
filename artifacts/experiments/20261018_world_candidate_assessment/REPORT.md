# Existing spatial worlds: what merits actor training?

2026-10-18. Independent assessment of existing checkpoints. BC means policy initialization and the real-environment baseline for an imagination-trained actor.

```mermaid
flowchart TD
    G[Goal: reconstruction-free imagination that improves real decisions on 6 GB]
    G --> W[Frozen Raw spatial states + existing D / IC / PI worlds]
    W --> S[Measured: IC and PI improve mob-location forecasts over D]
    S --> E[PI_ENTER gives the strongest spatial forecast score]
    W --> C[Measured: self-fed health forecasts remain weak]
    W --> T[Temporal sample coupling has no demonstrated score advantage]
    C --> A[Fit agent readout, BC, reward and continuation on TRAIN]
    E --> A
    T --> A
    A --> P[Bounded frozen-world actor pilot: D versus PI_ENTER]
    P --> R[Decisive outcome: actor minus its own BC in real complete episodes]
```

**Recommendation: take PI_ENTER forward as the scene candidate and D as the consequence/control baseline for a bounded actor pilot.** These worlds have enough measured capability to warrant that experiment. They have not established decision-useful coherent imagination. Further generic encoder work, longer world training and memory changes are not the immediate next experiment. No actor, head, world or encoder training was launched in this assessment.

## What was measured, and what is controlled

Reused the existing eight recursive trajectories per stochastic model and one deterministic D trajectory on 200 distinct, already-open support-v2 world-DEV episodes. Context is 15 frames, horizon 16, with identical recorded action tapes. Targets are existing simulator labels; the saved readers and thresholds are unchanged. New CPU analyses score decoded mob-location **distributions**, health, events and a temporal falsification. A separate GPU comparison runs real-history and recursive predictions together on all five core worlds, with identical noise/action tapes and exact depth-1 equality. [Declared protocol](PROTOCOL.md), [runtime amendment](MATCHED_EXECUTION_AMENDMENT.md).

This is a comparison of practical existing candidates, **not an isolated architecture intervention or an equal-inference-cost actor comparison**. D has 45k inherited downstream updates; IC and PI each independently add 3k to the same seed7 D parent. Their continuation data/samplers/objectives differ from original D. PI_ENTER additionally uses its existing 1,500-update content head and 4,096-code bank. Its rule samples only never-seen entering cells; it is not plain PI, a remembered off-screen simulator, or a newly trained world. The two adaptation seeds share their scratch ancestor. [Verified lineage](../../eda/encoder_recipe_audit_v1/historical_lineage.json), [ENTER implementation](../20261015_whiteboard/pi_canvas.py), [head recipe](../20261015_whiteboard/pi_innov_train.py).

The action tapes were collected by a policy reacting to actual observations. These bounded factual forecasts do not establish intervention-calibrated action consequences. Episode bootstrap intervals condition on the available checkpoints and eight saved samples; they do not quantify independent scratch-training replication. All results here are exploratory, with no newly tuned thresholds or confirmatory pass rule.

## Spatial improvement is real within these measurements

Joint H16 normalized Euclidean energy score on three mob types in all 62 non-player map cells; lower is better. The off-diagonal ensemble estimator evaluates each model's forecast distribution, with zero spread for deterministic D.

| World | Real-fit reader, all 200 | Separate bank reader, all 200 | Real-fit reader's existing TEST 50 |
|---|---:|---:|---:|
| D | .07039 | .08423 | .06562 |
| IC s1 / s2 | .05948 / .05939 | .06483 / .06612 | .05672 / .05748 |
| PI s1 / s2 | .05623 / .05647 | .06492 / .06542 | .05429 / .05413 |
| PI_ENTER s1 / s2 | **.05235 / .05271** | **.05503 / .05556** | **.04968 / .04861** |

Exact empty-map and repeated-root-map controls score .06549 and .08359. This exposes why counting retained mobs alone is inadequate: a sparse empty forecast can beat D on this observable, whereas PI_ENTER improves substantially over both controls. The proper score rewards the predicted locations and uncertainty, although it does not by itself certify physical object trajectories.

PI_ENTER minus plain PI is −.00389 [−.00508, −.00277] and −.00376 [−.00482, −.00271] under the real-fit reader; both bank-reader contrasts also improve. On the existing reader-TEST 50, the corresponding contrasts remain −.00461 [−.00698, −.00253] and −.00552 [−.00760, −.00356], again supported by both readers. Plain PI's smaller gain over IC is reader/seed sensitive and does not warrant a universal PI-over-IC claim. [Full scores](../../eda/world_candidate_assessment_v1/scores.json), [reader-held-out sensitivity](../../eda/world_candidate_assessment_v1/reader_holdout_scores.json).

**Reader provenance matters:** the real-fit reader was fitted on 100 of these world-held-out DEV episodes, tuned on 50, and reserved 50. The primary 200 are therefore not all reader-held-out. The fixed TEST-50 sensitivity restores the existing reader split without fitting anything; it is still already-open exploratory evidence. The bank readers use a separate diagnosis TRAIN-seed pool. On real states, real-fit zombie recall is .991 on the 104 bright-panel roots but .712 on the 96 dark-panel roots; health readout MAE is .078 versus .242. Fixed-reader failure cannot be equated with information destruction. [Reader source](../20261012_oracle/innovation_analysis.py:54), [reader-quality measurements](../../eda/world_candidate_assessment_v1/scores.json).

## Two findings limit the imagination claim

**1. Native temporal coupling has no demonstrated advantage.** Independently permuting sample identity at each depth preserves every frame's exact finite forecast distribution while scrambling paths. The exact energy score of the resulting uniform eight-path empirical forecast improves slightly for IC and PI under both readers. For PI, shuffled-minus-native differences are −.000265 [−.000464, −.000080] and −.000380 [−.000591, −.000194] with the real-fit reader. PI_ENTER's differences include zero under both readers. Thus persistence and improved spatial scores have not established correct stochastic coupling through time.

This is a bounded falsification using one declared shuffle tape, decoded occupancies and these finite forecasts, not proof that all learned temporal dependence is wrong. The originally declared off-diagonal calculation is also preserved; because shuffling induces dependence among assembled paths, the finite-forecast conclusion above uses the full M² spread, including zero diagonals. We do not treat shuffled paths as a proposed generator. [Both estimands and amendment](MATCHED_EXECUTION_AMENDMENT.md), [finite-forecast results](../../eda/world_candidate_assessment_v1/temporal_empirical.json).

**2. Self-fed consequence forecasts remain weak, even where spatial scores improve.** New matched execution gives the following mean health errors over H16, in native health units:

| World | New real observations at every step | Self-fed from the same root |
|---|---:|---:|
| D | .255 | .720 |
| IC s1 / s2 | .227 / .225 | .686 / .668 |
| PI s1 / s2 | .209 / .211 | .580 / .574 |

The same-reader control copying the initial observed health scores .560; PI's paired excess errors, +.0199 [−.0356, +.0735] and +.0138 [−.0546, +.0806], are unresolved. Historical PI_ENTER errors are .583/.569. Copying the latest real observed health at each step scores .214, approximately matching PI's real-history one-step predictions. Merely observing the teacher/recursive gap therefore cannot establish a uniquely avoidable exposure error: the teacher receives later observations and resolves uncertainty unavailable at the original root. It also does not show that a longer context, self-fed objective or additional training will fix the problem. [Matched results and paired intervals](../../eda/world_candidate_assessment_v1/matched_scores.json).

MAE can favor persistence when changes are rare, so its tie alone cannot reject a stochastic world. The proper normalized health-sequence energy score also leaves PI unresolved against the same-reader root-copy control: differences −.00043 [−.00848, +.00721] and −.00121 [−.00988, +.00705]. However, **some consequence information is useful**: any-health-drop-within-H16 Brier scores are .211/.248 for PI and .198/.245 for PI_ENTER, versus .280 for predicting no drop. The seed1 PI gain survives decoded-root anchoring and paired uncertainty; seed2 remains unresolved. Thus these measurements do not support calling PI's consequences uniformly useless.

Actual health-drop steps are 83/3,200 (2.59%, 56 roots). Recursive D predicts drops on .72% of steps; plain PI predicts 1.09%/1.95%. These are named health-drop events, not death probabilities. Their aggregate calibration and Brier scores do not measure within-root action discrimination. Existing DV16 evidence remains relevant: D's full-action expected-safe score is .555, IC .480/.529, PI .355/.476, versus a fixed TRAIN/FIT action prior .561. Those are offline opportunity-root choices, not trained actors or episodic returns. PI_ENTER has no verified DV16 decision result. [Existing decision assessment](../20261018_reassessment/ASSESSMENT.md), [original DV16 results](../../eda/whiteboard/dv16.json).

## New coverage and integration findings

The reused coherence panel has **zero terminal or truncated factual futures out of 200**, and every window ends strictly before its episode ends. Minimum future health is one. Only five outgoing root actions are SLEEP; 30 roots are already sleeping. The builder needs 16 future observations, creating survival-based selection. This is a limitation of using the panel for death/actor claims, not a defect invalidating its intended persistence test. Existing opened counterfactual forks already establish the delayed sleep hazard; collecting another panel merely to rediscover that would waste effort. [Coverage audit](../../eda/world_candidate_assessment_v1/cohort_audit.json), [earlier sleep/fork audit](../20261016_independent_open_questions/REPORT.md).

The native worlds already contain an agent-readout implementation, but **all 115,456 readout parameters in all five core checkpoints are bit-identical to fresh seed7 initialization**. There are no fitted native policy/reward/continuation/value heads or canonical WorldAPI adapter in these checkpoints. This explains the remaining integration work without calling the worlds broken or claiming a ready trained agent. Use the existing per-token readout and head/lambda-return libraries with correct timing: `backbone_full(..., a_t)` has consumed the outgoing action and cannot directly choose that action. Current-state policy features must use history from previously completed actions. Rewards and continuation align to the successor. [Structural and tensor audit](../../eda/world_candidate_assessment_v1/actor_contract.json), [native readout](../20260921_readout_ladder/spatial.py:198).

World-only B16/M1/H16 inference on the RTX 3060 Laptop takes median 1.044 s for D, 1.206/1.208 s for IC, and 1.198/1.200 s for plain PI; peak allocated GPU memory is .588/.801/.799 GiB respectively. This excludes encoder, heads, backward, optimizer and PI_ENTER bookkeeping; it establishes inference feasibility, not full actor-training cost. [Resource measurements](../../eda/world_candidate_assessment_v1/resources.json).

## Position against WHITEBOARD §8 and §9

| Central requirement | Present evidence | What the assessment does not establish |
|---|---|---|
| Explicit, compact, coherent chance | Existing IC/PI one-step validity; better distributional location scores | Correct recursive temporal coupling or general small chance capacity |
| Discard nuisance, keep consequences | Raw remains useful; dark/sleep readouts are weaker | A nuisance-invariant state or a normalization fix; these native worlds have zero BN modules |
| Remember what history determines | Earlier real-input history studies remain relevant | Missing history beyond 15 frames, unbounded Mamba memory, or a LongMamba benefit |
| Sample unknown content once and persist it | ENTER improves new-content forecasts; PI persists scene content | Volatile off-screen dynamics or a complete world-addressed memory |
| Faithful, affordable imagination that helps decisions | Spatial gains and feasible world-only inference | Real actor improvement over BC, reliable terminal consequences or total actor cost |

For §9's five open questions: label-free separation is partial; chance granularity outside this setting remains untested; reconstruction-free rare-content retention remains observable/readout dependent; imagined memory addressing is incomplete; and policy training is the direct next test of whether the benefit can be obtained without enumerating many futures per action. The encoder branch's negative matched result stands. This assessment does not rehabilitate the Stage 2 patch predictor or identify BN as a dynamics bottleneck.

## One next experiment

Run the **bounded frozen-world actor pilot**, D versus both PI_ENTER adaptation checkpoints, with matched TRAIN-only agent/head fitting, BC priors, actor recipe, starting-context tapes and budgets. Use two actor/head seeds per world endpoint, preserving the shared-world-ancestor caveat. The primary result is each actor's real episodic return minus its own saved frozen BC prior, then the difference in that improvement between world systems. Evaluate complete real episodes on a declared reset/key bank; include native achievements, survival and model exploitation. Do not demand perfect world forecasts before this pilot or substitute another risk chooser for actor learning. The concrete proposed budget and integration checklist are in [ACTOR_PILOT_BRIEF.md](ACTOR_PILOT_BRIEF.md).

This tests whether the measured scene improvement is usable, while allowing a meaningful negative. Previous IC/PI continuations have mixed or partial results, so more world updates are not a demonstrated repair. Longer-context or self-fed training should follow a failure that separates missing memory, generated-input compatibility, objective/coverage and reward transfer. No new architecture is selected here.

## Verification and preserved limitations

All five matched executions pass bitwise teacher/recursive equality at depth one for every root, dummy-future causality checks, unchanged module digests and checkpoint hashes; BN count is zero. Four stochastic worlds finish with identical RNG states. Original sources, checkpoints, NOTEBOOK and WHITEBOARD are unchanged. Final real-history event metrics come from `matched_scores.json`, whose previous-health anchor is corrected per step; the early exploratory teacher event fields in `scores.json` are superseded. [Result authority and event alignment](RESULT_AUTHORITY.md).

Our first wrapper's `inference_mode`/parameter-flag change caused a small numerical mismatch; the rejected attempt is preserved and corrected. IC retains small differences from the historical execution under the current runtime, with unresolved internal cause. Its newly matched teacher/recursive arms are exact at depth one; current-versus-historical mean health-error changes are only .000145/.000186, with intervals including zero. D and both PI caches reproduce exactly. We neither relaxed the equality test nor altered original evidence. [Execution finding](EXECUTION_AMENDMENT.md), [matched metadata](../../eda/world_candidate_assessment_v1/matched_scores.json), [integrity manifest](../../eda/world_candidate_assessment_v1/integrity.json).

![Spatial forecast scores and consequence errors](../../eda/world_candidate_assessment_v1/candidate_assessment.png)
