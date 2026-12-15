# Plain PI: does its imagination support action consequences?

2026-10-18. Completed evaluation of the existing D parent and both **plain PI** checkpoints. PI_ENTER is excluded.

```mermaid
flowchart TD
    G[Goal: reconstruction-free imagination that improves real decisions]
    W[Frozen D and plain PI: same Raw tokens and action tapes] --> R[TRAIN-only outcome adaptation]
    G --> W
    R --> O[Actual successors: terminal AP 1.0 for all six post readers]
    R --> P[Generated successors plus history: PI reverses delayed SLEEP risk]
    R --> C[Shared current-state plus action head: PI recovers much of choice quality]
    P --> N[Tested post interface is unsuitable for long actor training]
    C --> U[Useful information remains; a unique dynamics or representation cause is unproven]
    N --> A[Bounded actor experiment with an explicit outcome-head control]
    U --> A
    A --> D[Unmeasured endpoint: actor minus its own BC in complete real episodes]
```

**Judgment:** plain PI remains a useful development candidate, but these results establish **no decision advantage over D**. The tested successor-based native outcome interface has a serious long-horizon SLEEP failure. A shared predictive continuation head recovers much of the action-choice quality without changing the world. Consequently, the evidence supports neither treating PI as an actor-ready H16 simulator nor discarding its representation as useless. The next practical test should be a bounded actor experiment with an outcome-head control, before committing to more world training. LongMamba, longer world training and scratch retraining remain deferred.

## What was tested

Reused exactly **200 opened DEV roots from 143 episodes**, all17 candidate first actions, the same recorded15-action continuation and existing32-key simulator death labels. Main context is15 real frames, rolling at15 during H16 imagination. D supplies its native point forecast; each PI supplies8 futures. This is an offline counterfactual diagnostic on selected danger/opportunity roots, **not episodic actor survival or return**. [Protocol](PROTOCOL.md), [context amendment](CONTEXT_AMENDMENT.md).

Only separate readout copies were trained:32,768 FIT,4,096 CAL and4,096 AUDIT contexts, split by episode **within world TRAIN**. Each fixed fit used2,000 updates, matched initialization/minibatch tapes and the existing1.03M-parameter readout/head family. Death targets were oversampled with inverse-propensity weighting; continuation calibration used CAL TRAIN only. There are14 joint reward/continuation readers and6 reward-only controls. No world, encoder, policy or critic was trained. AUDIT informed the reward-control amendment and is diagnostic development evidence. [Reward control](READER_ADEQUACY_AMENDMENT.md).

Inputs are the existing **Raw backbone81×192 tokens with affine-free per-token LayerNorm**, plus the native256-dimensional history where specified, rounded through FP16 as in the fitting caches. The learned encoder patch projector is not used. Three equal nominal-capacity interfaces were fixed:

- **Post, primary:** successor state plus the history that generated it; actual successors in fitting, imagined successors in rollout.
- **Belief:** current state plus action-conditioned history; predicts the same next native reward/continuation directly at H1.
- **Shared predictive control, called `root` in the code:** current state plus outgoing-action one-hot, with no history input. One fitted reader per seed is shared across D and both PIs. At later depths it reads the **current imagined state**, so H16 still depends on the world rollout.

All comparisons use the available checkpoint systems: D has45k inherited updates; PI independently adds3k to that same seed7 ancestor. These are not equal-budget scratch architecture trials. Intervals below bootstrap143 episode clusters4,000 times, conditioning on the saved worlds, readers and noise tapes. Two reader seeds and two PI adaptation endpoints do not constitute four independent scratch replications.

## Primary result: the native post interface fails PI's action choice

Calibrated post-reader H16. Expected survival judges the selected first action under the fixed continuation using P32; ties are uniform. Lower excess Brier is better; higher ordering AUC and survival are better.

| World | Reader seed | Selected-action survival [95% interval] | Within-root AUC | Excess Brier | SLEEP selected |
|---|---:|---:|---:|---:|---:|
| D |191|.600 [.541,.656]|.755|.274|2.3%|
| D |192|.598 [.540,.653]|.722|.239|3.6%|
| PI1 |191|.405 [.342,.465]|.519|.245|44%|
| PI1 |192|.365 [.308,.426]|.472|.255|51%|
| PI2 |191|.496 [.433,.556]|.598|.365|23%|
| PI2 |192|.438 [.375,.500]|.512|.308|37%|

Uniform selection scores.512; a FIT-only action-hazard prior scores.561; the finite-P32 label oracle scores.702. All four paired PI-minus-D survival differences are negative with intervals below zero: PI1 −.195 [−.244,−.147] / −.232 [−.284,−.181]; PI2 −.104 [−.148,−.064] / −.160 [−.206,−.118]. PI1's probability-score contrast is unresolved; PI2 is worse under both readers. Thus a single aggregate probability score would miss a major action-choice failure. [Full scores and paired intervals](../../eda/pi_outcome_evaluation_v1/scores.json).

**SLEEP's delayed effect is missing or reversed.** Actual H16 P(death|SLEEP)−P(death|NOOP) is **+.382**. PI predicts −.068/−.105 and −.010/−.079. Its mean predicted death probability is only.041–.170 against actual.488. D also underestimates overall death (.144/.191) and places SLEEP risk too early: its H4 effect is.438–.474 against actual.165. D's superior choice score therefore does not establish correct stochastic dynamics.

TRAIN-only calibration changes the PI choice results negligibly. On the fixed sample prefixes, increasing M1→M4→M8 decreases selected survival for every PI/reader endpoint; for PI1 it goes.500→.439→.405 and.464→.399→.365. The tested larger sample budget does not rescue this interface.

![Primary post-interface forecasts, choices and delayed SLEEP effect](../../eda/pi_outcome_evaluation_v1/outcome_summary.png)

## What prevents an overly broad negative conclusion

**1. Actual terminal states are readable.** All six post readers achieve terminal AUROC/AP1.0 on3,400 matching actual H1 successors, containing185 deaths. SLEEP-only classification also has AP1.0, with11 deaths in200 cases. These are observed-successor classification controls, not prior forecasts. Their success does not establish correct generated states or prove that a failed generated-state readout means information was destroyed.

Immediate predictive information is also accessible: PI's direct belief H1 terminal-order AUC is.949–.994. But only22 roots /20 episodes have action-varying H1 death labels, versus all200 roots at H16; all32 simulator keys agree on every H1 death label. These scores do not validate stochastic outcomes or match R53/R54's different damage/H16 ranking target. [Label structure](../../eda/pi_outcome_evaluation_v1/dev_label_structure.json).

**2. The shared predictive head substantially changes the conclusion.** Same imagined trajectories, same fitted weights across worlds, per-step current-state-plus-action continuation:

| World | Survival, readers191 /192 | Excess Brier, readers191 /192 |
|---|---:|---:|
| D |.602 /.605|.285 /.254|
| PI1 |.585 /.561|.228 /.203|
| PI2 |.592 /.588|.202 /.181|

PI's probability error improves over D in all four paired contrasts, with intervals below zero. Choice quality remains below D: three survival contrasts include zero; PI1/192 is worse by.044 [−.070,−.020]. All four ordering-AUC contrasts favor D. This supports usable consequence information and a material interface dependence, **not PI superiority**. The comparison also changes predictive versus successor-classification timing, so it does not isolate an effect of adding history alone.

Belief-based H16 probability errors improve over D too, while all four selected-survival differences worsen. H16 belief products depend on imagined histories; they are not direct H16 root predictions or proof of correct chance/terminal coupling.

**3. Reward-reader adequacy is uneven.** Joint D post readers already have real-DEV reward MSE.049/.082, worse than zero reward's.0357. Frozen-world information loss cannot explain that comparison by itself. The fixed reward-only control reduces D's actual/generated MSE to.022–.023/.0258–.0259. PI reward-only actual/generated ranges are.0268–.0460/.0284–.0469: PI2/191 remains worse than zero even on actual successors. Reward-only fitting is therefore not a universal fix. Preserve both recipes; no joint-head/RMS-specific cause is established. Reward forecasts use an independent existing one-key fork, not a32-key expected reward target; sample probabilities are mixed before the twohot score.

**Explanatory controls, not selection rules:** restricting choices posthoc to NOOP plus four moves gives PI post-reader survival.587–.592 versus D.611–.613; PI's ordering AUC is still lower. SLEEP explains much of the full-action choice gap. Four SLEEP-ineligible roots have identical SLEEP/NOOP physical successors and P32; their predicted mean death differences are tiny (maximum.00171 across endpoints). That small null check finds no large generic action artefact, but cannot certify physical invariance generally. [Coverage](../../eda/pi_outcome_evaluation_v1/coverage.json), [alias control](../../eda/pi_outcome_evaluation_v1/sleep_alias_data.json).

## Interpretation against WHITEBOARD's objective

The new finding is that **ordinary TRAIN-only native outcome adaptation does not automatically convert PI's spatial retention into useful H16 action choices**, while a shared predictive interface recovers much of the choice quality. This extends R45/R53/R54; it is not another discovery that sleeping near danger can be lethal.

| Requirement in §8 | What this evaluation establishes |
|---|---|
| Compact, coherent chance | Death-marginal/action tests; no validation of full stochastic trajectories. Earlier temporal-shuffle concerns remain. |
| Discard nuisance, retain consequences | Actual terminal decoding succeeds; reward fitting and generated-outcome transfer remain interface dependent. Native D/PI worlds have **zero BN modules**. No BN→LN conclusion follows. |
| Remember what history determines | Fifteen-frame context improves H1 probability error over cold8 for all PI endpoints; it also changes learned time position. No causal diagnosis of longer-memory need or LongMamba benefit. |
| Sample unknown content once and persist it | Earlier plain-PI scene evidence stands. This assay adds no proof of off-screen memory or epistemic persistence. |
| Faithful, affordable imagination that improves decisions | A serious H16 consequence failure and a useful predictive-head control; **actor improvement over BC remains unmeasured**. |

The FIT tape contains843 unique SLEEP transitions from761 episodes, including164 terminal SLEEP transitions, but **zero matched alternative outgoing actions at a fixed state**. Coverage of the dangerous state×action interaction is unresolved; these are not readiness or sleep-initiation labels. Representation loss, readout extrapolation, dynamics error and counterfactual coverage cannot be uniquely separated by the present negative. More world updates or longer memory are not demonstrated repairs.

## One next experiment

Run a **bounded frozen-world actor pilot with a continuation-interface control**, D versus plain PI1/PI2. Keep one fixed TRAIN-only reward recipe, matched BC initialization, starting-context tapes, actor objective and budget. Compare the tested post continuation interface with the existing shared predictive continuation interface; preserve both rather than selecting a favorable seed. Two paired agent seeds yield12 short actor endpoints across the3 worlds and2 continuation routes. A500-update B16/M1/H16 cap is a diagnostic budget, not a convergence claim.

The primary endpoint is each actor's native episodic return minus its own saved frozen BC prior, on a newly declared disjoint development reset bank with **complete episodes**. Report achievements, survival and exploitation alongside return. Both continuation routes share the same reward head and BC prior within each world/agent seed, isolating that interface change. Existing reward-reader limitations remain explicit. This directly tests the practical research objective while keeping the worlds fixed; it does not require solving every theoretical question first. The adapter/BC phase and full executable recipe require preparation before launch. **No actor pilot is launched by this report.**

## Integrity and execution

All371 unique source/data hashes across51 checked records pass; world and reader digests are unchanged; head splits are episode-disjoint; no-world H1 controls are bit-identical across models; the cached last8 frames remain exact; dummy-future causality effects are zero. Original checkpoints, NOTEBOOK, WHITEBOARD and tracked sources are unchanged. [Integrity](../../eda/pi_outcome_evaluation_v1/integrity.json), [reproduction/result authority](REPRODUCE.md).

Synchronized inference took251s for D and2,108/2,109s for PI, with peak allocated GPU memory.773/3.292/3.293GiB. This includes all17 actions and diagnostic readers, excludes encoder/fitting/disk work, and is not an actor-training resource measurement. A stopped execution resumed from verified root130 with stateless root-index noise; completed work was retained. Wrapper failures and their repairs are preserved separately. [Execution](EXECUTION.md), [resumption](RESUME_NOTE.md).
