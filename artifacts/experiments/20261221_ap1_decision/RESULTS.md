# A prediction that needs memory

21 December 2026 · AP1 world 1 and the persistent Classic continuations · Isolated experiments

**There is a real reason for memory on the belief side.** The earlier test asked the visual decoder whether it had learned changed rules. Looking at the forecast made before seeing the consequence produced a different answer. The useful evidence is available even on the recorded trajectory. A model can learn how to access it with no event label, law input, recall quiz or artificial reset of Mamba mid-life.

[Experimental methods](METHODS.md) · [Biology and prior work](RESEARCH.md) · [Checks](verified.json) · [Proposed next recipe](NEXT.md)

## 1. First establish what the consumer can use

The [earlier study](../20261220_law_demand/RESULTS.md) found an oracle-to-control visual loss ratio of 1.003 on law-sensitive cells. This remains a failed visual criterion. Even within its results, the earlier-life zombie damage subset had a ratio of 0.951. A global conclusion about the agent was premature.

I replayed the two actual 1,800-update continuations. Each prediction is made at the action token before the next observation. Report reward log probability plus log probability of the correct continuation given the observed reward. Higher is better. I then held the privileged model's weights fixed and changed what it was told. All standard-world forecasts were unchanged when the standard rule vector was supplied.

| Intervention compared with neutral, same weights | All varied-world transitions | First changed hit of a later life with prior evidence |
|---|---:|---:|
| All five true parameters | +0.00163 [0.00112, 0.00218] | +0.1606 [0.1209, 0.1977] |
| Damage alone | +0.00135 [0.00095, 0.00175] | +0.1459 [0.1147, 0.1739] |
| Four clock periods alone | +0.00030 [0.00005, 0.00058] | +0.0158 [−0.0059, 0.0368] |
| Wrong plausible damage | −0.00015 [−0.00038, 0.00007] | +0.0008 [−0.0116, 0.0143] |
| Diagnostic damage estimate from earlier lives | +0.00124 [0.00087, 0.00164] | +0.1385 [0.1082, 0.1659] |

There are 1,255 such hits in 42 held-out worlds. They were found by independent engine counterfactuals, retrospectively, and have no role in the downstream training. Against the separately fitted unprivileged model, all five supplied fields improved the varied-world forecast by +0.00125 [0.00084, 0.00170]. [Forecast interventions](supply.json)

At 1,586 respawns on the 48 varied worlds a classifier trained on earlier reward-frequency vectors identified the damage setting 98.0% of the time. This is event-weighted, with many respawns per world. Law supervision makes this a demonstration of information content. It also warns that a simple context can do a lot. [Decoder](decoding.json)

## 2. Remove supplied answers and use only the usual prediction target

On the unprivileged control checkpoint, regress a small residual on the current forecast state with or without information from real earlier lives. Same 216 training worlds, 96 held-out worlds, 480,000 held-out transitions. Three seeds. The model never receives the game setting. All gains below are log scores in nats, with game-paired 97.5% intervals conditional on the fits. Here the fitted output is a correction to the reward logits only.

| Information available | Mean reward loss ↓ | First changed hit ↓ |
|---|---:|---:|
| Current features only | 0.13628 | 3.076 |
| Earlier lives pooled equally | 0.12442 | 1.174 |
| Learned address, earlier lives only | 0.11782 | 0.862 |
| Current life only, five-frame delay | 0.12618 | 3.029 |
| All lives, five-frame delay | **0.11606** | **0.872** |
| All lives, same delay, write gradients cut every 64 steps | 0.12049 | 1.026 |

* Improvement of all-history over current features +0.02023 [0.01671, 0.02396]. Over the current-life-only reader +0.01012 [0.00825, 0.01204]. Over a similarly delayed mean +0.00786 [0.00678, 0.00905].
* Withholding earlier lives from the fitted all-history reader costs 0.01327 [0.01115, 0.01544]. Truncated credit keeps a benefit of 0.00918 [0.00755, 0.01090]. Each of the three truncated fits beats the current-life-only and pooled comparisons.
* In the earlier-lives-only fit, breaking the pairing of forecasts and realized outcomes **within each earlier life**, preserving its exact counts, costs 0.02281 [0.02030, 0.02544]. A constant query costs 0.01709 [0.01525, 0.01897]. Moving the memory to another world with the same player noise and same damage costs 0.00535. With a different damage setting the loss is 0.07073. Different damage is the bigger cue. The matched-donor subset includes 94 recipients and reuses donors.
* On 96 additional worlds with standard damage and clocks, half with different resource yields, the same all-history read beats current-life-only by 0.00364 [0.00330, 0.00397]. This confirms transfer of a forecast benefit. It does not establish adaptation to the specific water, food and plant consequences.

The learned conditional relationship matters. This is compressible associative memory. It cannot identify the time, viewpoint or identity of a particular old encounter from the 8 × 256 statistic alone. [Prior lives](benefit.json) · [Delay and credit](scan.json) · [Broken bindings](binding.json) · [Wrong worlds](world_swap.json) · [Transfer](other_worlds.json)

## 3. Does Mamba itself benefit?

Place the reply on the action token before mixer four of the real frozen Mamba. Continue through the remaining three recurrent layers and the original reward and continuation heads. Only the read adapter trains. Compare equally trained controls. One seed, three passes each. The same instantaneous prediction losses train all three.

| Recurrent treatment | Joint loss ↓ | First changed hit ↓ |
|---|---:|---:|
| Frozen checkpoint, unmodified | 0.15165 | 3.556 |
| Fitted, no history | 0.14614 | 3.068 |
| Pooled | 0.13452 | 2.118 |
| Addressed | **0.13356** | **1.882** |

The addressed read improves joint score by +0.01259 [0.00593, 0.01773] over the matched fit. Clearing older lives costs 0.00811 [0.00525, 0.01102] and has exactly zero effect in the first life. Its incremental benefit over pooling on this panel is unresolved, +0.00096 [−0.00329, 0.00429]. On the transfer panel, the improvements over no history and pooling were +0.01195 and +0.00284.

The average hides risk. 91 of 96 improved against the matched fit. The five regressions all had altered clocks and standard damage. Worlds 940 and 948 lost 0.159 and 0.132 nats per step, concentrated in quiet steps. This is an observed association, not proof of why the head erred. Recurrent messages averaged 69% of the receiving activation norm in the final test. They are large. Matched frozen visual checks over five 64-frame windows per world, two draws, give −0.071% periphery and +0.088% fine error versus native. Both meet the 1% pilot guard. Relative to the fitted no-history control the fine cost is +0.137% [0.060%, 0.209%]. No dream or autonomous behavior claim follows. [Recurrent results](inside.json) · [Replay accuracy](inside_check.json) · [Transfer](other_inside.json) · [Visual safety](safety.json)

## 4. The location I would use

**Place the read on Mamba's forecast features, before the existing one-step reward and continuation heads.** Three fits, same 3 × 216-world passes, 128-step truncated credit and optimizer budget as the mid-stack pilot. Each writes using the keys available at that training step. The only labels are actual rewards and continuation for the next transition. No movement, creature or law labels enter the learner.

| Frozen control, plus | Joint loss ↓ | First changed hit ↓ |
|---|---:|---:|
| Unchanged | 0.15165 | 3.555 |
| Matched calibration without history | 0.14600 | 2.924 |
| Simple pooled context | 0.12935 | 1.252 |
| Learned association | **0.12755** | **1.112** |

The gain over the fitted no-history comparator is **12.6%**, +0.01845 nats [0.01597, 0.02111]. By fit +0.01828, +0.01793 and +0.01914. The first affected hits after prior-life evidence improve by 1.811 [1.651, 1.953]. Standard-world improvement is +0.01262 overall. In the 96-world transfer panel +0.01192 [0.01091, 0.01302]. No early life receives previous-life evidence. 95 of 96 main-panel worlds improve when averaged across fits. World 940 loses 0.0108 nats per transition. The no-history calibration can itself improve or hurt, so all references are kept.

![Paired memory interventions](forecast.png)

**How much is association?** Pooling gets 90.2% of the improvement over calibration. Addressing adds +0.00180 [0.00091, 0.00270] over the pooled fit and +0.00154 [0.00129, 0.00180] on transfer. Removing earlier lives from the full read costs 0.01391 [0.01089, 0.01722]. Exact agreement on first lives. Breaking the links between keys and outcomes within each completed life preserves counts yet costs 0.01200 [0.00999, 0.01412]. Replacing queries with a flat vector costs 0.01567 [0.01308, 0.01837]. Damaging learned bindings can be more harmful than learning a good mean from scratch. These measurements identify different quantities.

**Why here?** The outcome branch has a clearer loss than the visual path for these facts. It lets us keep the recurrent representation for vision undisturbed at a fixed set of weights. The larger recurrent perturbation can help too. Only one seed was run there, and numerical superiority across different fits does not prove a universal anatomical preference. Propagating gradients from all AP1 objectives into a moving world is still an open test.

[Forecast features](output.json) · [Transfer](other_output.json) · [Pairing test](binding_output.json) · [Implementation](output.py) · [Cost](forecast_cost.json)

### Engineering cost

At 16 streams the isolated added read and forecast backward cost a median 3.28 ms at 64 and 13.84 ms at 256 steps per optimizer update. These are 24 timed pairs after four warm-ups, in the real 8- and 2-stream microbatch shapes. Roughly 84 seconds per world at 12,500 plus 3,125 updates, before integration overhead. That excludes the spatial reader, end-to-end acquisition, feature generation, saving and updating optimizer parameters. The exact chronological calculation and the factored read agree within 9e−8 nats on average on the main panel. [Causal and gradient checks](scan_parity.json) · [Kernel test](final_check.py).

## 5. Does Sword give episodic memory its job?

**The proposed necessity claim fails.** Of 365,847 active creature/projectile instances within the sensed field on standard DEV, 335,080 (91.6%) have a recent sighting of that tracked slot within four steps. Only 5,334 (1.46%) have a prior sighting with a gap greater than eight, while 22,404 are new to the tracked sequence. Even erasing four frames, 255,491 have evidence at ages five through eight. Entity-slot continuity is approximate. The model's ability to infer movement or see a creature in low light is separate from availability. [Census](visibility.json)

On 96 archived real histories we reproduced the earlier cache predictions, privately replaced four observations out of every eight and made a pure-noise, single-step prediction on the next untouched frame. Restoring one source of evidence at a time keeps other inputs corrupted. The controls are informative ceilings. The actual model cannot assume clean inputs in its dreams.

| Which source is clean? | Periphery MSE ↓ | Occupied cell MSE ↓ | Exact-cell hit after cache missed the preceding creature |
|---|---:|---:|---:|
| All sources | 0.00910 | 0.4143 | 39/363 |
| None | 0.01245 | 0.5018 | 7/363 |
| Temporal inputs | 0.01057 | 0.4650 | 12/363 |
| Belief only | 0.01229 | 0.5010 | 8/363 |
| S4D record only | 0.01036 | 0.4318 | 26/363 |
| Place replies only | 0.01238 | 0.5017 | 8/363 |

The record recovered about 80% of the excess occupied-cell error, temporal access 42%, belief 1%. Effects interact. Withholding place replies entirely worsened whole-periphery error to 0.01466. Exact-cell hit rates under pure noise are not the four-step sampler's neighborhood scores. False additions on background cells were 0.44% corrupted and 0.46% with the clean record. These interventions locate sensitivity in this world. They cannot prove which route a fresh model would choose. [Attribution](recovery.json)

**What we can afford.** We timed the existing AP1 trainer with an extra private history on one or two selected real streams. Eight measurements after two warm-ups per length. One row added 0.144 s at 64 and 0.418 s at 256. Median overhead ratios 6.4% and 4.7%, about 0.86 hours if active on every update. Two rows added 0.226 s and 0.760 s, about 1.44 hours. Actual coverage of eligible replay targets relative to ordinary targets is 3.00% and 3.05% for one row, 5.91% and 6.12% for two. This is a sparse test, not free dense exposure. The real replay had similar cost. The earlier limited pilot [missed the 32-step gate and lost creatures](../20261219_phase4_sword/RESULTS.md#sword). No fresh training gain has been demonstrated here. [Time series](cost_64.json) · [Long chunks](cost_256.json) · [Summary](replay_cost.json)

## 6. The eye and motor

* We repeated the live A2 comparison with a different training shuffle and the same starting heads. Both received 262,144 additional observations. The original diagonal visual advantage of +0.02243 became −0.00342 [−0.02029, +0.00755]. Substituting the layerwise eye in both fitted worlds cost 0.0734 nats on deaths [0.0344, 0.1222], and 0.00151 [0.00044, 0.00267] on the overall outcome. Keep the small endpoint. [Crossed repeat](retest.json)
* Correction to the earlier summary: the older model called sight:goal internally predicts displacement. It is never given a destination. Even a single older model without that displacement mechanism scored 61.14% when reading the newer checkpoint's clean features and **the newer eye's identical crops and command histories**. The new revision motor scored 54.01%. The older ensemble stayed near 63.0% on either checkpoint. This covers 35,955 demonstrations and 320 trajectories. [Matched observations](same_tape.json)
* On 11,907 matched decisions from the older archive the new versus older ensemble NLL gap was 0.278 nats. Movement explains 0.164 nats, about 59%. Permuting the preceding seven commands under matched most-recent action and time bands increased older NLL by 0.192 [0.179, 0.205]. Permuting the periphery cost 1.293, the belief 0.220 and the sharp crop with its position 0.00272. When awake, with table and parts and without a previous wooden pickaxe, mean probability of crafting it was 35.8% versus 19.8%. Those are reliance tests. No claim that supplying commands alone recovers the full gap. The older actor also trained on many more optimizer steps, about 2,400–2,700 at its selected epoch versus 625. [Frozen interventions](frozen.json)
* All prior motor fits in this investigation are frozen, including the one replayed on the changed eye tape. New AW1 training would help choose a motor-training protocol. It would not explain a critical period during AP1 or qualify a Sword arm.

## 7. Remaining decisions before launch

The [proposed stage recipe](NEXT.md) separates the memory and rollout questions. The next integrated trainer, first-life and cross-life S1, the new corpus, full runtime and restart verification still require implementation. This is a design decision, not an AP1 launch.

A lossless zlib trial on 8,192 original TRAIN frames measured 2,731 bytes per frame, roughly 8.6 GiB for the proposed 3.36M transitions plus respawn observations, before state metadata, targets and checkpoints. The estimate extrapolates from the old corpus. The current source world directory alone is about 5 GiB. Reserve storage and profile the complete new trainer. [Length and storage](scale.json)
