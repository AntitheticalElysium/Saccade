# What memory can contribute to gaze and action

17 December · Craftax Classic · AP1 world 1, checkpoint 10 · Models and experiment data isolated from Saccade

**Keep the learned place read. Keep the published eye and its outcome-aware predictive objective. Preserve a shared sensory representation as the leading hypothesis for recalling specific encounters.** We can now show that it supports a transferable decision when both the place and the previous result are indispensable. General benefit to a self-directed controller still needs separate evidence.

[Detailed mechanisms](MECHANISMS.md) · [Study plan and follow-ups](PLAN.md) · [Research](SOURCES.md) · [Reproduction](REPRODUCE.md) · [Per-game tables](paired.npz) · [Verifier](verify.py)

```text
  What happened earlier?                         What might happen here?
  percept at the time of the action              proposed command sequence
  action and outcome actually observed           forecast displacement and read the place
              │                                                │
              ▼                                                ▼
  select an encounter by action and result       encode what each proposed step would see
              └──────────── shared sensory comparison ──────────┘
                                     │
                            predict route returns
                                     │
                 cross the past reward and the future locations
                                     │
                   succeeds on controlled pairs of alternatives
                   small, unresolved extra gain on general offers

  What should I look at?
  given a cue, stored content helps direct gaze
  the chosen glimpse changes what gets written
  the altered read helps on some subsequent returns
  an autonomous predictive eye still has to learn when that matters
```

These are different interventions on the same frozen world. The diagram describes the relationships tested. There is no single new integrated policy that learned the whole loop. In particular, the spatial matcher and the general predictive eye are separately fitted readers.

## 1. What made the memory test work?

Start with two identical recent sensory histories. Both show the same counters. Two offscreen destinations were visible earlier. Swap which side holds each item. Independently change which item paid an earlier reward. To keep earning, the agent must reverse its choice under either change and return to its original choice under both. It never gets the identity of an item. We score its preferred option with the actual simulator under common randomness.

[The first apparent success](nocue.json) relied heavily on current inventory. Switching just the wood-counter slot in the recent record reduced return from .795 to .227. Under [matched inventory](hidden_nocue.json), accuracy fell to chance. This is why the earlier result was evidence for spatial memory and insufficient evidence for remembering an encounter.

We fitted two new readers to real outcomes of simulator branches on controlled TRAIN layouts. One used sequences of Mamba states surrounding previous actions. The other compared the actual sensory scene from an earlier event with what the existing route scorer read out of the four place stores. The latter reused a common feature space learned by matching locations on ordinary revisits. The two projections are learned without item labels. **The event teacher did receive counterbalanced routes and observed outcomes.** The game did not naturally supply that entire teaching distribution.

![Matched sensory cues transfer to a new pair, and switching the earlier encounter or future read reverses the decision](choices.png)

On unfamiliar layouts with familiar item pairings the two readers scored 96.8% and 99.0%. On the held-out wood–water combination the belief reader gave 49.0% and the shared comparison gave **95.3%** [94.2, 96.3] across 200 decisive games. Earned five-command return increased from .477 to .910 across all 208 eligible games. The comparison was still correct on 90.5% at 142 steps in a separately collected panel, with only 37 qualifying roots at that delay. A [further check](crossing.json) held equipment constant when changing the pairing. It reproduced the large difference.

## 2. What almost invalidated it?

The earlier interaction always succeeded, so the network could remember the only attempt. Zeroing the reward number made virtually no difference. Four failed attempts reduced accuracy from about 96% to 56%.

We kept all sensory, spatial, motor and valuation weights fixed. Only 266 parameters choosing which earlier encounters to consult were allowed to adapt. The control continued on single interactions. The other arm experienced one to three extra unrewarded attempts, with the same training games and stopping rule. This changed which information was necessary to solve the problem.

![Changing only what the event selector experiences teaches it to use the earlier result](which_event.png)

| Held-out games | Matched control | Experienced failed attempts | Paired change |
|---|---:|---:|---:|
| Four extra attempts, low inventory, 72 decisive games | 55.0% | **95.5%** | +40.5 points [38.6, 42.4] |
| Discounted return, 73 eligible games | .534 | **.926** | +.392 [.370, .411] |
| Delayed success, 5–7 further failures, 40 decisive games | 54.0% | **97.7%** | +43.8 points [41.4, 45.8] |
| Discounted return, 45 eligible games | .505 | **.909** | +.405 [.375, .431] |

On the latter panel, erasing reward returned the reader to 50.2%, crediting the wrong interaction to 50.0%, and exchanging the earlier sensory field to 2.3%. Exchanging the earlier counter rows left it at 97.7%. The number tells it **which experience to retrieve**. The sensory content tells it **what was there**. The prospective place read tells it **which route leads to a match**. The causal tests support that interpretation within the exercise.

The delayed trial originally yielded zero eligible histories at step 26. The drink clock differed in a recent image. We extended those identical games by ten real idle steps and required the last twelve images to agree. Earlier histories retain the clock discrepancy. See the [eligibility and control details](MECHANISMS.md#8-separating-a-memorable-event-from-a-memorable-command) and [all fitted arms](negative.json).

## 3. Why this is not yet an autonomous memory policy

The exercise has a single relevant success. In ordinary play there are often several. Applying the exercise scorer directly to the agent's eight proposed sequences **reduced** reward from .438 to .318. Relearning utility on general TRAIN branches restored it. After that refit the ambiguity-trained selector directed 67.5% of its attention to rewarded past commands vs 28.6% under its control. Reward was .44089 vs .44115, a difference of −.00026 [−.00109, +.00056]. This remained unresolved on the 2,495 starts with several previous positive outcomes.

I also made each proposed step query past encounters individually before combining them. It used different distributions for different options. The additional reward over a matched shared read was +.00063 [−.00026, +.00156]. The approximation retained 73–76% of squared spatial weight energy. This tests a specific compressed read. It leaves room for other architectures.

There is a transferable lesson in the [error decomposition](separate.json). With only the executed trajectory for supervision, earlier events reduced total forecast error but **increased error in the differences between possible choices**. With true branches, event access improved both and gave a small +.00263 [.00025, .00507] gain over a matched reader. This is an argument for measuring what changes across plausible futures during AL1. It does not show that an imperfect dream supplies the same teaching signal as a simulator.

The separate rule-change challenge is still negative. After earlier evidence that drinking adds two units, AP1 drew the two-unit effect **0 times in 416 samples** from 26 matched games. Even a reader handed both possible outcomes tied a simple mean-history control at 67.3%. A shared sensory key does not by itself produce fast learning of new laws. [Full results](MECHANISMS.md#6-a-changed-rule-is-a-different-test)

## 4. How memory and the eye interact

![What recall contributes to a directed search and what an adaptive write retains](recollection.png)

- **A cue can retrieve a place.** With a supplied sensory exemplar, the inverse reader finds a previously observed matching location out of view on 94.4% of searches with no currently visible example. Exact instance identification is much harder. A query absent from the archive is also dangerous. At 91.1% sensitivity the ranking alone still accepts 34.6% of missing queries. A separate agreement test can lower that to 4.6%, at the cost of accepting only 73.6% of present queries.
- **Memory can steer a targeted glance.** Training on every corresponding location between two real views raises unique returning-target coverage from 76.7% to 88.6% with memory. It also raises attraction to a stale location from 1.49% to 2.94%. Including simultaneous pairs as well gives 83.0% coverage and 1.64% stale attraction. The requested target was supplied for these tests.
- **A glance changes future memory.** On 950 actual histories, targeting an earlier sighting rather than a disjoint patch increased correct drawing on return from 90.2% to 91.4%. A transplant of the altered store read alone reproduced every game's hit count. All 21 improved games were among the 600 selected for witnessed changes. A blurred glimpse in the same location still achieved 91.2%. On this panel the location of the extra write explains much of the effect. The published eye targeted the last such opportunity 10.6% of the time versus 9.5% for uniform looks, an inconclusive difference.
- **A writing rule can learn to discriminate.** On uncompressed encounters, predicting future sensations taught a write coefficient to average .15 on obstructed views and .83 on confirmed changes. Terrain identification after obstruction reached 95.1% vs 81.3% using the newest observation. It lost 4.0 points on one repeated-pose subset. This does not compare integrated writers or establish that discarding a temporary obstruction is right for danger prediction.
- **The integrated read has stronger direct support.** On 305,907 DEV input frames the existing learned time-weighted blend reduced G1 by 1.196% [1.051, 1.343] versus the original read. It beat both hard latest and uniform blending. Fine match quality after spatial eligibility added almost nothing on this world. [World test](independent_g1.json)

## 5. Should the predictive eye itself change?

On 4,579 held-out moments I reran all 49 legal crops, including the changed sensory input to Mamba. The ordinary panel has 1,009 games. Additional moments expose changed rewards, death and returns. We compared the same look-head shape on current processing, temporal history and temporal history with place recall. A deeper recurrent read also saw successive layer pairs.

The published eye beat uniform by +.00090 on ordinary visual log score, +.111 on changed-reward log score and +.274 on terminal continuation log score. It was strongly scene dependent. When zombies were present on the enriched panel, it covered one 93.8% of the time, versus 48.8% for its own spatial preferences reassigned across games and 19.5% for uniform looks. It did worse than uniform on skeletons. This is fixation coverage, not a count of monsters the agent understood.

Adding the current place read to the temporal eye produced a small visual decline and no clear payoff gain. Taking it out of the same trained head had little effect. Giving the eye an equal additional priority for expert motor likelihood improved expected one-action reward by .00029 but cost .079 on changed rewards and .090 on terminal continuation. Matching the concentration of its choices did not remove the loss. [Comparisons](eye_contrasts.json) · [Sharpness, scene and entropy controls](direct.json)

## 6. What actually happened in play?

I evaluated six eyes on the same 320 real resets, with each choosing a single fixation and then its own actions through the identical frozen sight:goal motor ensemble. The controller experienced its own consequences. All histories started at reset. The action policy had no direct additional memory read. This is the end-to-end test of changing the eye in an existing agent. No controller was jointly trained with its assigned eye. We count actual undiscounted reward through death or 256 commands.

| Eye | Reward | Survived to 256 |
|---|---:|---:|
| Uniform | 12.451 | 21.6% |
| Published | 12.765 | 26.6% |
| Current-only refit | 12.449 | 21.9% |
| With temporal context | 12.613 | 23.8% |
| With temporal and current place evidence | 12.665 | 25.0% |
| Full with motor priority | 12.767 | 26.9% |

Adding the current place read over temporal context was worth +.052 [−.267, +.355]. Adding motor priority over full predictive was worth +.102 [−.209, +.435]. **No primary six-way comparison established an additional return benefit.** [Six-way results](live.json) · [Raw episode checks](play_checks.json)

The initial published-eye gain of +.313 [−.058, +.671] prompted a separate check on the remaining **689 keys**. Only the published-versus-uniform comparison was repeated. Both policies use the same current percept and recurrent state. Dropping the unused world cache and stores reproduced every fixation, command, termination flag, reward and achievement from their first eight paired games. The remaining keys had no overlap with the 320.

| Published vs uniform | Reward difference | Survival difference |
|---|---:|---:|
| First 320 | +.313 [−.058, +.671] | +5.00 points [−1.56, +11.25] |
| Remaining 689 | −.050 [−.274, +.184] | +0.44 points [−3.92, +4.94] |
| All 1,009, descriptive | +.066 [−.126, +.262] | +1.88 points [−1.78, +5.45] |

**The apparent advantage did not replicate.** Neither does this establish equivalence. The held-out prediction gains remain real, including the place read and the published eye's response to danger. A controller needs to make better decisions as a result to gain reward. [Confirmation](replication.json)

## 7. Recommendation for Saccade

- **AW1.** Keep the world’s learned place read, spatial representation, existing look head and joint visual/outcome objective. Keep movement and motor learning as planned. Give motor learning access to the world computation. There is no demonstrated incremental gameplay benefit here that would justify mandating the extra episodic selector, a second context pass for the eye or equal motor priority.
- **Preserve the common sensory code.** It is the most interesting transferable part. It lets very different inputs refer to the same thing, and the failed-attempt test shows that the consequences of earlier actions can determine which of those inputs to retrieve. What to avoid is treating an average over successful actions as sufficient for general memory.
- **AL1.** Keep real encounters distinct from simulated continuations. Let the policy propose alternatives. Teach the differences in value between them only where the world can supply reliable consequences. Test whether the policy chooses differently and more profitably when one relevant fact about an earlier encounter changes. A learned anticipatory eye could then be rewarded for information that affects those decisions. There is no evidence here for a hand-assigned preference for changes, novelty, creatures, repeated or rare actions.
- **Still open.** The strongest conditional test uses constructed layouts, branch returns, one relevant earlier success, a short candidate horizon and one trained world. The natural action tests are much less favorable. No new from-scratch agent, self-fed learning phase, multi-life learning, new environment or rover has been tested. The estimates describe paired episode sampling and do not cover uncertainty across world training runs or adjustment for the many exploratory comparisons.

The implementation and controlled datasets are confined to this experiment. No canonical module or training job changed. The [independent verifier](verify.py) reproduces 1,132 estimates and confidence intervals across 40 reports from [per-game totals](paired.npz). These are checks on arithmetic and support, not 1,132 independent replications.
