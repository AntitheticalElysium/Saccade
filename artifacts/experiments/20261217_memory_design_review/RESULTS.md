# Does persistent Classic give Saccade the right experience?

17 December 2026 · Review of [the four open decisions](../../../saccade/design/EYE_AND_MEMORY.md#9-open-decisions-in-order-claude-17-december-for-codexs-review) on 5a093f05. See [design recommendations](DECISIONS.md), [scope and amendments](PLAN.md) and [reproduction](REPRODUCE.md). No Saccade training, canonical changes or permanent corpus collection.

**Use persistence, repair the reset, and begin with variation of resource yields. Reserve the all-law environment as a stress condition.** Persistence creates long-range spatial opportunities. Varying laws creates a reason to carry information between lives. Neither requires reinstating an individual episode. A world-specific estimate of a few unknown constants can explain success on the basic law task.

## 1. Two resets that looked equivalent behave differently

In the [reviewed respawn](../20261217_persistent_world_laws/laws.py#L143), masks and occupancy are cleared. The installed Classic package's `game_logic.do_action` recreates zombie, cow and skeleton masks from positive health on DO. Positions, health and cooldowns surviving the old reset can therefore reappear. A no-spawn control with one live zombie at death yielded zero visible zombies on respawn and after NOOP, one with the old five health after DO, and zero after DO when the transient arrays were reinitialized. [Minimal example](base.py) · [Output](run/reset.json).

The production correction should reinitialize **all transient structures** together, including locations, health, masks, cooldowns, projectiles, directions and occupancy. When searching for an available spawn site, exclude the departed body. The gameplay collision helper counts the old player's position as occupied. Confirm that any fallback point is valid, and return a separately signaled relocation when the preferred position is unavailable. Do not treat a displacement caused by respawn as self-motion.

### How much it matters

Each cell below is the average number of lives started, including the initial life, over 128 worlds with 5,000 actions each. Terminal frames remain assigned to the old life when measuring outcomes. The last life may be right-censored. Counting the new life even at the last transition matches the reviewed convention. The second and third columns use the *same* placement helper. The last column also removes the old body from the occupancy test.

| Random-command fraction | Reviewed mask reset, our run | Full transient reset | Also fix spawn |
|---|---:|---:|---:|
| .10 | 12.85 | 11.26 | 11.25 |
| .25 | 34.42 | 27.81 | 27.70 |
| .50 | 68.93 | 42.41 | 42.48 |
| 1.00 | 136.91 | 44.80 | 44.61 |

With the 10%-noise controller, 765 of 1,517 respawns were followed by a reactivation of a slot carrying an actual creature at the preceding death. With the random player the analogous share was 95.1%. We trace slots until a new occupant reuses them, require a real DO and positive retained health within despawn distance, and check the resulting active mask. We do not count all natural spawns as reactivations. Full reset changes the whole transient state, so the paired effect includes other consequences, including cooldowns. The paired reduction in lives was 1.59 [.86, 2.36] with 10% noise and 92.10 [89.25, 94.88] with random actions.

**Replication limit.** On this machine's CPU, invoking the original routine unchanged gave 12.852, 34.422, 68.914 and 136.906 lives vs 12.742, 34.445, 69.281 and 136.906 saved by the author. Only the random arm reproduced all summary fields exactly. The instrumented standard arm matched the original CPU mean in three cases and differed by 2 deaths across 128 worlds at .50. The source of the numerical differences was not localized. All treatment estimates use locally paired conditions. The earlier death-cause metric measures proximity with priority ordering at death. It is not instrumentation of which source dealt lethal damage. [CPU replay](run/upstream.json) · [Census and intervals](run/joint.json).

## 2. Testing persistence and law variation together

The earlier [persistent run](../20261217_persistent_world_laws/persistent.py#L39) used standard laws. The [joint law draw](../20261217_persistent_world_laws/ranges.py#L35) stopped counting after the first life. The combined condition had not been established.

We crossed law treatment and reset treatment. The corrected-collector comparisons use 512 distinct reset keys, 128 at each exploration rate, for **2.56 million simulator actions per environment condition**. World generation and random sampling tapes are paired within a player group. The policies receive their usual observations and never a rule vector. They are support-v2's PPO demonstrator with random commands injected, not the zero-noise expert. Non-random commands still come from a sampled policy.

The exploratory third condition draws only water drink, cow food and ripe-plant food from exactly the same values as the all-law worlds. The other 18 laws are standard. This comparison was added after the all-law result. No other subset was searched.

| 10%-noise player | Standard | Three yields | All 21 |
|---|---:|---:|---:|
| Lives per world | 11.25 | 13.30 | 30.20 |
| First life, capped at 5,000 actions | 752 | 581 | 455 |
| Later actions divided by respawns, including censored tails | 414 | 359 | 156 |
| Achievements at death in completed later lives | 10.68 | 10.42 | 4.89 |
| Later entering locations last seen in another life | 37.7% | 39.9% | 53.0% |
| Later entering locations last seen >256 steps ago | 30.4% | 30.2% | 23.8% |
| Same long-gap metric excluding the first respawn observation | 30.1% | 30.1% | 25.1% |

A law change can affect competence even in the narrower condition. Relative to standard, first lives shortened by 171 steps [34, 315] for three yields and 297 [128, 459] for 21 laws. Do not describe the three-yield result as distribution preserving. In the random arm later cross-life entries fall from 57.2% to 37.1% under standard laws after excluding the respawn jump. These footprint counts ignore occlusion, body-centre masking and visibility. A geometric opportunity is not a guaranteed perceptual memory.

### Is there earlier evidence that can change a prediction?

At each nonterminal drinking, successful cow meal or ripe-plant meal, the simulator can reveal a clipped resource increment. Count a strict opportunity only when an earlier **different life and interaction position** had an observation that uniquely identifies the yield, while observations of this same consequence in the current life still permit different predictions after accounting for the cap. The current interaction identity and pre-action counter are given to the evaluator. We verified that the true yield is compatible with every observed increment. The earlier episode can be very far away.

| 10%-noise player, three yields | All events | Strict opportunities | Worlds with an opportunity | Median / p90 gap | Gap >256 |
|---|---:|---:|---:|---:|---:|
| Drink | 7,649 | 1,198 | 128/128 | 261 / 502 | 618 |
| Cow | 4,635 | 1,208 | 128/128 | 360 / 1,084 | 822 |
| Ripe plant | 1,023 | 66 | 37/128 | 1,180 / 2,378 | 63 |

A fixed number of possible values per law is sufficient to retain this information. The [diagnostic](audit.py) only intersects the compatible sets. At these sites this small summary predicts the realized increment exactly by construction. This is a counterexample to the necessity of episodic access, **not** an estimate of Saccade performance. The evaluator knows which consequence occurred, can read exact counters and knows the candidate values. No such signal should be supplied to Saccade. Conversely, the strict count omits partial and same-site evidence, and all the other laws. A learned agent may also exploit correlations with environment state or the demonstrator.

### Preserve the player mix by time

In actual support-v2 TRAIN, 2,036 of 8,069 lives came from the 10%-noise controller. Those lives produced 1,359,779 of 2,558,440 transitions. The four player fractions by time were **53.15%, 21.51%, 14.17%, 11.17%**. Equal numbers of equal-length worlds change all four to 25%. Use these time fractions for a matched comparison. [Budget](run/budget.json)

| Per million transitions at the original time mix | Three yields | All 21 | Paired difference, three − all |
|---|---:|---:|---:|
| Drink | 1,642 | 1,683 | −41 [−176, +93] |
| Cow | 1,472 | 1,228 | +244 [+107, +380] |
| Ripe plant | 163 | 304 | −141 [−197, −88] |
| Total across the three | **3,277** | **3,215** | **+62 [−167, +292]** |

The corresponding mixture-weighted life counts per 5,000 actions are 23.97 and 37.65, difference −13.68 [−15.99, −11.35]. More lives can increase total repeated achievement unlocks. All 21 actually produce about 149 unlocks per world vs 144 with three yields. This is distinct from depth within each life. We prefer the narrower distribution for a first causal comparison because it alters the control and survival problem less while preserving a measurable reason for cross-life inference. This does not establish equivalence, or compare the information carried by all 21 laws.

The raw strict counts for the equal-player panels were 6,789 and 6,683. The three-yield arm is not uniformly better. It supplies fewer plant examples, and the random player supplied no strict cow opportunities. [All panels](run/comparison.json) · [Stratified paired comparisons](run/contrasts.json).

## 3. Why do later lives shorten?

Pair the next 512 actions from the same corrected standard-rule restart with the same clock, light, reset body, player and random draws. Retain the actual landscape, restore only formerly wooded cells now occupied by grass within ten Manhattan steps of the original spawn, or restore the initial terrain and plants. No replenishment is proposed for training. We measured the first and third respawns that reached the original spawn. The death sequence for the source histories matches the corrected 10%-noise simulation exactly.

| Third respawn, 123 matched worlds | Mean capped lifetime | Change | Achievements | Change |
|---|---:|---:|---:|---:|
| Edited world | 319.9 | — | 12.30 | — |
| Nearby trees restored | 354.5 | +34.6 [−3.6, +72.2] | 14.50 | +2.20 [+1.42, +2.98] |
| Initial terrain and plants | 383.7 | +63.9 [+31.8, +96.8] | 16.58 | +4.28 [+3.45, +5.11] |

At the first respawn (127 worlds), restoring the terrain increased mean capped life by 27.2 [−14.1, +69.7]. Accumulated edits are a causal contributor under the tested third restart. Changing trees also changes collision and movement and cannot isolate nutrition or resources alone. No isolated cow result is claimed. The original sequential means include incomplete tail lives, selection into later deaths and different exposure durations. [Results](run/land.json)

## 4. Five-frame blocks

**The delayed store path supports blocking. The entire agent has other dependencies.** Four earlier frames per temporal layer imply a store lag of five. For query times s through s+4, the newest committed frame was produced at s−1. One can read sequentially updated store states for the five queries, then run the producing denoiser together. Each query must see its correct pending writes. Giving all five frames one store snapshot is wrong.

On the actual solver, synthetic fixed writes and a terminal scalar objective, the 64- and 256-step five-frame calculations agreed in maximum forward error within 1.91e−6 and in maximum relative gradient error within 3.8e−6 when the graph was preserved. Reusing the normal detached chunk carry at every internal group reduced the final loss's gradient to the first value from .275 and .0189, respectively, to exactly zero. This is an error in using a chunk interface at a new boundary. It is not an AP1 bug. [Solver check](run/schedule.json)

I separately benchmarked the actual eight-layer checkpoint-10 denoiser on uninterrupted recorded DEV prefixes using fixed learned place reads, fixed belief, real microbatch dimensions and layer activation checkpointing. Cached temporal keys and values retained their graph. A small FP32 reference gave maximum output difference 8.34e−7 and relative parameter-gradient difference 2.33e−7. Across actual bf16 sizes the five-frame output RMS difference was about .002 and relative parameter-gradient differences .43% and 1.13%. This is a scheduling prototype with altered rounding. The full integrated system has not passed parity.

| Median seconds per microbatch | Whole chunk | Five frames | One frame, diagnostic |
|---|---:|---:|---:|
| 8 × 64 forward | .123 | .175 | 1.010 |
| 8 × 64 forward and backward | .588 | .875 | — |
| 2 × 256 forward | .116 | .623 | 3.700 |
| 2 × 256 forward and backward | .524 | 3.233 | — |

These times include the eight-frame prefix. The measured split processes that prefix too (15 or 53 groups). The earlier 13 or 52 count is correct for new frames alone. The one-frame column uses the same grouped implementation at width one. The 256-step forward-only timing used two repeats after warm-up. The forward and backward comparison used seven randomized repetitions, a synthetic differentiable output loss and a separate quiet timing session. The bench excludes store solve, eye, factual updates to Mamba, bootstrap and optimization. Initial uncheckpointed timing hit the imposed GPU allocation cap. The measured version uses the canonical checkpointing policy and fit both microbatch sizes. Do not use these ratios as an AP1 runtime estimate. [Quiet run](run/timing_quiet.json) · [Concurrent run](run/timing_checkpointed.json)

## 5. What the earlier gaze data warrants

Recount of the [previous fixed-history intervention](../20261217_active_recollection/MECHANISMS.md). A forced useful earlier glimpse was compared with a disjoint sharp one. Later observations and looks were fixed. These are 950 selected returns, heavily enriched for previously changed terrain. Of 21 games with improved terrain hit count, 5 were at lags 9–16, 11 at 17–32, 3 at 33–64 and 2 later. But 818 of the 950 returns were themselves within 64 steps. Target-token MSE improved by .00588 [.00266, .00981] through 64 steps and .00059 [.00018, .00108] later. The sharp-patch likelihood contrast includes zero in both groups. These are distinct targets. The terrain hit readout cannot serve as an agent learning label.

The cohort ends at 209 steps, is within-life and tests forced acquisition. It cannot establish the best horizon for the proposed multi-life agent, nor that the published eye can predict the opportunity. [Horizon analysis](run/delay.json)

The scientific result is permission to test a sparse delayed teacher on naturally sampled future observations. Credit across a life boundary needs a separate long-delay sample. At episode end a pending write must survive into the world history if that is the design being tested.
