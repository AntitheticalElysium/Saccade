# Law demand: results so far

20 Dec 2026. [Plan](PLAN.md). Stages 0 and A are complete; B is running; C waits on B.

## Stage 0: the pilot's world never learned the yields

Codex's trainable pilot (`20261220_joint_init`, arm without the added score; every weight within 0.0017 of AP1 world 1 after 144 updates at AP1's final rate) scored on the 96 fresh worlds' conflicts, same cases and harness as [memory demand](../20261219_memory_demand/RESULTS.md), AP1's context code. [pilot_absent.json](pilot_absent.json)

| Drink conflicts, evidence for the yield | Cases | Pilot correct | AP1 correct |
|---|---:|---:|---:|
| Same life, ≤ 8 steps (inside the world's context) | 313 | 5.1% | 2.9% |
| Same life, 9-64 | 99 | 0.3% | 0.0% |
| Same life, > 64 | 315 | 0.2% | 0.1% |
| Earlier life only | 276 | 0.6% | 0.2% |

Classic's rule still decides 82% of the pilot's predictions (AP1: 90%). Cows and plants are equally flat. The pilot could not have shown memory use at any range: its consumer never learned the consequence, even with the evidence in view.

## Stage A: which laws demand memory, and how much

[demand.py](demand.py), [demand.json](demand.json). 48 persistent worlds x 5,000 steps per condition, corpus players, every varied law's one-step counterfactual rendered and encoded by AP1's frozen encoders. Stake = per-element squared token difference (periphery and lighting). Classes by the latest earlier visible stake of the same law: window (≤ 4 steps), life, earlier life, none. Memory stake = life + earlier life.

All 21 laws, per position:

| Law | Memory stake | Life events / 1k | Earlier-life events / 1k |
|---|---:|---:|---:|
| Thirst period | 3.6e-4 | 29.2 | 4.3 |
| Hunger period | 2.9e-4 | 26.4 | 4.8 |
| Fatigue period | 2.5e-4 | 20.7 | 5.1 |
| Health-recovery period | 1.3e-4 | 10.4 | 4.0 |
| Zombie damage | 1.1e-4 | 4.2 | 4.2 |
| Water yield | 3.3e-5 | 2.2 | 1.2 |
| 15 others | 7.3e-5 together | | |

- A HUD counter change carries a stake of 0.007-0.018 per frame, comparable to AP1's whole-frame periphery error (0.0068).
- The clocks' "window" counts (80-104 / 1k) are consecutive repeats of my single-step counterfactual once a clock's hidden accumulator passes the standard threshold. They are excluded from the memory stake. The first divergence of each cycle is the memory-dependent event, about one per deviant cycle.
- Day length touches about 31 cells but carries 50x less per frame, and its evidence is almost always inside the window.
- Spawn chances leave no visible paired difference in view.

**Selection (fixed rule, 90% of the memory stake):** thirst, hunger, fatigue and health-recovery periods, zombie damage (92.7%).

**Criterion on the corpus itself** (48 varied test worlds, 240,000 positions; [corpus_demand.json](corpus_demand.json)):

| | Selected laws | Three yields | Ratio |
|---|---:|---:|---:|
| Memory stake / position | 1.19e-3 | 4.7e-5 | **25.6x** |
| Earlier-life stake / position | 1.96e-4 | 1.6e-5 | **12.1x** |
| Later lives with an earlier-life event | 1,580 / 1,586 | 361 / 1,008 | |

Pass on all three parts. Inside the all-21 condition the same five laws gave 9.6x on the earlier-life stake. The rule judged the corpus, which gave 12.1x.

The memory stake is 17.6% of the pilot's held-out periphery flow error. The earlier-life stake, which only the store can serve because belief and record reset at death, is 2.9%. For scale, returns to changed terrain, which the spatial reader learned to serve, are about 0.34% of that error.

## Corpus

Batches 28-40 ([corpus.py](corpus.py)): Phase 2's collector and encoder, Phase 3's crop builder, with exact asserted replacements for the batches, the law draw and the folders. Every earlier map hash is pre-loaded, and all 312 new maps are distinct. The crop builder and the labeller replay every batch from its keys and recorded actions, and check every position against the archive.
