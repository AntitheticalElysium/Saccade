# Law demand: results so far

20 Dec 2026. [Plan](PLAN.md). Stages 0 and A pass. Stage B fails its preset criterion, so Stage C was not launched (PLAN: "If it fails ... I stop and report").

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

## Stage B: the world does not use the laws, even when given them

AP1 world 1 fine-tuned jointly on batches 28-36 for 1,800 updates, continuing its optimizer (AP1's final rate, 1e-5; new parameters 1.5e-4 with warmup and floor). Two arms: **control**, and **oracle**, which receives the world's true law vector through a zero-initialised projection into every percept token. Both were evaluated on the 96 test worlds with paired noise ([evaluate.py](evaluate.py)) and scored with whole-world resampling ([arms_oracle.json](arms_oracle.json)).

| Oracle / control flow error | Ratio | 95% interval | Cells |
|---|---:|---:|---:|
| **All law-stake cells (criterion)** | **1.003** | 1.001-1.005 | 113,902 |
| Window class | 1.026 | 1.011-1.040 | 85,453 |
| Life class | 1.004 | 1.002-1.005 | 21,420 |
| Earlier-life class | 0.989 | 0.983-0.995 | 5,872 |
| Zombie damage, earlier life | 0.951 | 0.944-0.958 | 1,251 |
| Zombie damage, life | 0.983 | 0.976-0.989 | 1,487 |
| Clock periods, life (four laws) | 1.001-1.013 | | 19,933 |

- **Guards,** standard worlds: periphery 1.003, glimpse 1.000, lighting 0.970.
- **Criterion:** reduction −0.3% against the required 25%. **Fail.** The guards pass.

**What the files show** ([hud_events_oracle.json](hud_events_oracle.json), and a comparison of each checkpoint against AP1's weights):

1. **The labels point where the world errs.**
   - The control's error at the labelled cells peaks at the labelled frame: 0.0199, against 0.0024 one frame earlier and 0.0042 one frame later.
   - At cells whose evidence lies earlier in the life it is 0.082, and earlier in a previous life 0.056, against 0.0020 for an average cell.
   - Those two classes carry about 90% of the summed error the criterion compares.
2. **The law enters the belief.** The oracle's projection grew from zero to column norms of 0.14-0.36. The zombie-damage column is the largest.
3. **The world does not adapt clock timing to the law, whether the law is supplied or must be inferred.** HUD changes, which include eating, drinking and damage as well as clock ticks, cost the control 0.0268 on standard worlds, against 0.00044 on unchanged HUD cells (61x), and 0.0587 on varied worlds (2.2x the standard figure). Cells where the true world departs from the standard law cost 0.082 when the evidence lies earlier in the life. If the world inferred a period from within-life evidence, varied-world ticks would approach the standard figure; they do not, and the oracle does not close the gap either. P1.5's swap test found the clocks drawn from the S4D record by the denoiser, with no contribution from belief (record 0.99, belief 0.000). The oracle reaches the denoiser only through the belief's memory tokens.
4. **The fine-tune moves the world little, and both arms move it alike.** After 1,800 updates every trainable module is within 0.03-4% (relative norm) of AP1's weights, with the same figures in both arms to the third digit. 11-14's learnability study already found that 2,000 G1 updates, with belief and denoiser trainable, form no pixel clock. The plan did not weigh that finding, and it should have.
5. **Run-to-run size.** On standard worlds the oracle's input is exactly zero, yet oracle/control there is 0.962 on unchanged HUD cells, 1.019 at HUD changes and 0.970 on lighting. Differences of a few percent between two trained arms arise from the training trajectory alone. The whole-world intervals do not include this. The one gain above, zombie damage in earlier lives (−4.9%), is at that size.

**Not separated by these files:** three explanations for the oracle's null.

- **Recipe:** a short fine-tune at AP1's final rate cannot form a new law-conditional clock.
- **Pathway:** the law reaches the denoiser only through belief tokens, while the clocks are read from the record.
- **Gradient share:** clock changes are about 1% of G1's trained term (11-14 dissection).

**Consequence (PLAN):** the demand is real in the data (Stage A), but no learning signal is shown for this model in this recipe, so the read cannot be judged here. Stage C (spec committed in 2ea54004) was not launched.
