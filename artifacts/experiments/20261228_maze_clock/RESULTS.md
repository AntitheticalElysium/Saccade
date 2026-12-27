# Memory Maze in under thirteen hours

28 December 2026 · [Plan](PLAN.md) · [Earlier 17-hour estimate](../20261227_localization_review/AP16.md) · [The separate camera experiment](../20261228_camera_world/RESULTS.md) · [Method](METHOD.md)

**Yes for the specified three-round AP1.6 with measured geometry.** The forecast is 11 h 29 min to 11 h 31 min. That is two estimates from different sample blocks on this laptop, not a confidence interval or an observed all-night completion. These operations keep the 25.6 million observations, both chunk lengths, three rounds, real gradients, the warm eye, its incumbent comparison, all six draws, the two thousand monitor windows at eight levels and all ten checkpoints. The high-coverage case assumes a learner in service at 80% from checkpoint one onward. It does not rely on failing the release guard. It does not charge an independent post-training scientific evaluation to AP1.

This price is for 99ac427d. For the requested camera and relative-motion version use the [measured schedule](../20261228_camera_world/PRICE.md) and [owner candidate](../20261228_ap16_candidate/RESULTS.md). The [updated plan](../20261227_ap16_mazes/PLAN.md) also requires a learned sense of place. The two prices must stay separate. The actual launch still belongs to the user. This experiment has no production launcher, no permission bit and no queue.

## Where the gain came from

- The physical and fine tokens of a frame can share the [same attention calculation](frame.py) under the correct visibility mask. Changing the present glimpse must not affect present physical queries. At the short and long training shapes, example layer times (forward and derivative) went from 26.15 to 21.16 and 25.30 to 20.45 ms. [Isolated comparison](layers_frame.json)
- The [temporal calculation](panel.py) works across the full causal window. It keeps camera-coordinate rotations and sums earlier keys' derivatives in the corresponding frame. The two example layer times went from 72.66 to 34.72 and 66.85 to 31.98 ms. [Temporal comparison](layers_panel.json)
- A costly [trace](hot_short.json) isolated the old spatial match at 300 ms in a particular active short update. The new [spatial kernel](sight.cu) lets groups of lanes answer four matches at a time. It visits the full list, preserves the empty answer and sends gradients back to recent observation codes. In one dense test averaging 135 candidates, a search and its transpose took 17.86 ms versus 29.81 and 30.34 on either side. At seven candidates it was slightly slower. This is an optimization of the dense case. [Comparisons, individual outputs and derivatives](sight_check.json)
- The two belief paths are batched with their original gradient stops. Segment boundaries are computed once with a [fast case for unbroken streams](segments.py). I reduced recomputation and retained the carried-angle derivative. The [controller cache](cache_look.py) converts weights once per unchanged acquisition and refreshes on every call. Only the fixed-layout graph uses the cache. [Implementation](speedups.py)
- An even faster step that moved two of 12,288 learned looks is excluded. The retained cache matched all the looks and probabilities even when changing a recurrent matrix and the published policy. [Controller comparison](eye_guard.json)
- The [release](eye_full.json) has 48 evaluation mazes and six reciprocal draws with the incumbent present. Runtime fell from 178.14 to 145.59 s. All 427,680 acquired decisions had the same byte digest. Every score and interval matched exactly. The repeated acquisition can reuse the common facts about the periphery, and the release has an explicitly empty history. This specialization is limited to the release. It must never be silently used in active training or a real episode.
- The standard monitor took [97.12 s](monitor_full.json), versus 71.68 s with additional batching. The batched result had a tiny numerical difference. I left that optimization out of the selected implementation. The price includes a whole 100.02 s per check from the paired run. This is a choice to keep the acceptance statistic intact, not a technical blocker for further work.

## Does it alter training?

[The pair specified in advance](TRAJECTORY.md) trained from random initialization, including 640 teaching sites and 708 head updates. It moves the onset of eye teaching forward to make that measurable here. No deployment, changed policy, demonstration label or precision shortcut. The two starts, episode and look tapes were identical. Different arithmetic changed the final weights.

| At 160 world updates | Staged reference | Faster implementation |
|---|---:|---:|
| Actual monitor G1 on all 2,000 windows | .138779670 | .138779387 |
| Peak allocated device memory | 4.17 GiB | 4.13 GiB |
| End-to-end seconds with the full monitor and saves | 399.3 | 332.0 |

No trailing 32-update term in the [comparison](time_budget.json) shifted by 0.01% or more. This justifies using the faster calculations in a longer test. It does not imply identical later worlds. [Reference trace](trajectory_reference.json) · [Faster trace](trajectory_opt.json)

Additional use of the trained pilot's parameters kept all three readouts active. [With 128 true prior rows per lane](guard_v3.json), all tested lengths and the selected path passed the staging tolerances. Changing later views, commands, sensed movement and outcomes changed no measured earlier prediction. These are **tolerance** checks for reduced precision. The current exposure run and the paired test answer different questions. [Restart from another process](resume_final.json) restored all ten groups exactly and matched the first 256-step update after four short updates, including gradient norm. The restart test forces the expensive eye path and uses a dummy monitor, while both full checks above run independently. It does not test new coordinate or covariance state.

One uninstrumented long block following another job in the same process showed a much slower reference rate, 14.41 s. It is in [the record](matrix_long.json). Its first two updates took about 10 s, then slowed. The cause is unresolved. I exclude it as a speedup argument. Both forecasts below use independent measured times of the candidate, including longer samples from a new seed. [Power and clock observations](time_budget.json)

## Clock

| Period | Updates | Seconds per update |
|---|---:|---:|
| Uniform before teaching | 768 | [1.087](final_start.json) |
| Shadow with teaching, cold fit priced separately | 1,732 | [1.176](final_learn.json) |
| Active before world self-consistency | 2,500 | [1.428](final_middle.json) |
| Active, 64, all losses | 7,500 | [1.502](stage_short.json), [1.545](holdout_short.json) |
| Active, 256, all losses | 3,125 | [6.803](stage_long.json), [6.663](holdout_long.json) |

The [ledger](ledger.py) uses arithmetic means over updates, avoiding the loss of infrequent teaching work with a median. The later samples use 48 and 20 observations of the respective update time. Each includes full periods crossing world boundaries. The charges for saves and diagnostics were measured in the warm-up run. The extra 49-way bootstrap, initial save and startup together cost about 42 s beyond routine update rates. All checks, including that overhead, cost 2,512 s. A 5% slowdown in training would bring the two estimates to **12 h 02 min and 12 h 04 min**. The estimate assumes the same hardware, a clear device, a warm compiler cache, no restart and no additional independent research jobs. [Numbers](time_budget.json)

## Integration

See the [handoff](INTEGRATION.md) for [validated.py](validated.py) on the checked staging package. That version also enables the later ordered state derivative. Its [recovery test](guarded_restart.json) passed separately. The full schedule in this table used the earlier derivative, so these figures are for reference. The selected combination is `frame+panel+pair+batch+nograd+memo+cast+sight` on top of the older full fast mode. The shim is opt-in and reversible. The parent configuration is first marked with the learner option, the extended provenance is recorded, and the training context replaces the direct use of the older options. The [restart exercise](restart.py) shows these steps in a separate process. Do not use its smoke configuration for an actual run. No file in the staged launcher or canonical package has been changed by this study.

The fast spatial code is specific to this Ampere device and layout. Keep the shape checks and remeasure after a hardware or model change. In particular, arbitrary new slots, cameras that move through six degrees of freedom, an action optimizer or a changed monitor need new validation. A saved camera history and a no-leak test for uncertainty are required before using the active-camera version. [Live camera evidence](../20261228_camera_world/GAZE.md)
