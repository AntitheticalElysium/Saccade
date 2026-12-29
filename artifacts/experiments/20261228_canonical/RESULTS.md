# The last AP1's agent, Mamba's rounds and the motor around the look become canonical

**For:** the user and Codex. 28 December 2026. The user: "make the changes we discussed canonical. So the motor-eye-motor, the mamba chaining".

## What `saccade/` was missing
Nothing of the last AP1 (Codex, [20261227_ap1_shared](../20261227_ap1_shared/RESULTS.md)) was there. It ran from a package of its own, and `saccade/` still held the memory of 22 December, where the denoiser and Mamba each had a key and a way of asking of their own. Mamba can't chain on that memory, so the whole of it came in:

| | From | Now in |
|---|---|---|
| One key made of fields, one way of asking, for everyone | [20261225_grown_together](../20261225_grown_together/PLAN.md) | `saccade/asking.py`, `saccade/model.py` |
| What came of each moment, how it surprised, and the command carried out | the same; Codex, 20261227_ap1_shared | `PlaceMemory.organs`, `settle` |
| The codes' spread updated only once every stream has finished; what Mamba may ask renewed every 64 frames | Codex, 20261227_ap1_shared | `Fields.publish`, `train.believed` |
| Codex's eight speed options, patched in at run time until now | Codex, [20261226_query_speed](../20261226_query_speed/RESULTS.md) | plain code: `asking.Form`, `asking.Recall`, `fused.Split`, `fused.Windows`, `gaze_rollout.py` |
| **Mamba asks in three rounds** | [20261227_ap16_mazes](../20261227_ap16_mazes/PLAN.md) | `model.Recollection`; `memory.asking.mamba.layers` |
| **The motor: four layers, the look, four layers** | Codex, [20261227_aw1_refinement](../20261227_aw1_refinement/RESULTS.md), `split` | `saccade/motor.py` |
| How it learns by watching (AW1) | the same | `motor.Watcher`, `python -m saccade.train aw1 SEED` |
| The agent living by all of it | Codex's player, the same | `saccade/live.py` |

**Left out:** the eye isn't told what the motor means to do. It moved 88.5% of the looks and gained nothing.

**What this changes for older agents.** They run from the code of their own run: AP1.5 from commit b18143be, the last AP1 from its package. Without the rounds (`layers: [3]`) and with its weights renamed, the last AP1 also runs here; that is how the checks below were made. A training from scratch won't start from the weights that Codex's did: the numbers are drawn in another order.

## Is it the same agent?
**Yes.** [parity.py](parity.py) takes the last AP1 where it stopped and computes its very next update twice: by its own package with the options it ran with, and by `saccade/`.

| | 64 steps | 256 steps |
|---|---|---|
| The 17 losses | the same to the last bit | the same to the last bit |
| All that is filed and written in memory, all that is carried on, the codes' spread | the same to the last bit | the same to the last bit |
| The eye's looks, and its lessons | the same to the last bit | the looks are the same; the lessons differ by 0.02% |
| The gradient of every weight, together | 0.03% apart | 1.0% apart |
| ... and the package against itself, run twice | 0.02% apart | 2.1% apart |
| Peak memory | 3.59 GiB both | 3.26 and 3.28 GiB |

The card adds numbers up in a varying order in the backward pass, so not even the package repeats its own gradient.

## Is it the same motor?
**Yes.** [play.py](play.py), with Codex's trained motor (`split`) and world:
- **Its recorded games, commands and looks imposed** (256 games, 51,897 commands; every reward and death reproduced): the commands drawn there cost this motor 1.054 nats, and the entropy of its own odds is 1.058. Difference −0.004 [−0.012, +0.004]: it gives them the odds they were drawn with.
- **The same 256 starts, played freely:** 9.93 rewards per game [9.57, 10.32], against 9.68 [9.26, 10.09]. Paired difference +0.25 [−0.29, +0.79].
- **What it learns from** is the same: the commands to copy agree on all 658,941 steps of 1,800 lives.

One thing differs on purpose. Codex's player offers 8,192 memories where a lesson offered 5,120, and left the weight of "nothing" as it was. Here "nothing" counts as in a lesson, however many memories are offered.

## What it costs
[speed.py](speed.py), from fresh weights, with three rounds for Mamba:

| | Per update | Peak memory |
|---|---:|---:|
| AP1, 64 steps | 1.46 s | 3.5 GiB |
| AP1, 256 steps | 7.2 s | 3.3 GiB |
| AW1, 64 steps, the motor watching 8 streams | 2.1 s | 2.3 GiB |

Memories were nearly empty, so a whole run is slower: the last AP1 took 14 h 21 min, checks included.

## Tests
All 119 tests of `saccade/` pass, in parts. New ones cover the rounds (a later one hears the earlier ones; a 256-step chunk equals four of 64; the eye's compiled Mamba equals the trainer's) and the motor (its thought never sees the look; nothing comes from later frames or from the lesson; a life lived step by step gives the training pass's answers within 6%; the world trains to the last bit as if nobody watched; an interrupted watching goes
on exactly). They caught two mistakes of mine on the way: a gradient from the motor into the shared key, and the weight of "nothing" above.
Both evaluation programs ran on the real agent ([convert.py](convert.py)), on a few worlds: another world's memory costs 0.020 nats there, against 0.022 on Codex's full panel.

## Not shown
- **What the three rounds bring.** They have trained nowhere yet. The checks above use one, because the last AP1 had one.
- **AW1 from this code** has run for a few updates only.
- **A second life in the same world:** `live.py` plays one life.
