# Is layer 3 good enough for Mamba's writes? What teaches the writer?

**For:** the user and Codex. 23 December. AP1.5's last checkpoint, frozen, one seed of the world; small readers on 576 worlds, chosen on 72, tested on 144 (DEV, visited before). Five fits each, except that a writer's learning rate is chosen on the monitor worlds with one seed. Plan and controls: [PLAN.md](PLAN.md). Numbers: `results.json`, `rules.txt`, `gradients.json`, `dilution.json`.

Unit below: thousandths of a nat per step saved on the next-reward loss, against the same head without any past (98.28). 95% intervals resample test worlds.

## 1. Depth

It had never been tested. Codex compared a result at three layers with a prediction at six: two things changed at once.

| Written state (after a result) | Averaged as it is | Fixed random writer | Trained writer |
|---|---:|---:|---:|
| after 3 layers | +1.06 | +1.36 | **+6.84** [5.38, 8.49] |
| after 6 layers | +3.78 | +4.06 | **+7.37** [5.96, 9.02] |
| after 6 layers, Mamba's read switched off | +3.79 | +4.00 | **+7.18** [5.71, 8.86] |

- **With a trained writer, three layers keep about 93% of what six give.** Six against three: +0.53 [0.22, 0.86]; with the read off +0.34 [0.02, 0.65].
- **Without one, three layers are clearly worse:** +2.72 [2.09, 3.41] for six, with the read on or off.
- **It is depth, not an echo.** Switching the read off changes nothing in what layer 6 says of the rules (healing rule R² 0.93 and 0.93; layer 3: 0.72).
- The command after six layers does as well as the result after six (+7.06). After three it is much worse (+3.65): layer 3 has barely seen what the action will do.

So the approximation is fine **on the condition that its writer learns**.

**Read this with care (added the same evening):** all these gains belong to a small fresh reader wired straight to the forecast. AP1.5's real memory, trained for 1,250 updates, gave at most 1.4 ([rate.py](../20261223_writer_credit/PLAN.md), 4b). They say what is *in* the writes at each depth, not what Saccade would gain.

## 2. Did AP1.5's writer learn?

| | |
|---|---:|
| AP1.5's own memory, in its own forecast (read on against off) | +1.95 [1.04, 2.86], which flatters it: see below |
| Its own writes, given to a fresh reader on top of that | −0.18 [−0.69, +0.37] |
| A fixed random writer, on top of that | +1.36 [0.40, 2.44] |
| A trained writer, on top of that | +6.84 [5.38, 8.49] |

A fresh reader finds nothing more in what it wrote. A writer that learned would have given that reader several times as much, from the same layer.

**Corrected:** switching a read off also takes away what it says of any world. Against *another* world's earlier lives, AP1.5's own are worth only 0.38 ± 0.25 on later lives (its stored evaluation, `s1/memory.json`): barely resolved.

## 3. Reach of the credit (Codex's question)

His contrasts reproduce exactly from his files. Here, with the writer's learning rate chosen per arm:

| Trained writer after 3 layers, credited over | Saved |
|---|---:|
| the last 64 writes | +5.70 [4.42, 7.17] |
| the whole past | +6.84 [5.38, 8.49] |
| difference | +1.14 [0.78, 1.58] |

Recent credit alone gives about 83% (70% in his test, at one learning rate). **Reach is real and is the smaller part.**

**Replay can't be avoided by projecting at read time.** Storing the plain state credits every write for free, and gives +1.06 of 6.84 at three layers. The non-linear writer earns its place, so far credit needs old writes recomputed.

## 4. Why AP1.5's writer didn't learn, with recent credit for 25.6 M frames

| Idea | Reading | |
|---|---|---|
| The picture's loss drowns the outcomes' | Outcome losses give almost the whole of the writer's gradient; the picture's part is 40 to 170 times smaller | **Refuted** |
| Each lesson is scaled down by the size of the past | In the fits, scaling it down changes nothing: −0.15 [−0.42, +0.11] | **Refuted there** |
| Most lessons come when there is little to remember | The writer's gradient falls as age^−0.97 to age^−1.24 (the reader's: −0.02 to −0.21). At the last checkpoint the first 128 steps of a world carry 51% of it, the steps after 1,280 only 9% | **Open.** The fits train on old worlds only, so they can't test it |
| Its learning rate was too low | Best here 3e-3; AP1.5 used 1e-4 falling to 1e-5 | **Open** |

The writer's gradient is over 1,000 times smaller than the reader's at the first checkpoint and 30 to 70 times smaller later. Size alone matters little under AdamW, which rescales it. Direction does: between two halves of the data, the outcome losses' lessons for the writer agree at −0.4 to 0.7. It is a small sample (two streams of 4,608 steps a checkpoint), so this says noisy, not contradictory.

Writes sampled over the whole history would repair the third cause as well as the reach: their lesson doesn't shrink with age. That is an argument for Codex's proposal beyond the 1.14.

## What this does not show

- Frozen states: whether a world trained with replay gets this gain, or what it costs elsewhere, needs a joint run against the same run without replay.
- The fits average the whole past. Mamba's real read is addressed.
- Rewards under hidden rules are the only target. The mazes have none, so nothing here bears on the maze pilot.
