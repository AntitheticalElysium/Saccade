# Does far credit teach Mamba's writer in real training?

**For:** the user and Codex, to review before the run. 23 December. The user agreed to this test ("AP1.5 fine-tuned with replay, against the same fine-tune without it"), to run after the maze pilot. An experiment arm: `saccade/` does not change.

**Where we stand.** [The depth study](../20261223_mamba_write_depth/RESULTS.md): on frozen AP1.5, a writer that learned would cut next-reward error by 7% on top of what its memory gives today (2%). AP1.5's writer hardly learned. Codex proposes to let later errors correct old writes ([his study](../20261223_replay_credit/RESULTS.md)).

## 1. Claim, alternatives, controls

| Claim | What else could explain a gain | Control |
|---|---|---|
| Correcting old writes teaches the writer | More training | The other arm: same start, data, looks, noise, updates |
| | A higher learning rate | Both arms have it. Against AP1.5, the arm without far credit shows what the rate alone does |
| | The new writer merely suits a new reader | The model's own heads are read, no probe |
| A gain is worth having | It is paid for elsewhere | Pictures, ordinary Craftax rewards and endings, against the other arm |

**Ruled out before starting:** the canonical read divides by 1e-10 where the memory is empty, so its gradient there is huge and cancels itself. In real training the noise this leaves is under 0.1% of the writer's gradient (`empty.py`, two checkpoints). It isn't why the writer failed, and nothing canonical needs to change.

## 2. The mechanism: nothing is sampled

Codex's version keeps old inputs, picks 64 old writes and recomputes them. In our code it gets simpler. The table is a **sum** over past writes, carried between chunks as a plain tensor. So:

1. Ask for the gradient of the chunk's losses **at the table the chunk started from**. That is, exactly, the lesson for every earlier write of that world.
2. Keep what each write was computed from: two states of 256 numbers a step (44 MB for all 16 streams).
3. After the backward pass, one product over them sends the lesson to the writer's weights ([credit.py](credit.py), `teach`).

- **Every past write is credited**, not 64: no sampling, no noise from it, no extra setting.
- **What the agent stores and reads is unchanged**, as in life: old writes are not rewritten.
- **Checked:** two or three chunks with far credit give the writer the gradient of one long chunk, to 14 digits, over worlds of several lives starting anywhere. Without it, that gradient is 61 to 129% off ([test_credit.py](test_credit.py)).
- **Its limit:** it teaches the writer (value, address), not the three Mamba layers under it. The depth study's gains were measured with those layers frozen, so they don't need it.
- Precedent: Memformer (arXiv 2010.06891, 3.5) recomputes old writes in the backward pass, step by step because its memory is recurrent. Sparse Attentive Backtracking (arXiv 1809.03702) sends gradients to a few chosen past states.
- A life much longer than these worlds would need sampling again. Not now.

## 3. The run ([train.py](train.py))

AP1.5's last checkpoint, continued on its own streams, with its optimizer and moments, chunks of 256 steps, and the looks of the eye it serves. Two departures, the same in both arms:

- **The memory's learning rate is 1e-3, falling to 1e-4.** Our rule is that a fine-tune continues the optimizer. Here that would be 1e-5, a hundred times below the best rate in the fits: neither arm's writer would move, and the run would show nothing. All other weights do continue at 1e-5.
- **The next eye isn't taught.** Its lessons never reach the world's weights, and they cost time.

Worlds already under way at the start get far credit only for what they add from then on.

## 4. Can it see an effect?

The earlier fits gave the writer thousands of old steps per update. The joint run gives it about 1,000. At that rate, from AP1.5's own writer ([size.py](size.py), five fits each, thousandths of a nat saved against no added memory):

| Updates | Near credit | Whole past | Difference |
|---:|---:|---:|---:|
| 625 | +0.18 [−0.17, 0.57] | +1.00 [0.45, 1.63] | +0.82 [0.52, 1.20] |
| **1,250** | +1.72 [1.04, 2.51] | +4.40 [3.31, 5.60] | **+2.67 [2.12, 3.25]** |
| 2,500 | +4.22 [3.16, 5.37] | +5.87 [4.64, 7.27] | +1.66 [1.35, 1.99] |

**With scarce data, far credit matters more than my first fits said:** it teaches the writer about twice as fast. The gap then narrows, because near credit gets there too, later. The five fits' differences at 1,250 run from 1.8 to 4.2, all positive. These readers see a frozen model and only old steps, so they are the optimistic case.

## 5. What is read, and the rules, fixed now ([read.py](read.py))

144 DEV worlds, uniform looks, real history, the model's own forecast, steps 1,265 to 2,480 of each world. Intervals resample worlds.

1. **Main:** next-reward loss, far credit against near.
2. **Is it memory?** The same loss with the read switched off minus on, for AP1.5 and both arms.
3. **Cost:** pictures (the monitor's G1, both corpora), next reward and endings on 397 ordinary games.

| Outcome | What it means | Next, with the user |
|---|---|---|
| Main gain's interval above 0, no cost over 1% | Far credit works in real training | Discuss making it canonical for the next training |
| Same, with a cost over 1% | It works and something pays | Find what pays, before anything else |
| Interval includes 0, both arms better than AP1.5 | The low learning rate held the writer back, not reach | Discuss the memory's rate in the recipe |
| Interval includes 0, neither better | Neither lead explains it; the gain on a frozen model does not survive joint training | Stop and think: the addressed read is the next suspect |
| Interval below 0 | Far credit hurts | Drop it |

One seed: a result near a boundary is unresolved, not a verdict. DEV has been visited before; the FINAL worlds stay closed. None of this concerns the mazes, which have no hidden rules.

## 6. Order

`run.sh`: far credit, near credit, readings. About 2.4 h an arm. After the maze pilot.
