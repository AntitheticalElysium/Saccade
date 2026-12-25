# Does far credit teach Mamba's writer in real training?

**For:** the user and Codex, to review before the run. 23 December. The user agreed to this test ("AP1.5 fine-tuned with replay, against the same fine-tune without it"), to run after the maze pilot. An experiment arm: `saccade/` does not change.

**State, 23 December evening: ready, and I recommend holding it.** After Codex's audit ([his review](../20261223_writer_review/REVIEW.md)) I tested both rates and both credits on AP1.5's *real* memory (4b). There far credit is worth +0.39 [0.16, 0.64], about 0.4% of the loss, at the best rate, and nothing at the others. The small readers of 4 had promised seven times more. So most of the promised gain isn't held back by credit, and a joint run would spend about five hours of GPU to look for 0.4%. **Diagnosed since:** [20261223_memory_read](../20261223_memory_read/RESULTS.md). Learning what to store is the obstacle; storing surprises needs no far credit and saves 5 to 6, where far credit saves 1.4.

**Where we stand.** [The depth study](../20261223_mamba_write_depth/RESULTS.md): on frozen AP1.5, a writer that learned would cut next-reward error by 7% on top of what its memory gives today (2%). AP1.5's writer hardly learned. (That 7% was measured by a fresh reader wired straight to the forecast; see 4b.) Codex proposes to let later errors correct old writes ([his study](../20261223_replay_credit/RESULTS.md)).

## 1. Claim, alternatives, controls

| Claim | What else could explain a gain | Control |
|---|---|---|
| Correcting old writes teaches the writer | More training | The other arm: same start, data, looks, noise, updates |
| | A higher learning rate | Both arms have it. Against AP1.5, the arm without far credit shows what the rate alone does |
| | The new writer merely suits a new reader | The model's own heads are read, no probe |
| A gain is worth having | It is paid for elsewhere | Pictures, ordinary Craftax rewards and endings, against the other arm |

**Ruled out before starting:** the canonical read divides by 1e-10 where the memory is empty, so its gradient there is huge and cancels itself. In real training the noise this leaves is under 0.1% of the writer's gradient (`empty.py`, two checkpoints). It isn't why the writer failed, and nothing canonical needs to change.

**From Codex's audit, accepted:** the credit goes through the weights each write was made with (2); the guard for empty memories is in both arms (`credit.py`, `forward`); a run carries an identity and is never mistaken for another; three questions are judged apart (5); equal arms would not prove the rate was to blame, since both also train longer. **Not accepted:** the high rate on the value path alone (4b).

## 2. The mechanism: nothing is sampled

Codex's version keeps old inputs, picks 64 old writes and recomputes them. In our code it gets simpler. The table is a **sum** over past writes, carried between chunks as a plain tensor. So:

1. Ask for the gradient of the chunk's losses **at the table the chunk started from**. That is, exactly, the lesson for every earlier write of that world.
2. Keep what each write was computed from: two states of 256 numbers a step (44 MB for all 16 streams), and the writer's weights at each update a world still remembers (about ten).
3. After the backward pass, one product over them sends the lesson to the writer's weights, through the weights each write was made with ([credit.py](credit.py), `teach`). My first version used today's weights, which Codex measured to be 22% off at a rate of 1e-3.

- **Every past write is credited**, not 64: no sampling, no noise from it, no extra setting.
- **What the agent stores and reads is unchanged**, as in life: old writes are not rewritten.
- **Checked:** two to eight chunks with far credit give the writer the gradient of one long pass, to 12 digits or better, with its weights fixed or changing between chunks, over worlds of several lives starting anywhere. Without it, that gradient is 51 to 133% off ([test_credit.py](test_credit.py)).
- **Its limit:** it teaches the writer (value, address), not the three Mamba layers under it. The depth study's gains were measured with those layers frozen, so they don't need it.
- Precedent: Memformer (arXiv 2010.06891, 3.5) recomputes old writes in the backward pass, step by step because its memory is recurrent. Sparse Attentive Backtracking (arXiv 1809.03702) sends gradients to a few chosen past states.
- A life much longer than these worlds would need sampling again. Not now.

## 3. The run ([train.py](train.py))

AP1.5's last checkpoint, continued on its own streams, with its optimizer and moments, chunks of 256 steps, and the looks of the eye it serves. Two departures, the same in both arms:

- **The memory's learning rate is 1e-3, falling to 1e-4.** Our rule is that a fine-tune continues the optimizer. At that rate, 1e-5, far credit is worth +0.04 [−0.02, 0.09] in 4b: nothing to see. All other weights do continue at 1e-5.
- **The next eye isn't taught.** Its lessons never reach the world's weights, and they cost time.

Worlds already under way at the start get far credit only for what they add from then on. **Tried on the GPU for six updates:** the first is identical in both arms, far credit adds no measurable time (6.7 s an update either way), peak memory 3.56 GB.

## 4. Can it see an effect?

The earlier fits gave the writer thousands of old steps per update. The joint run gives it about 1,000. At that rate, from AP1.5's own writer ([size.py](size.py), five fits each, thousandths of a nat saved against no added memory):

| Updates | Near credit | Whole past | Difference |
|---:|---:|---:|---:|
| 625 | +0.18 [−0.17, 0.57] | +1.00 [0.45, 1.63] | +0.82 [0.52, 1.20] |
| **1,250** | +1.72 [1.04, 2.51] | +4.40 [3.31, 5.60] | **+2.67 [2.12, 3.25]** |
| 2,500 | +4.22 [3.16, 5.37] | +5.87 [4.64, 7.27] | +1.66 [1.35, 1.99] |

**With scarce data, far credit matters more than my first fits said:** it teaches the writer about twice as fast. The gap then narrows, because near credit gets there too, later. The five fits' differences at 1,250 run from 1.8 to 4.2, all positive. These readers see a frozen model and only old steps, so they are the optimistic case. **4b shows how optimistic.**

## 4b. The same on AP1.5's real memory ([rate.py](rate.py), after Codex's audit)

His objection was right: 4 trains a fresh reader with a fresh optimizer. Here it is AP1.5's own memory (its addressed read, its optimizer history), through its own upper Mamba layers and heads, on the run's real 1,250 chunks, under the trainer's outcome losses. All else is frozen. One fit each, judged on the 72 MONITOR worlds. Next-reward loss saved late in a world, thousandths of a nat, of 105:

| Rate, on which weights | Near credit | Far credit | Difference |
|---|---:|---:|---:|
| 1e-5, whole memory (the recipe's end) | +0.23 [−0.05, 0.50] | +0.26 [−0.01, 0.53] | +0.04 [−0.02, 0.09] |
| 3e-4, value path | +0.31 [0.07, 0.55] | +0.30 [0.05, 0.56] | −0.01 [−0.11, 0.08] |
| 3e-4, whole memory | +0.88 [0.47, 1.32] | +1.04 [0.63, 1.48] | +0.16 [0.03, 0.30] |
| 1e-3, value path (Codex's preference) | +0.29 [0.03, 0.55] | +0.17 [−0.19, 0.52] | −0.12 [−0.29, 0.04] |
| **1e-3, whole memory** | **+0.97 [0.51, 1.49]** | **+1.36 [0.90, 1.85]** | **+0.39 [0.16, 0.64]** |

- **The whole memory must learn, not the writer alone.** Teaching the writer while its reader stands still gives almost nothing, at either rate.
- **Codex's worry about instability is real but passes:** at 1e-3 both arms are no better, or worse, at 125 updates, and best at 1,250. His 48 updates saw only the dip.
- **Ordinary games don't suffer:** 0.7 to 1.2% better in every fit of the whole memory.
- **Far credit is worth little here,** and what training the memory gives in all (1.4, or 1.3%) is far below the small readers' 4.4 at the same length.

**What that points to, not yet shown.** The same writes, read by a small fresh reader, gave several times more. That reader differs from the real one in three ways: it takes the plain average of the whole past instead of an addressed read; its input is rescaled so that differences between worlds stand out; and it feeds the forecast directly instead of passing through three Mamba layers. One of these is where the gain is lost. The same cheap test can tell which.

## 5. What is read, and the rules, fixed now ([read.py](read.py))

144 DEV worlds, uniform looks, real history, the model's own forecast, steps 1,265 to 2,480 of each world. Intervals resample worlds.

1. **Main:** next-reward loss, far credit against near.
2. **Is it memory?** Its own world's past against another world's at the same step, and against this life alone. Not against an empty memory: the model never meets one late in a world, so that flatters any memory.
3. **Cost,** against the other arm *and* against AP1.5: pictures (the monitor's G1, both corpora), next reward and endings on 397 ordinary games, endings on the test worlds.
4. **How often the looks differ** between the arms: the same eye sees two worlds that drift apart.

`test_read.py` sets the report Codex's traps (other rewards in one arm, a missing number, both arms damaged, a memory that hurts): each changes an answer or stops it.

| Outcome | What it means | Next, with the user |
|---|---|---|
| Main gain's interval above 0, no cost over 1% | Far credit works in real training | Discuss making it canonical for the next training |
| Same, with a cost over 1% | It works and something pays | Find what pays, before anything else |
| Interval includes 0, both arms better than AP1.5 | Reach isn't what held it back. The rate or the longer training may be: a continuation at the old rate would be needed to tell (Codex) | Discuss the memory's rate in the recipe |
| Interval includes 0, neither better | Neither lead explains it; the gain on a frozen model does not survive joint training | Stop and think: the addressed read is the next suspect |
| Interval below 0 | Far credit hurts | Drop it |

One seed: a result near a boundary is unresolved, not a verdict. DEV has been visited before; the FINAL worlds stay closed. None of this concerns the mazes, which have no hidden rules.

## 6. Order

`run.sh`: far credit, near credit, readings. About 2.4 h an arm. After the maze pilot.
