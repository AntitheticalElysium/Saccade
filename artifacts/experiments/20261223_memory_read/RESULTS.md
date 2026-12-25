# Why Mamba's memory learned so little, and what to store instead

**For:** the user and Codex. 23 December. AP1.5 frozen except for its associative memory (145,000 weights), on the 1,250 chunks a continuation would see. Fits are judged on 72 MONITOR worlds, then confirmed on the 144 DEV worlds. Plan, controls and rules, in the order they were written: [PLAN.md](PLAN.md).

Unit: thousandths of a nat of next-reward loss saved late in a world, against AP1.5 (105.2 on MONITOR, 101.4 on DEV). 95% intervals resample worlds.

## The answer

**Mamba's memory fails because it must learn *what to store* from how useful it later proves. That lesson is faint, mixed with others and correlated in time, and far credit repairs only a small part of it.** Storing what the agent *failed to foresee* removes the problem: a surprise is known at the very next step, so there is no long credit to assign.

| On Saccade's own path, under all its outcome losses, credit inside the chunk only | Saved, three fits | |
|---|---|---|
| A new reader with nothing to read | 1.2, 1.3, 1.2 | |
| The state after each step | 2.9, 3.2, 3.1 | no writer |
| The outcome itself | 2.9, 3.4, 3.6 | no writer |
| Surprise about the next state | 3.9, 4.2, 4.1 | no writer |
| **Surprise about the outcome** | **5.2, 5.1, 5.0** | no writer |
| *For comparison: AP1.5's memory with far credit, best rate* | *1.4* | *learned writer* |

## 1. What it was not

`walk.py`, `walk.json`; one fit each. A fresh reader of fixed shape beside the real one, changing one thing at a time.

- **Not the addresses, though they have collapsed.** 97% of AP1.5's writes sit at one of the eight addresses, and 62% of the questions go to another. Yet the plain average of the whole past does no better than the addressed read.
- **Not the scale.** Five channels of 256 carry nearly all of what is read. Putting each channel in its own units doesn't rescue it: the best arm of the walk before layer 4 was a second reader of the real question, *unscaled* (3.3).
- **Not the three Mamba layers after the read.** Even wired straight to the forecast, the scaled average saves 3.6, and the same reader with no memory 2.9.

These are single fits, and such fits differ by about one unit. They clear a suspect of being *the* cause of a gap of three to five units, not of playing any part.

## 2. What it was

| Difference between the small readers and real training | Reading |
|---|---|
| **The next reward shares its updates with the other outcome losses** | Taught by the next reward alone, the real reader saves 3.0 instead of 1.4, and the direct one 5.4 instead of 3.6. What is specific to the world (against another world's memory) goes from 1.2 to 2.9, and from 4.9 to 5.8. One fit each |
| **Neighbouring updates see the same few worlds** | The same steps of the same 1,000 worlds: 1.1 [0.6, 1.8] in the stream's order, 2.9 [2.1, 3.8] shuffled (`order.py`, three fits). One shuffled fit jumped to 5.3: writer and reader each wait for the other |
| **Old writes were made by older versions of the writer** | Rewriting the past with the present writer: 2.8 instead of 1.5. One fit, and not seen with other units: weak evidence |
| Units measured on old worlds | No effect |

**Our earlier small readers had none of these three handicaps.** That is why they promised 4 to 7.

## 3. Surprise needs no long credit

*To first order, everything a world's past can say about how to correct a forecast is the sum of the gradients of the forecast's loss: the sum of its surprises.* A state carries that only indirectly, and a learned writer has to discover it.

**What is stored** (`real.py`): after layer 3, before any memory is read, a small predictor guesses what the command will bring. The step's outcome gives its error at once, as a gradient on the command's state: 256 numbers. The memory keeps their sum over the world's life. The reader gets the sum divided by the square root of the count, so an ordinary world reads as noise of constant size, and a rule that differs stands out more as evidence grows.

**Each lesson is now local:** the predictor learns from the very next step, the reader when it reads. The forecast is made *before* the memory is read, so its surprises don't fade as the memory learns to correct them (the weakness Titans reports for surprise measured against the memory itself).

**In the small reader, in the hard order, with no writer** (`surprise.py`): outcome surprise 7.4 [5.7, 9.2], surprise about the state 3.9, the state 1.4, what was expected 1.2. A writer credited over the whole past: 1.1. Codex had seen a first sign of this (+6.9 for the mean signed error, 20261223_world_identity).

## 4. Trying to break it (DEV, two fits averaged)

| | Next reward | Rewards 2 to 8 ahead | Worlds better |
|---|---|---|---:|
| Nothing to read | +1.4 [1.0, 1.8] | +0.4 [0.2, 0.5] | 76% |
| **Outcome surprise, beside the old memory** | **+5.8 [4.6, 7.1]** | **+2.7 [2.2, 3.3]** | 89% |
| **Alone, the old memory emptied** | **+6.0 [4.8, 7.3]** | **+2.7 [2.1, 3.3]** | 89% |
| The predictor starts from nothing and learns along the way | +4.5 [3.3, 5.9] | +2.6 [2.1, 3.2] | 75% |

- **It replaces the old memory.** Emptying that one costs nothing.
- **It is about this world.** Another world's sum costs 13.3 on average. AP1.5's own memory, swapped the same way, costs 0.1: it knew almost nothing about its world.
- **It knows how fast this world heals:** borrowing hurts most when healing speeds differ (+8.8 [5.1, 12.5] per standard deviation of the difference, `rules.py`). Zombie damage is at the edge (+2.5 [0.1, 5.1]), the other rules are not resolved, and it is not the player's clumsiness (−2.0 [−4.2, 0.7]).
- **It helps with age:** nothing in the first 250 steps, 3.4 by 250 to 625, 5.8 after 1,265.
- **Ordinary games** improve by 1.2 to 1.4%, as with the empty reader. Endings: no change resolved.

## 5. The brain, and earlier work

- **The brain doesn't send a late lesson back to an old memory's encoding.** The traces that let a later signal change a synapse last seconds ([Gerstner et al. 2018](https://arxiv.org/abs/1801.05219)). Replay revisits experiences, which is another matter.
- **It splits the work:** slow, general knowledge, and fast specifics of what was lived ([Kumaran, Hassabis & McClelland 2016](https://doi.org/10.1016/j.tics.2016.05.004)). Novelty is proposed to control what enters long-term memory ([Lisman & Grace 2005](https://doi.org/10.1016/j.neuron.2005.05.002)), and broken predictions shift the hippocampus towards encoding ([Bein et al. 2020](https://doi.org/10.1038/s41467-020-17287-1)).
- **Against too literal a reading:** the hippocampus responds to mismatches with *specific* memories; mismatches with general knowledge engage other networks ([PNAS 2025](https://doi.org/10.1073/pnas.2503535122)). Our surprise is of the second kind. The brain supports the principle, not this wiring.
- **MERLIN** ([2018](https://arxiv.org/abs/1803.10760)) met the same wall: memories taught by later reward fail once the delay exceeds the training window; longer windows helped on some tasks and never caught up. Its way out was also to form memories by prediction. It stores the state after correction; we store the correction.
- **CAVIA** ([2019](https://arxiv.org/abs/1810.03642)) adapts to a new task by gradient steps on a small context vector alone: our sum is that, kept as a memory. **Delta-rule fast weights** ([Schlag et al. 2021](https://arxiv.org/abs/2102.11174)) and **Titans** ([2025](https://arxiv.org/abs/2501.00663)) also write errors, measured against the memory itself.
- I found no work that keeps the sum of a world model's own outcome surprises as its memory of a world. That is an absence in a short search, not proof.

## 6. What this does not show

- **No joint training.** Perception, the denoiser and the upper layers were frozen. What it does to pictures is unmeasured. AP1.5 is one seed.
- **A world's rules, not its events.** The sum answers "what is this world like?". "Where did I see it?" stays with the memory of places, which works.
- **No addresses.** One sum per world was enough here. Rules that depend on the situation may need them.
- **Rules that change within a life** would need forgetting: the sum weighs all evidence equally.
- **Outcomes only, for the best result.** Surprise about the next state is more general (it covers whatever is seen) and saves less here. The two together are untested.
- One predictor and one reader size, not tuned.

## 7. What I propose

1. **Replace what Mamba's memory stores: surprise instead of a learned code.** One small predictor comes in; the value projection and any need for replay go out. The store, the place memory and the read before layer 4 stay.
2. **Hold the far-credit fine-tune.** The mechanism is exact and stays available, but it treats the symptom.
3. **Next test, for the user to decide:** AP1.5 fine-tuned jointly with this memory, against the same fine-tune with nothing to read, judged as already written in [20261223_writer_credit](../20261223_writer_credit/PLAN.md), pictures included.

To reproduce, from the repository root with `MAMBA_DETERMINISTIC=1`: `20261223_writer_credit/rate.py states`, then `walk.py`, `order.py states`, `order.py fits`, `surprise.py`, `real.py`, `confirm.py`, `rules.py` (`PYTHONPATH=.:artifacts/experiments/20261223_memory_read`).

## 8. Which job does surprise have? (the user's question; `roles.py`, on the CPU)

**Correction to the wording above.** The sum of surprises is not a memory of what happened. It is evidence about the *context*: what kind of world this is. That is the brain's use of it too. Calling it "the memory" hid the difference.

### Four jobs, side by side

The next reward, forecast from the state after layer 3 without AP1.5's upper layers; the same small reader; 1,000 training worlds, 72 held out; three fits each. Loss without memory: 156.8.

| What the reader gets | Saved | |
|---|---:|---|
| The average state | +0.7 [−0.7, 2.1] | no surprise |
| **Cue:** what followed past surprises like the last one | +2.0 [0.4, 3.5] | |
| **Gate:** the state, stored more strongly when its outcome surprised | +4.3 [2.0, 6.6] | |
| **Content:** the sum of surprises | +6.6 [4.4, 8.8] | |
| Content, and the average state beside it | +6.3 [3.9, 8.7] | the state adds nothing here |
| **Bound:** the surprises met in situations like this one | +7.6 [5.1, 10.2] | |
| **Content and bound together** | **+9.0 [6.2, 12.2]** | binding adds +2.5 [1.3, 3.8] |

*Situations like this one:* cosine similarity of the command's state after layer 3, one fixed sharpness, not tuned.

**Corrected after [Codex's audit](../20261223_context_review/AUDIT.md).** The first version centred situations on the average of the *whole* world, future included, and read one step earlier than the running model does. Both are fixed: changing only the future now changes no read. The numbers above are the corrected ones; the largest move was 0.2, and binding adds +2.5 instead of +2.4. He also notes that the cue, the gate and the content differ in more than their role, so the table ranks these versions, not the roles themselves.

### What surprise cannot do

One stored moment, a linear reader, 24 held-out worlds: was there water, a tree, coal, iron, a crafting table in view? (0.5 is chance, 1 is always right.)

| Stored | It had just appeared | It had been in view for a while |
|---|---:|---:|
| The state | 0.65 | 0.78 |
| Surprise about the state | 0.63 | 0.68 |
| Surprise about the outcome | **0.51** | **0.52** |
| The same, its direction alone | 0.58 | 0.69 |

**So neither replaces the other,** but the split is softer than I first wrote: scaled to its direction, the outcome's surprise does carry some of the scene (Codex: 0.60 and 0.70), because it is computed from the state before the outcome. What it cannot carry is what was *new* in the image. Surprise about the state keeps what is new and drops part of what was expected.

### Does it generalise beyond changed rules?

- **Not limited to changed rules.** On DEV, against the empty reader, it saves about as much in worlds where healing is standard (4.1 [2.8, 5.7], 78 worlds) as where it is not (5.2 [3.6, 6.8], 66 worlds): general knowledge leaves the question open, so "this one is normal" is information too.
- **It covers anything stable that general knowledge leaves open:** for a rover, how much this ground slips, a worn wheel, a tired battery.
- **It does not cover** events, places or objects, nor anything where every situation is alike and already known.
- **Not shown:** contexts that *change*. The sum weighs all evidence equally. From sand to rock, old evidence would mislead it. Binding to the situation helps when the change can be seen; a hidden change needs a new context. None of our data has one.

### What the literature says about each job

| Job | Evidence |
|---|---|
| **Surprise shifts the context** | Prediction error is both a learning signal and "a segmentation signal indicating when a new latent cause is active" ([Gershman et al. 2017](https://doi.org/10.7554/eLife.23763), read in the parts on prediction error). Reward surprises create event boundaries ([Rouhani et al. 2020](https://doi.org/10.1016/j.cognition.2020.104269)). A sustained surprise shifts the state feedback is tied to; a one-off does so briefly ([Razmi & Nassar 2022](https://doi.org/10.1523/JNEUROSCI.0387-21.2022)). In motor learning, inferring the context governs the creation, updating and expression of memories ([Heald et al. 2021](https://doi.org/10.1038/s41586-021-04129-3)) |
| **Context is a belief** | Place cells remap with the *inferred* hidden state ([Sanders et al. 2020](https://doi.org/10.7554/eLife.51140)); mice need the ventral hippocampus to infer it ([2024](https://doi.org/10.1126/science.adq5874)) |
| **Surprise gates storage** | Larger reward surprises, better remembered items, by a mechanism apart from learning the reward ([Rouhani et al. 2018](https://doi.org/10.1037/xlm0000518)) |
| **Surprise as a retrieval cue: mixed** | A network that learns when to retrieve does so when *uncertain*, before the outcome ([Lu et al. 2022](https://doi.org/10.7554/eLife.74445), read in part). Relevant past events are reactivated at event boundaries ([Hahamy et al. 2023](https://doi.org/10.1038/s41593-023-01331-6)). But a broken prediction itself shifts the hippocampus from retrieving towards storing ([Bein et al. 2020](https://doi.org/10.1038/s41467-020-17287-1)) |

Abstracts only, unless marked.

### What MERLIN does (paper and methods, read in depth)

- **It stores the belief with the surprise absorbed.** Before each step it predicts a distribution over the next state; what it sees gives a correction, *added to* that prediction; the result is stored. Every step is kept, unweighted: surprise is no gate and no cue.
- **It adds what came next.** Each row also gets a fading sum of the states that followed. From that part alone, the later reward of an object could be read with 93% accuracy; removing it hurt.
- **One store, two askers.** The predictor asks with keys from its recurrent state, the policy with its own. Shown an object in a glass box, the policy recalled the moment it had seen that object, longer ago than its training window.

## 9. One store, three questions (proposal)

Each step writes one row: **where and when**, **what was there** (the belief after seeing), **what surprised**.

| Who asks | By | Gets | State |
|---|---|---|---|
| The denoiser | place | what was there | works today |
| Mamba | situation, and the world as a whole | what surprised: the context | this study |
| **The goal, later** | **what** | **where**, or "never seen" | before a motor |

**The goal's question uses *what was there*, not the surprise.** It is the denoiser's question turned round, over the same rows: from the thing to the place. A small learned reader already finds a known object 80 to 92% of the time from stored patches ([object test](../20261223_maze_object_test/RESULTS.md)). The question itself would come from the belief that holds the instruction, as MERLIN's policy does it, and as the prefrontal cortex is thought to use the current context to retrieve ([Eichenbaum 2017](https://doi.org/10.1038/nrn.2017.74)).

**Surprise serves the goal in two other ways:** bound to its row, it says what happened there ("this ground slipped"); as context, it says what going there will be like now.
