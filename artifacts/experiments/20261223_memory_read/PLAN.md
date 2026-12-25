# Where is the memory's information lost?

**For:** the user and Codex. 23 December, written before the fits. The user asked to conclude this investigation before the maze pilot.

**Where we stand.** [On AP1.5's real memory](../20261223_writer_credit/PLAN.md) (4b), 1,250 updates of the whole memory save at most 1.4 thousandths of a nat of next-reward loss. A small fresh reader of the same writes saved 4.4 at the same length. So the writes can hold it, and the agent's own path doesn't get it out.

**What AP1.5's read receives** (72 held-out worlds, steps 1,265 to 2,480): 97% of the writes sit at one of the eight addresses, while 62% of the questions go to another, which holds 0.1% of them. The recalled vector has a size of 16; five channels carry nearly all of it. The median channel is 0.03, and differs between worlds by 0.01.

## The walk

Same rig as `rate.py`: AP1.5's own memory, optimizer history, upper layers and heads, the run's real chunks, the trainer's losses, far credit, 1e-3 on the whole memory. A **fresh reader**, always the same shape (one hidden layer of 64, silent at the start), is added beside the real one. Only what it is given and where it speaks change:

| Suspect | Changed | If it is the cause |
|---|---|---|
| The addresses | It gets the answer to the real question, or the plain average of the whole past | The average wins, everything else equal |
| The scale | Raw, or each channel in units of its own variation (mean and spread measured once, on training chunks, before the first update) | Scaled wins |
| The way through the layers | It speaks before layer 4 (as the real one), after the last layer, or straight to the reward forecast | Later wins |
| Nothing: any fresh reader helps | The same reader given no memory, at every place | It does as well |

**Judged by** next-reward loss late in 72 held-out MONITOR worlds, and by the same with **another world's memory** at the same step: what is specific to this world. DEV stays for confirming whatever is found. One fit each; the finding is repeated with other seeds before it is believed.

Each outcome rules something out: equal arms along a row clear that suspect. If no arm comes near 4.4, the difference lies in the losses or the data, not in the reading.

## Second part, added after the walk

No reader came near 4.4, so by the rule above the difference is in the lessons or the data. Four differences remained between the small readers and real training. Each is changed alone:

| Suspect | Test |
|---|---|
| Other losses share the update | The same arms, taught by the next reward alone, at every step or only late in persistent worlds |
| Old writes come from old versions of the writer | The past written again by the present writer before every chunk |
| The units | Each channel measured among old worlds only, as the small readers had it |
| The order: eight worlds side by side for many updates, against moments drawn from hundreds | `order.py`: the same late steps of the same 1,000 worlds in both orders |

**And a way out, if learning what to store is the obstacle.** What a world's past can say about its rules is the sum of what the agent failed to foresee: to first order, the sum of the gradients of its forecast loss is all the evidence there is for correcting a forecast. A surprise is known at the next step. So it needs no lesson from the future.

| Claim | What else could explain it | Control |
|---|---|---|
| Storing surprises makes long credit unnecessary (`surprise.py`, the small reader, no writer trained) | Any fixed vector would do | The state itself; what was expected |
| | Counting outcomes is enough | The outcome itself |
| It holds on Saccade's own path, under all its losses, with credit inside the chunk only (`real.py`) | The new reader alone helps | The same reader with nothing to read |

**Rule:** three fits each. It counts if surprise beats every control on Saccade's own path, in every fit.

## Third part, added before `confirm.py`

What would break it: the one-step predictor was taught beforehand (so: learn it along the way, from nothing); it only works beside the old memory (so: alone); it was judged on worlds used all day (so: the 144 DEV worlds, with rewards further ahead and endings, and the worlds sorted by rule).

## Fourth part: which job does surprise have? (the user's question, 23 December, evening)

*Is surprise the thing stored, a cue that retrieves similar situations, or part of a stored belief beside the context?* The literature gives it four jobs. Two questions, on the CPU, with fixed vectors and the same small reader for each (`roles.py`):

**A. "What is this world like?"** (the next reward, late in a world, forecast from the state after layer 3)

| Job | What the reader gets |
|---|---|
| Content: evidence about the context | The sum of outcome surprises |
| Gate: surprising moments are stored more strongly | The average state, weighted by how surprising its outcome was |
| Part of the record: belief and surprise together | The average state and the sum of surprises |
| Cue: a surprise now retrieves similar past surprises | What followed them |
| Bound to its situation | The surprises met in situations like the present one; the states that followed them |

**B. "What did I see?"** From one stored moment, was there water, a tree, coal, iron, a table in view? Asked of the state and of the surprise, apart for things that had *just come into view* and things *already in view* for five steps.

| Outcome | What it means |
|---|---|
| The sum wins A and fails B, the state the reverse | Two different contents for two different questions: neither replaces the other |
| Surprise answers B as well as the state | The state need not be stored |
| Binding to the situation beats the plain sum in A | The memory of rules needs addresses |
