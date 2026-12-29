# Would Mamba gain from asking its memory again, once it has heard the answer?

**For:** the user and Codex. 27 December 2026. The question, the rivals and the marks are in [PLAN.md](PLAN.md), written before the results. The agent wasn't touched, and nothing ran on the graphics card.

## In short

1. **Mamba has never been able to follow up on what it recalled,** neither in the same step nor in later ones.
2. **One round was a choice for simplicity, then a mistake.** Nothing in principle speaks against more.
3. **For the next reward, in Craftax, there is no sign that asking again helps.** Those forecasts mostly need one fact: what happened last time.
4. **Elsewhere it does help, where recalled things must be compared or followed up.** Our denoiser already chains for that reason.
5. **So:** localisation needs rounds anyway, and they cost little. Mamba's other questions can use them, but nobody should expect better AP1 forecasts from it.

## 1. Why there was only one round

- **18 December:** we compared a read inside every layer with a single read in the middle of the stack. Both train in one pass. I recommended the single one: less code, and enough in the papers I had read, though in one of them (Flamingo) a read in every layer did best.
- **25 December:** the plan for one way of asking kept it, because depth would come for free: "what was recalled is in the belief, and the belief asks again at the next step".
- **It never did.** The question is formed in Mamba's first three layers, and the answers enter above them. `hears.py`, on the maze agent: with two entirely different pasts, the question is the same to the last bit, while the belief changes ([hears.txt](hears.txt)). Codex had noted on 26 December that "its lower-layer requests cannot
  receive feedback from the answer" ([FOCUS.md](../20261226_query_speed/FOCUS.md)). Nobody drew the consequence.
- **A question formed higher up would hear them,** those of this step and of the steps before.

## 2. Would a second round help to foresee the next reward?

**No sign of it.** (`rounds.py`, [readings.txt](readings.txt).) The finished Craftax agent, frozen; its 144 held-out worlds: 84 to fit, 12 to stop, 48 read once. Four more questions before the sixth layer, whose answers correct the forecast through a small network. Late in a world, in thousandths of a nat (the agent's loss there is 95.5):

| Reader | What it gains on the agent |
|---|---:|
| **Follow-up:** its questions have heard the first answers | +0.19 [−0.31, +0.71] |
| **Deaf:** the same questions, formed without them | −0.50 [−1.19, +0.14] |
| **No memory:** a second look at the belief, no question at all | **+0.79** [+0.10, +1.49] |

- **By the letter, my claim stands:** follow-up beats deaf by 0.69 [0.29, 1.11]. **But it isn't recall.** With another world's memory the follow-up reader does just as well (its own is worth −0.03 [−0.29, +0.23]). One pair of readers out of three makes nearly all of the difference (1.86, −0.02, 0.23). And the reader without memory beats both.
- **So the second rival holds:** what there was to gain lay in the belief. The agent's first four questions already get out of the past what a reader of this size can use for the next reward.
- *One faint exception:* at wakings that pay, its own memory is worth 5.7 [1.0, 12.3] to the follow-up reader. One of eight groups, so it may be chance.

**How weak is this test?** Weak enough that a small gain could hide. The readers with questions learned their 84 worlds by heart within 75 to 450 steps. I had prepared a control with a known answer (silence the agent's first answers, worth 16 thousandths, and see how much a reader wins back). It wasn't run: I had set it to wait behind the others, which the
rules on queued jobs exclude. So the smallest gain this test could have seen isn't known.

## 3. Where asking again does help

| | One question | Asking again |
|---|---:|---:|
| **Comparing two rooms** seen at different times, in new mazes: an agent whose next question hears its last answer, against the same agent without that link ([Oh 2016](https://arxiv.org/abs/1605.09128), table 2) | 62% right | **92%** |
| Plain search in new mazes, same two agents (table 3, one goal, larger mazes) | 69% | 69% |
| **Questions that need two facts** ([Sukhbaatar 2015](https://arxiv.org/abs/1503.08895), errors) | 62% | **1%** |
| Questions that need one fact (same) | 0% | 0% |

- **Our denoiser chains already:** if its questions can't hear the answers, its error on places seen earlier in the same life grows by 224% ([Codex](../20261227_ap1_shared/RESULTS.md)).
- **The pattern is the same everywhere:** nothing for a single fact, a lot when the next question is in the last answer.
- **In the brain** the output of the hippocampus comes back in as a new cue, and the stronger that loop, the better people join separate episodes ([Koster 2018](https://doi.org/10.1016/j.neuron.2018.08.009), abstract).
- **Mamba's own cases** would be: "is this the same as then, or does it only look alike?"; "and what has happened there since?"; "and what came of it, much later?" The next reward asks for none of them. Choosing between two routes on the rover asks for all three.

## What this doesn't show

- What a second round is worth in an agent that grows up with it. In December, small readers on frozen features promised 4 to 7 times what the agent then did; they can also promise too little.
- Anything beyond the next reward, or beyond Craftax.

## How much I read

- **Oh 2016:** the architectures, the comparison of rooms, the mazes, the discussion. **Sukhbaatar 2015:** on 25 December, for the plan of that day. **Koster 2018:** abstract.
