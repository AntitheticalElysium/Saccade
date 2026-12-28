# AP1.6: the maze agent on the shared memory, with three rounds for Mamba

**For:** the user and Codex. Written on 27 December 2026, before any result; brought up to date on 28 December. **Launched on 28 December at 12:15, with the user's go** (unit `saccade-ap16`, commit 66f560d7), **finished at 23:47. All three marks pass: [RESULTS.md](RESULTS.md).**

> **What changed on 28 December**
> - **The sense of place is out again** (the user): AP1.6 runs with exact position and depth, as first planned. Localisation is then fine-tuned on the finished agent, where a try takes an hour or two instead of a night ([PLACE.md](../../../saccade/design/PLACE.md)).
> - **It takes about 11 h 30 instead of 15 to 17 h,** with Codex's newest speed-ups. [They lose nothing](#the-speed-ups-and-whether-they-lose-anything).
> - **The rule for stopping early now applies itself** ([fast.py](fast.py)).
> - **After [Codex's review](../20261227_localization_review/AP16.md)** (it supports the plan), the readings are improved as it asked (`read.py`): a maze's stranger now has its own size; echoes are tested in the beliefs and in the surprises apart; the rewards foreseen where none came are counted over all steps. Written while the agent trained: its paired instructions ([paired.py](paired.py)), the frozen judge's answers ([frozen_judge.py](frozen_judge.py)), and dreams, which have [a plan of their own](../20261228_maze_dreams/PLAN.md).

## What it is

The recipe of the Craftax AP1 of 27 December ([20261227_ap1_shared](../20261227_ap1_shared/RESULTS.md)), in the mazes, with one addition: **Mamba asks the memory in three rounds.**

- The world, Mamba and the eye learn together, from nothing, on one shared memory. 25.6 M frames of recorded play, one seed.
- They get what was recorded: pictures, commands, sensed motion, the instruction, rewards. **No motor and no expert.** No recall task, no new loss, no rule.
- Position and depth are exact, as before. The learned sense of place ([PLACE.md](../../../saccade/design/PLACE.md)) comes afterwards, as short fine-tunes of this agent.

**What stands on it:** the maze motor (AW1.6) with the game's score, the sense of place, and dreams with a moving camera.

## What changes, against the pilot of 25 December

`build.py` makes the package from the pilot's maze arm by exact, asserted replacements.

| Change | Why |
|---|---|
| The command carried out at a moment is filed with its outcome. It takes the place of the random test field | "What did I do there, and what came of it?" Same edit as in the Craftax AP1 |
| How codes are spread is learned once an update's streams have all been read | An early answer depended on later data (Codex). Same edit |
| No motor, no teacher; the instructions and rewards as recorded | AP1 copies nobody. The pilot had redrawn the instructions |
| Codex's faster operations. In blocks of 256 steps, what Mamba may ask is renewed every 64 | Cost; and the newest memories were out of its reach. As in the Craftax AP1, plus `points`, made for a camera, and its [newest ones](#the-speed-ups-and-whether-they-lose-anything) |
| Numbered checkpoints are for reading; `latest` and the last one can go on | Disk. As in the Craftax AP1 |
| **Mamba asks before its fourth, fifth and sixth layers,** instead of the fourth only | Below |

## The three rounds

- **Each round has its own questions, reads its own view of a moment, and has its own way in,** which starts at zero. The key and the operation are everyone's.
- **Why:** Mamba formed its only question below the place where answers enter, so it could never follow up on one, in the same step or later ([20261227_mamba_rounds](../20261227_mamba_rounds/RESULTS.md)). Now the second round hears the first, and the third hears both, those of this step and of the steps before.
- **Why from the first step:** in December, an already trained Mamba made nothing of a read that was added late ([20261218_memory_in_belief](../20261218_memory_in_belief/RESULTS.md)). A maze agent grows up only once, and the sense of place needs rounds.
- **No better forecasts are expected.** In Craftax, asking again showed no sign of recall for the next reward. In the pilot's mazes, all of Mamba's memory was worth 0.0 to 0.1 thousandths of a nat.
- **Cost:** 0.52 M weights more (17.0 M in all, 0.78 M of them for Mamba's asking).

## Marks, written before the launch

Read at the end, on the 96 held-out mazes, against December's finished maze agent (`saccade_ap1_maze`). It learned from the same games in the same order, and all 305 weight tensors that both agents have begin exactly equal.

| | Passes | Fails |
|---|---|---|
| **Places out of view for 65 steps or more,** redrawn: error in colours, over December's | The whole 95% interval is under 1.05 | The whole interval is over 1.05 |
| **Places in view,** the same | The same | The same |
| **The reward foreseen at the first touch of a thing** | At least 0.90 if it's the one asked for, and at most 0.05 if it isn't | Anything else |

- December's agent foresees 0.963 [0.950, 0.975] on the 841 touches of the first kind and 0.001 [0.000, 0.004] on the 377 of the second.
- An interval that straddles 1.05: we look at it together.
- **All pass:** what comes next is built on AP1.6. **One fails:** nothing is, until we know why.

**To stop early:** if the training's own monitor is over 15% above December's at two checkpoints in a row, it stops by itself, with everything saved (it can go on from there). I read the pictures against December's agent of the same age, and we talk. The pilot was 12% above, 13% below, then 9% above twice, so 15% is outside what such a run has shown.

## Read without a mark

**What each round is worth** (`read.py rounds`). Mamba lives the same mazes several times over; only what its rounds may find changes.

| If | Then |
|---|---|
| A later round costs something when silenced, and costs something when *deaf* (it asks what it would have asked had it heard nothing) | It follows up on what it recalled, unasked |
| It costs when silenced, not when deaf | It serves as more questions, not as a follow-up |
| It costs nothing | One step ahead, a maze doesn't need it. The sense of place is then its first real job. If it stays idle there too, it goes |
| A memory *without echoes* serves better than its own | What it recalled gets filed as if it had been lived, and misleads it later |

**Also:** all of Mamba's rewards against December's, with another maze's memory and with none; whether the eye passes its test. **The frozen judge** of 23 December (walls, commands, whole turns), answered by [frozen_judge.py](frozen_judge.py): December's own questions and passes, on this memory. **Codex's changed instructions** ([paired.py](paired.py)): the same walk, asked for another thing; December's agent is right under both in 97.3% [96.1, 98.3] of 1,019 pairs.

## What it can't say

- **One run, many differences.** Better or worse than December's, neither the shared memory nor the rounds can be credited or blamed. The readings above only say whether the finished agent uses them.
- One step ahead, with exact places. Dreams and doubt come later.
- What rounds are worth where recalled things must be compared: these losses don't ask for it.

## The speed-ups, and whether they lose anything

All by Codex ([its report](../20261228_maze_clock/RESULTS.md)). Each does the same sums in fewer and larger pieces of work. I read their code: nothing is skipped, shortened or approximated.

| What is faster | How |
|---|---|
| **Looking back in time** (the largest gain) | The nine frames are read in one go; a layer takes half the time |
| **Asking the memory** | A program of its own for the card; it still goes through the whole list |
| **Looking across one picture** | All of its tokens at once; the coarse view still can't see the sharp one |
| **Mamba** | Its two passes (one teaches perception, the other doesn't) run side by side; where games begin is worked out once |
| **Fewer repeats** | Mamba's questions are computed once, not twice; passes that teach nothing skip the bookkeeping of a lesson |
| **Choosing where to look** | The weights are rounded once per stretch, not at every step |
| **Repeatable sums in Mamba's lesson** | Slower by nothing measurable; a training stopped and started again now gives the same numbers to the last bit |

**Two more were left out by Codex, because they weren't exact:** one changed 2 of 12,288 looks, the other the last digits of the monitor.

**Lossy or not?** ([exact.py](exact.py), its mark set before any number). All versions round to 16 bits, the plain one too, so any two of them differ a little. What counts is how far each lies from the exact answer, computed in 32 bits: if a fast version dropped something, it would lie further away than the plain one.

| Error against the exact answer | Plain | With all speed-ups | Ratio |
|---|---:|---:|---:|
| **64 steps:** foreseen pictures | 0.28% | 0.28% | 1.00 |
| beliefs | 0.96% | 0.93% | 0.98 |
| gradient of a batch | 7.4% | 7.9% | 1.06 |
| gradient averaged over 8 batches | 5.3% | 5.9% | 1.11 |
| **256 steps:** foreseen pictures | 0.27% | 0.27% | 1.00 |
| beliefs | 0.89% | 0.89% | 1.00 |
| gradient of a batch | 6.7% | 6.9% | 1.03 |
| gradient averaged over 6 batches | 5.5% | 5.4% | 0.97 |

- **So they lose nothing** (mark: no ratio over 1.25). The final weights will still differ from those of a slower run, as two runs of the same code did until now.
- **Codex's test over time says the same:** two trainings from the same start, 160 updates, end with the same monitor to 2 parts in a million.
- **An aside that isn't about the speed-ups:** in the plain version too, the gradient of the denoiser's last layer is 20% off the exact one, in the same direction every time. I followed it: perception's codes come out 0.3% shifted in 16 bits, and the agent was trained on those codes. With the same codes, the gradient is right to 3%. It costs nothing, since the agent only ever sees its own codes.

## What is checked

**On the processor** (`test_ap16.py`, 10 tests, all pass):
- a later round hears the earlier ones, in the same step and in later steps; the first never does; each reads its own view;
- with rounds 2 and 3 silent, the belief is number for number the pilot's (same weights, same past);
- nothing of the future reaches the past; a block gives the same as step by step; a new maze leaves nothing to ask;
- the executed command is filed with its outcome, never before; the spreads wait for the end of the update;
- blocks of 256 steps equal writing and reading every 64, in all three rounds, and the lesson crosses the seams;
- no teacher in the trainer, and every faster operation finds the text it replaces;
- the rule for stopping early stops it only after two checkpoints too far behind, once both are saved, and lets it go on when started again.

`read.py` was tried on the processor, on one or two mazes, with the pilot's weights in all rounds: all its readings run, and lived again as it was, the belief is the same to 1 part in 100,000. On December's agent, the first touches give the same numbers as the frozen judge's saved answers.

**On the card, with exactly what will run** (28 December, `card.json`, `exact.json`):
- **Stopped and started again:** all ten parts of the state come back exactly, and the next long block gives the same numbers to the last bit as a training that never stopped. *Found afterwards:* this test (like Codex's own) copied the trainer before the speed-ups were switched on, so its layers were the fast ones and its losses the plain ones. The state's return is
  proven all the same, and the rehearsal below went on from a save with everything on. The test is mended (`fast.py restart`), and was run again on 29 December with the fast losses: every part of the state comes back exactly, and the next long block is identical in every number.
- **Speed and memory:** 1.51 s per update of 64 steps, 6.70 s per update of 256; 4.1 GiB at the peak.
- **The launch itself, rehearsed** (`launch.sh rehearse`, small panels): the eye's test, the save, the monitor, going on from the save, and the rule that stops it.
- **Nothing of the future in the past:** Codex's check, at both lengths, on a full memory: no change at all.

## Cost

**About 11 h 30; 12 h if the laptop stays 5% slower.** My speeds for the two long phases, Codex's for the early ones and for the checks at the ten checkpoints (42 min in all). Under 5 GB of memory and about 3.5 GB of disk (74 GB free): ten checkpoints for reading, `latest`, and the full state at 10%, 20% and 50%, so that a fine-tune can also start from a younger agent. Nothing else uses the card beside it, and nothing follows by itself.

## Launching

After the user's word: `"ready": true` in `decision.json`, then the command at the top of `launch.sh`. It refuses to start beside another program on the card, and goes on from its last checkpoint.

## What stays open

1. **Echoes.** Each moment files Mamba's state, which already holds what it had just recalled. With three rounds, more of what is filed is itself recalled. "One observation read twice is not two pieces of evidence." Codex agrees to keep the richer belief and to test the two fields apart at the end.
2. **The pilot foresaw first touches less surely than December's agent:** 0.72 against 0.92 at a tenth of a training. Codex found the likely cause: the redrawn instructions had removed 52% of its rewards, 71% in large mazes. AP1.6 no longer has them.
3. **The marks:** is there a way to pass them and still be a worse start for dreams or for the motor? Codex's paired instructions and sampled dreams will help to say.
