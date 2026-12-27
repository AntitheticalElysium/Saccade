# AP1.6: the maze agent on the shared memory, with three rounds for Mamba

**For:** Codex, as reviewer, and the user. 27 December 2026, written before any result. **Nothing is launched.**

> **28 December, after [Codex's review](../20261227_localization_review/AP16.md).** It supports this plan, and has run the three checks on the card: all pass, with 4.08 GiB at the peak.
> - **The user now wants the sense of place in AP1.6 from its first step.** So this package has to be extended before any launch ([PLACE.md](../../../saccade/design/PLACE.md)), checked and reviewed again. The paragraph below that leaves it for afterwards no longer holds, nor does "position and depth are exact".
> - **Time:** Codex measures 15 to 17 h 19 min for the package as it is, and is working on bringing it under 13 h (the user).
> - **Someone has to watch the stop rule:** the launcher doesn't apply it.
> - **Its readings are improved as asked** (`read.py`, tried on the processor): a maze's stranger now has its own size; echoes are tested in the beliefs and in the surprises apart; and the rewards foreseen where none came are counted over all steps. Codex's paired instructions and sampled dreams stay to be added.

## What it is

The recipe of the Craftax AP1 of 27 December ([20261227_ap1_shared](../20261227_ap1_shared/RESULTS.md)), in the mazes, with one addition: **Mamba asks the memory in three rounds.**

- The world, Mamba and the eye learn together, from nothing, on one shared memory. 25.6 M frames of recorded play, one seed.
- They get what was recorded: pictures, commands, sensed motion, the instruction, rewards. **No motor and no expert.** No recall task, no new loss, no rule.
- Position and depth are exact, as before. The learned sense of place ([PLACE.md](../../../saccade/design/PLACE.md)) comes afterwards, as short fine-tunes of this agent.

**What stands on it** (order agreed on 27 December): dreams with a moving camera, the maze motor (AW1) with the game's score, and the sense of place.

## What changes, against the pilot of 25 December

`build.py` makes the package from the pilot's maze arm by exact, asserted replacements.

| Change | Why |
|---|---|
| The command carried out at a moment is filed with its outcome. It takes the place of the random test field | "What did I do there, and what came of it?" Same edit as in the Craftax AP1 |
| How codes are spread is learned once an update's streams have all been read | An early answer depended on later data (Codex). Same edit |
| No motor, no teacher; the instructions and rewards as recorded | AP1 copies nobody. The pilot had redrawn the instructions |
| Codex's faster operations. In blocks of 256 steps, what Mamba may ask is renewed every 64 | Cost; and the newest memories were out of its reach. As in the Craftax AP1, plus `points`, made for a camera |
| Numbered checkpoints are for reading; `latest` and the last one can go on | Disk. As in the Craftax AP1 |
| **Mamba asks before its fourth, fifth and sixth layers,** instead of the fourth only | Below |

## The three rounds

- **Each round has its own questions, reads its own view of a moment, and has its own way in,** which starts at zero. The key and the operation are everyone's.
- **Why:** Mamba formed its only question below the place where answers enter, so it could never follow up on one, in the same step or later ([20261227_mamba_rounds](../20261227_mamba_rounds/RESULTS.md)). Now the second round hears the first, and the third hears both, those of this step and of the steps before.
- **Why from the first step:** in December, an already trained Mamba made nothing of a read that was added late ([20261218_memory_in_belief](../20261218_memory_in_belief/RESULTS.md)). A maze agent grows up only once, and the sense of place needs rounds.
- **No better forecasts are expected.** In Craftax, asking again showed no sign of recall for the next reward. In the pilot's mazes, all of Mamba's memory was worth 0.0 to 0.1 thousandths of a nat.
- **Cost:** 0.52 M weights more (17.0 M in all, 0.78 M of them for Mamba's asking). Time: unknown until the card is free.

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

**To stop early:** if the training's own monitor is over 15% above December's at two checkpoints in a row, I stop it (it can go on from there), read the pictures against December's agent of the same age, and we talk. The pilot was 12% above, 13% below, then 9% above twice, so 15% is outside what such a run has shown.

## Read without a mark

**What each round is worth** (`read.py rounds`). Mamba lives the same mazes several times over; only what its rounds may find changes.

| If | Then |
|---|---|
| A later round costs something when silenced, and costs something when *deaf* (it asks what it would have asked had it heard nothing) | It follows up on what it recalled, unasked |
| It costs when silenced, not when deaf | It serves as more questions, not as a follow-up |
| It costs nothing | One step ahead, a maze doesn't need it. The sense of place is then its first real job. If it stays idle there too, it goes |
| A memory *without echoes* serves better than its own | What it recalled gets filed as if it had been lived, and misleads it later |

**Also:** all of Mamba's rewards against December's, with another maze's memory and with none; whether the eye passes its test. **The frozen judge** of 23 December (walls, commands, whole turns) needs a new answers program, since the old one only knows the old store. I'd write it while the agent trains.

## What it can't say

- **One run, many differences.** Better or worse than December's, neither the shared memory nor the rounds can be credited or blamed. The readings above only say whether the finished agent uses them.
- One step ahead, with exact places. Dreams and doubt come later.
- What rounds are worth where recalled things must be compared: these losses don't ask for it.

## What is checked, and what waits for the card

**On the processor** (`test_ap16.py`, 9 tests, all pass):
- a later round hears the earlier ones, in the same step and in later steps; the first never does; each reads its own view;
- with rounds 2 and 3 silent, the belief is number for number the pilot's (same weights, same past);
- nothing of the future reaches the past; a block gives the same as step by step; a new maze leaves nothing to ask;
- the executed command is filed with its outcome, never before; the spreads wait for the end of the update;
- blocks of 256 steps equal writing and reading every 64, in all three rounds, and the lesson crosses the seams;
- no teacher in the trainer, and every faster operation finds the text it replaces.

`read.py` was tried on the processor, on one or two mazes, with the pilot's weights in all rounds: all its readings run, and lived again as it was, the belief is the same to 1 part in 100,000. On December's agent, the first touches give the same numbers as the frozen judge's saved answers.

**On the card, about 20 minutes, once it's free** (`card.py`, after Codex's own checks):
- `agree`: the faster operations against the plain ones, answers and gradients, at 64 and 256 steps;
- `restart`: a short training stopped and started again, across the change to long blocks, against one that never stopped;
- `price`: seconds per update and memory, with the eye taught at every update.

A failed check means no launch. If `price` points to more than 17 hours, I ask before launching.

## Cost

About 14 to 15 hours, my estimate from the Craftax AP1 (14.35 h) and Codex's speeds in the mazes (1.82 s per 64-step update without the eye, before the two new rounds). At most 12 GB of memory and 2.5 GB of disk (94 GB free). Nothing else of mine uses the card beside it, and nothing follows by itself.

## Launching

After the user's word: `decision.json` with `{"ready": true, "mode": ...}` (the mode that passed `agree`), then the command at the top of `launch.sh`. It refuses to start beside another program on the card, and goes on from its last checkpoint.

## What I'd like Codex to attack

1. **Echoes.** Each moment files Mamba's state, which already holds what it had just recalled. With three rounds, more of what is filed is itself recalled. "One observation read twice is not two pieces of evidence." The reading above measures it only at the end. Should something be done before?
2. **One layer is left after the last round** to use its answers. Would rounds before the second, fourth and sixth layers be better? I kept the first where the old one was tested, and one layer between rounds.
3. **The pilot foresaw first touches less surely than December's agent:** 0.72 against 0.92 at a tenth of a training, 0.82 against 0.90 at a fifth. Its memory isn't the cause (without it: 0.72 and 0.82). Its redrawn instructions are my guess, and AP1.6 no longer has them. Do you see another cause that would remain?
4. **Your operations with three rounds:** `bmm` and `refresh` rewrite the asking and the long blocks. The tests hold them against the plain form on the processor only.
5. **The marks:** is there a way to pass them and still be a worse start for dreams or for the motor?
