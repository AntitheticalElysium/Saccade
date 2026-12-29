# AW1.6: the motor around the look, in the mazes

**For:** the user and Codex. 28 December 2026, written before any result. **Nothing is launched.** AW1.6 starts from AP1.6's end, which [passed its marks](../20261227_ap16_mazes/RESULTS.md) on 28 December. The code is tested on the processor and on the card, and reviewed by Codex twice ([first](../20261228_aw16_review/REVIEW.md), [then the corrections](../20261228_aw16_review/FOLLOWUP.md)).

> **What Codex's review changed** (the same afternoon)
> - **The instruction's mark is a better one, and Codex's own:** right after a reward, nothing changes but the thing asked for. My first version could be passed by an agent that only heeds the *previous* instruction, since instructions rarely change (Codex: it would be right in 99% of the pairs), and its threshold came from another set of moments.
> - **The exam has 96 mazes,** not the 48 that I had written, and its two sittings now share their looks and draws.
> - **A round of its own games now belongs to the save that played it.** After a run that has gone back, a later motor's games could have taught an earlier one.
> - **The launch takes its lock before it cleans up.**
> - It recommends the agent's own games, and keeps the motor as it is.
> - **Its second look found two more faults, both mended.** The exam compares two answers that should differ only by the instruction, but the noise in which the world takes its notes still differed too (1% of a real change of instruction). And a round of games whose files had gone missing could have passed for a whole one.

## What it is

AP1.6's training goes on from its last state, at its final rate, and beside it a motor learns to do what a teacher would do (AW1: [AGENT.md](../../../saccade/design/AGENT.md), decision 1 and decision 3 item 8).

```text
 the coarse frame ──► the world's pass, no glimpse yet       the look ──► the crop comes in ──► the world's pass, whole frame
 the belief foreseen ─► the motor's layers 1-4: a thought       │        Mamba takes the frame in ──► layers 5-8: the command
 the instruction ─────►   it asks the memory twice              │                                      it asks twice more
                                 └────────── carried on ────────┴──── moved by what the look changed in its inputs ─────┘
```

**The motor is the canonical one,** [saccade/motor.py](../../../saccade/motor.py), with [six edits for a camera](build.py), about 25 lines:
- **A place is a point in space,** given as it lies from the body, along the body's own axes. No floor and no north is assumed. The sky isn't a memory.
- **It overhears the world** by listening to its attention, since this package doesn't hand it out. The world's layers run in their plain form for that one pass, whatever faster form the training uses.

**Unchanged:** eight tokens; four layers before the look and four after; four rounds of questions, asked in everyone's way, on the same key; its own last thoughts. Nothing goes back to the world, the key included. The eye isn't told what the motor intends.

**It gets no picture of what it is asked for** (the user, 26 December). It is told the colour, and must learn by itself what to look for in its memory. This is the main risk ([below](#what-could-go-wrong)).

## What it learns from

| | |
|---|---|
| **The recorded mazes, asked again** | The recorded players knew the maze, so the way they went gave away what they were asked. Here the thing is drawn again, by the game's own rule, and the world lives the same walk under that instruction |
| **The lesson** | The next command of a [teacher](../20261224_maze_teacher/teacher.py) who knows no more than the camera has shown since the start. One at every moment |
| **Its own games** | Every 200 updates it plays 16 fresh mazes, and the teacher says at each step what he would have done. Each game is read once as it was lived, then asked again twice: 22% of the lessons (Codex's count) |

**Why its own games:** no maze motor of ours that only watched could play.

| Motor | Watched | Corrected on its own games | Score, small mazes |
|---|---|---|---:|
| Four small ones, 25 December ([results](../20261225_free_questions/RESULTS.md)) | yes | no | 0 to 0.8 |
| Grown with its world, 26 December (large mazes, 1,000 steps: [Codex](../20261226_motor_and_eye/RESULTS.md)) | yes | no | 8 rewards in 24 games |
| December's pilot ([results](../20261224_maze_motor/RESULTS.md)) | yes | **yes** | **15.2** |

They differ in other ways too, so this isn't proof. But it is what the literature says to expect ([Ross et al. 2011](https://proceedings.mlr.press/v15/ross11a.html)): a pupil that only watches never sees the places where its own mistakes lead. It can be switched off with one number (`rounds: 0` in [aw16.yaml](aw16.yaml)).

**Where it departs from the canonical AW1 in Craftax:** all 16 streams are watched, not 8 (every moment of a maze has a lesson); the world learns from the walks asked again and from the agent's own games; 3,000 updates, not 1,250.

## Marks, set before the launch

Read once, at the end. `examine.py`: 96 recorded mazes that it never saw. `play.py official`: the official game, 24 mazes of each size. *The numbers to compare with come from other sets of moments: they say what is large and what is small, no more.*

| | To compare with | Passes | Fails |
|---|---|---|---|
| **The game's score, large mazes** (4,000 steps) | Scripted players: sees only the present 8.5; remembers 64 steps 14.5; remembers everything 71.7. December's pilot 15.5 [8.1, 24.2] | The whole 95% interval is over 14.5 | The whole interval is under 14.5 |
| **It uses its memory:** what another maze's memories cost it, where it must remember the thing | The motor grown with its world: 5.5 points [1.8, 8.9], on a like question | At least 10 points, and the interval over 5 | The interval holds 0 |
| **It hears its instruction:** 375 pairs from 60 mazes. Right after a reward, one thing is asked for, then another, from one and the same past; neither has been in view for 65 steps. Whoever doesn't hear gives the same command twice, and never has both right | By chance: leans the right way in 50%, both right in 0%. On a like set, both right: December's pilot, which was handed a picture of the thing, 41%; the motor grown with its world 9% | It leans the right way more often than by chance (the whole interval over 50%), and has both right in at least 20% | The interval holds 50% |
| **The world loses nothing:** AP1.6's own marks, read again | AP1.6 at its end | Every interval under 1.05 times its error | One interval over it |

- **In between:** we look at it together.
- **Read without a mark:** the same walk under two standing instructions; the small mazes' score (December's pilot 15.2, the teacher 26.6); how often it does as the teacher in view, when it must remember, and when it explores (December's pilot 91, 72 and 56%); how often it turns back on itself on the spot (what lost most of the pilot's games).
- Saccade is given its exact position and distances. The published agents aren't.

**What each outcome would tell**

| If | Then |
|---|---|
| It uses its memory, but doesn't hear its instruction | It recalls where it has been paid, not the thing. It needs a start: lessons in pairs (the user's option for later), or a picture of the goal |
| It does as the teacher on recorded walks (about 70%), and scores little | It gets lost where its own mistakes lead: more rounds of its own games |
| It knows, and turns left and right on the spot | It doesn't hold to a decision. No memory will mend that |

## What is checked, on the processor

`bash run_tests.sh`: 16 tests, all pass, in about five minutes. Real recorded mazes, AP1.6's world with the pilot's weights lent to it, and the card's kernels replaced by their formulas in 32 bits, so that what must be equal is held to be equal.

- **The motor:** it is the canonical one but for the listed edits. Its thought never sees the look. Nothing comes from later, nor from the lesson. It hears a new instruction at once.
- **Its memories:** only its own maze's, and earlier. Each lies where the camera saw it, to the millimetre; turning and shifting the whole maze changes nothing. The answer to a question is the formula's. The only draws it refuses are sky.
- **It can learn:** 64 frames by heart; every weight moves.
- **Watching leaves the world as it was,** to the last bit: its weights, its gradients, its memory, its random numbers.
- **Living is what training was:** a maze lived step by step gives the answers of the trainer's passes, within 2 parts in 1,000 at every step, and files the same memories.
- **The lessons:** asked for what they were really asked, 48 recorded games give back their own rewards. AP1.6's order of mazes goes on, picture for picture. Stopped and started again, the same chunks follow.
- **The trainer, whole:** it begins at an AP1's end, saves stage by stage, and takes in its own games once a round is complete. After a stop, everything the motor keeps comes back exactly, and the next update gives the same numbers to a millionth.
- **Real play:** two mazes in the simulator, played and commented, come back as lessons that equal what the agent saw and did.
- **The exam:** what stands beside each answer is the teacher's word at that moment. Asked the same thing twice, with every noise on, it gives the same answer to the last bit. **The instruction alone:** the exam's passes answer as the living agent does, copied at that very moment (2 parts in 10,000 apart, when the two instructions differ by 15%).

**With the speed-ups:** six of the tests pass as well with those of AP1.6's speed-ups that need no card (`AW16_FAST=1`), the rewritten loss among them. The others wait for the card.

**Do the tests catch mistakes?** I planted ten, one at a time, and each made a test fail: the thought sees the glimpse, or starts from the corrected belief; the frame's own row can be remembered; left and right are swapped; the outcome of the present moment is known in it; in life, what came of a command is never
filed; the lesson is the next frame's; the watcher draws from the world's random numbers; its lesson reaches the world's memory; the world's noise is left to chance in the exam.

**Does a walk asked again still give the answer away?** ([leak.py](leak.py)) No more than walls and habits do. When the thing must be remembered, the player's own next command is the teacher's word 35% of the time, as often as for a thing never seen (35%). Under the recorded instruction it was 40%.

**One setting was measured** ([census.py](census.py)): at each lesson the motor is offered 5,120 memories drawn at random. A thing that it has noticed is among them 96% of the time in large mazes (89% at the exam's own moments: Codex). In the official game, four times longer, that could fall to 79%; so in play it is offered 20,480 (94%).

## What was checked on the card (29 December, 04:00)

- **All 16 tests pass** with the real kernels, their 16 bits and AP1.6's speed-ups (`bash run_tests.sh card`). Three of them first failed through faults of their own: two computed their reference in 16 bits; the third asked the motor's update after a stop to be identical to the last bit. The world's is. The motor's repeats to about four digits, with or without a stop, because PyTorch's fast attention sums its gradients in no fixed order; from one state, its losses are identical.
- **The whole run in small, from AP1.6's real end** (`bash launch.sh rehearse`, 7 minutes): it watches, plays, takes in its own games, watches on, passes the eye's test, sits the exam, plays the official mazes. The first try ran out of memory in the exam, which put 8 mazes side by side; it now takes 4, as the trainer does.
- **At full size,** its games fit: 16 lives of 1,000 steps in 1.5 GiB, 12 of 4,000 in 3.3. The training takes 2.6.
- **What it will cost, measured: about 4 h 35.** 3.2 s per update (2 h 40), 14 rounds of its own games at about 4 minutes (55 minutes), loading and two eye tests (20 minutes); then the exam and the score, 40 minutes. My earlier estimate, 3 h 50 in all, was too low.

**A correction that also concerns Codex:** the stop-and-resume test of 28 December (`20261227_ap16_mazes/card.py short`, which `20261228_maze_clock/restart.py` uses too) copied the trainer *before* the speed-ups were switched on. Its losses were the plain ones. AP1.6's own training isn't affected. AW1.6's trainer is built after they are on ([train.py](train.py)), and its test on the card says so.

## What could go wrong

1. **It may never learn to picture what it is asked for.** The motor grown with its world had begun to after 5 to 10 million frames, and no more. December's pilot was handed the picture and was right under both instructions in 41% of a like test. Here the world is finished and its key stands still, which should help. Nobody knows by how much.
2. **The world now learns from the agent's own games.** At its lowest rate, and for an eighth of an AP1. The fourth mark watches it.
3. **It learned in 1,000-step mazes,** and the large one lasts 4,000.
4. **One run, one seed.**

## To decide, by the user, before the launch

1. **Its own games in the run?** Codex and I both recommend it: about an hour of the 4 h 35, and probably the difference between a score and none.
2. **The length:** 3,000 updates, as many lessons as December's pilot, whose agreement still crept up at the end (66.8, 69.5, 70.2%).

## What stays open after the review

1. **The motor learns from keys heard through the world's plain layers,** while the world trains with the fast ones. In life it hears the world's own. They differ by rounding. The tests on the card will say by how much.
2. **The living agent searches its memory twice per step,** for its two passes. It is right, and slower than it could be.
3. **Do its own games, read back as experience, teach the world anything false?** The fourth mark watches it.

## Files

| | |
|---|---|
| [aw16.yaml](aw16.yaml) | every number, with its source |
| [build.py](build.py) → `arm/motor.py` | the motor |
| [lessons.py](lessons.py), [train.py](train.py) | what it watches; the training, as [asserted edits](train.py) of AP1.6's own trainer |
| [live.py](live.py), [play.py](play.py) | the agent's step; the simulator, its own games, the official score |
| [examine.py](examine.py) | the exam |
| [test_aw16.py](test_aw16.py), [processor.py](processor.py), [run_tests.sh](run_tests.sh) | the tests |
| [launch.sh](launch.sh), [decision.json](decision.json) | the launch, stage by stage; it refuses without a go |
