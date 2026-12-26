# The first maze motor: plan, for review

**For:** the user and Codex. 25 December 2026. The code is written, tested and rehearsed. **Nothing has been trained.** It is a pilot of AW1's motor, not AW1: the world and the eye stay frozen. The design and its reasons: [DESIGN.md](DESIGN.md). Every number and its source: [motor.yaml](motor.yaml).

## What it is

Eight tokens beside the finished world's eight layers. They read what the world computes of the present and of its last frames, and four times they ask the store. Nothing says what they ask.

```text
 the goal, written as a memory with blanks ─┐
 the belief before the look ────────────────┴─► 8 tokens ─► layers 1-2 ─► 3-4 ─► 5-6 ─► 7-8 ─► first guess ─────┐
                                                             ▲ reads the coarse frame, the last frames,         │
                                                             │ its own last thoughts; asks the store in each pair + ─► the next command
 the glimpse, the belief after it ──────────► the same tokens and weights, once more ─► a correction, from zero ┘
```

| Part | How | Why |
|---|---|---|
| **A memory** | what was seen (the coarse look, and the glimpse if it fell there), where from here, how long ago, the situation (Mamba's state) | One entry for every reader. The situation is in from the start |
| **A question** | compared with a memory like with like: look with look, situation with situation; and through a learned key for the rest. A learned "nothing" competes with them all | Mixing the parts first kills the start ([last night's test](../20261225_free_questions/RESULTS.md)) |
| **A goal** | written by the same function as a memory, with only its look | So there is no goal query |
| **Before and after the look** | the same weights twice; the second time adds a correction that starts at zero | It gave +6.6% in Craftax. The first guess is what the eye will be given later |
| **An intention that lasts** | it reads its own tokens of the last four frames, twice over; Mamba carries its commands | Last night's motors had none, and none could play |
| **The world** | frozen, with the eye it released. It hears nothing from the motor but the command given | Agreed on the 25th |

**Where it departs from AW1 as written** ([AGENT.md](../../../saccade/design/AGENT.md), decision 3 item 8): eight tokens, not one, as in last night's test; the next command only, not the next eight (Codex: the teacher's later labels aren't what it would do); the world doesn't learn alongside; it asks the store.

**What in it is about mazes:** the picture of a goal (a plain colour), six commands, and the teacher. "From here" uses the body's own three axes, so no flat floor and no upright body is assumed. There is no map.

## What it learns from

The teacher's next command, and nothing else, from two kinds of games:

- **The recorded games, asked again.** Their players knew the maze, so where they headed gave the goal away. Each game is now lived under another instruction, by the official rule: the first thing is drawn; when the player happens to touch it, that is a reward, and another is drawn. Mamba and the eye live it so too.
- **Its own games.** Every 100 updates a player in a process of its own takes the motor as it is and plays twelve fresh mazes, half of each size, beside the lessons. The teacher says what it would have done. Its commands are drawn there, not the likeliest: untrained, its likeliest is to stand still. Each game is read three times, first as it was lived, then asked
  again. That makes about a third of all lessons.

**Two mistakes in this recipe, found by looking at the batches before any run:**

| Mistake | What it did | Now |
|---|---|---|
| Recorded games all last 1,000 steps, and all 16 streams began together | They stayed together: exploring was 83% of one batch and 6% of another | Each stream leaves its first game at another moment: 5 to 50%, what chance gives with 16 streams |
| Its own games were drawn at random from all those so far | The first ones, an untrained motor's, would have been read about 25 times and the last ones once | Three times each, as soon as they are there |

The first one was in the maze world's own training too (AP1, 24 December): the same streams, the same length. It didn't stop it from learning, but the next maze or rover world should spread them.

## Made fast, and checked against what it was

| | 25 December, morning | Now |
|---|---:|---:|
| **One update** (1,024 lessons, 5,120 memories each) | 4.3 s | **1.6 s** alone, about 2.0 s with the player beside it |
| of which writing out and asking the memories | 2.9 s | 0.35 s |
| GPU memory for the lessons | 3.9 GB | 2.3 GB |
| **A round of its own games** | 3 minutes for 8 mazes, lessons waiting | 160 s for 12 mazes, beside the lessons |
| One maze in the simulator | 1 GB | 0.3 GB |
| One step at 4,000 steps of memory, 8 mazes, without the simulator | 475 ms | 100 ms |

- **[recall.py](recall.py):** a memory's content is written once, not again for each frame that asks. Both decisions, before and after the look, ask in the same reading. Scores are never stored: the way back makes them again from one number per question ([FlashAttention-2](https://arxiv.org/abs/2307.08691)). All rounds share one way back. The kernels now run at the
  speed of the card's memory.
- **The world's side:** its keys are taken from its own pass, not made again; the search for remembered points in view is one kernel; live, it takes in one frame, not nine.
- **The simulator:** the scene is laid out once a step, not three times, and pictures of walls that a maze doesn't show are given back.

**Is it still the same motor?**

- Against the same computation in full precision, the new gradients are off by 0.6%, the old ones by 0.7 to 2.3%. One old gradient was off by 16%.
- Old and new, given the same start and the same lessons, learn the same curve: 1.303 and 1.306 nats after 40 updates.
- The simulator's pictures are the same bit for bit, against mazes nobody touched.

## Checked before any training

[test_motor.py](test_motor.py) and [test_recall.py](test_recall.py), 20 tests, many of them from Codex's list:

- Asked for what they were really asked, the recorded games give back their own rewards and instructions, all 48.
- What the motor reads of the world is what the world itself computed.
- The world hears nothing: no gradient, no changed weight. Every part of the motor gets a gradient.
- Nothing comes from later, its own command at that moment included. The first guess doesn't change when the look does.
- Life, one frame at a time, gives what lessons give 64 at a time: beliefs, looks, memory and commands, to 3% (lessons cut at another frame differ from themselves by up to 2%: half precision).
- Only its own maze's past can be remembered. A place from here is right to the millimetre.
- It learns 128 frames by heart within 40 steps: no label, goal or memory is crossed with another.
- A game it played comes back as a lesson with the same pictures, places, commands, rewards and labels.
- None of the 24 official mazes is among the 3,408 recorded ones.

**Before any lesson, a question can already start** ([questions.txt](questions.txt)): the ones that care most for looks put 53% of their attention on the thing asked for (0.3% if spread evenly), 14 m away and out of view. When it has never been seen, only 13% goes to "nothing", and the rest to what looks a little like it: coming back empty has to be learned.

**The run was rehearsed as it will be, for 200 updates,** under the 12 GB cap (it took 8.6), and with a crash on purpose on shorter games. That was to see that it runs, not to judge it. It killed three rehearsals before it ran: twice too little RAM while mazes were made, once too little GPU memory. Mazes are now made in turn, and each process has its share of the card.

**Other faults found and mended:** a place from here was rounded to 12 cm; memories that don't exist yet could spoil a chunk that reads them all; with memory cut to 64 steps, "nothing" was weighed as if all of it were there; a small gradient would have been lost in half precision; when its own games came in, a stream could have gone on in the wrong maze.

## Cost, added up from measured steps

| | |
|---|---:|
| **The run:** 3,000 updates, 30 rounds (360 games), 4 exams on 48 held-out games | **about 1¾ hours**, 6 GB of disk |
| The official score, as it is | about half an hour, most of it in the large mazes. The same again for each control |

```sh
# from this folder; a crash or a kill resumes from the last round, five times at most
systemd-run --user --unit=maze-motor -p MemoryMax=12G -p MemorySwapMax=0 -p Restart=on-failure -p StartLimitIntervalSec=infinity -p StartLimitBurst=5 -p WorkingDirectory=$PWD \
  -E PYTHONPATH=$PWD:$PWD/../20261222_maze_3d -E MAMBA_DETERMINISTIC=1 -E PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -E JAX_PLATFORMS=cpu \
  $PWD/../../../.venv/bin/python -P train.py own_view 0        # (the pilot was `first`: RESULTS.md)
```

## How we'd judge it

`play.py`, on the official mazes that the scripted players played, official lengths, 24 of each size; the likeliest command.

| Reading | What it would tell |
|---|---|
| **Score**, small and large | Beside the teacher (26.6 and 73.4), a player that remembers 64 steps (19.2 and 14.5) and one that sees only the present (7.3 and 8.5) |
| **Its memory cut to 64 steps** (`64`), and **another maze's memory** (`other`) | Only the motor's questions are cut; Mamba and the world keep theirs. The claim is that it plays by asking its memory. The rival explanation is that the present view and Mamba do it. Then neither changes the score |
| **Its motor told of another thing** (`wrong`) | Whether it goes where it is asked. If the score holds, it doesn't listen |
| **Same command as the teacher**, on recorded games and on its own | High on the first and low on the second: it knows the lessons and gets lost in life, as last night's did. Low on both: it hasn't learned |
| **What its questions became** (`questions.py`) | Read, with no role given |

**If it can't play,** the third and fourth lines say where to look first. No fix is queued.

## What could go wrong

- **It learned in 1,000-step games, and the large maze lasts 4,000.** Its memory then holds four times as many entries, some of them older than any it has met. The score by quarters will show it.
- **The teacher sees perfectly.** Imitating it asks for things that Saccade may see badly. It bounds the score from above.
- **It may copy its last command** instead of deciding (its own games are the cure, and the reading above would show it).
- **Nobody has yet learned to use old walls** (last night: 47 to 51%, as without memory). That is worth 52 against 72 points in the large maze.
- One training run, one seed.

## To decide

**The run:** 3,000 updates, 3 million lessons, in one job capped at 12 GB. After the first quarter (about 27 minutes) comes the first exam, with eight rounds of its own games beside it: a moment to stop or go on.

Deciding twice, before and after the look, is kept: both now share one reading of memory.
