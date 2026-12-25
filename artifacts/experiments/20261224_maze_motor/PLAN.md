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

The teacher's next command, and nothing else, from two kinds of games, half each:

- **The recorded games, asked again.** Their players knew the maze, so where they headed gave the goal away. Each game is now lived under another instruction, by the official rule: the first thing is drawn; when the player happens to touch it, that is a reward, and another is drawn. Mamba and the eye live it so too.
- **Its own games.** Every 125 updates it plays eight fresh mazes, half of each size, and the teacher says beside it what it would have done. Its commands are drawn there, not the likeliest: untrained, its likeliest is to stand still. It plays before the first update, too. A game read again is asked again.

## Checked before any training

[test_motor.py](test_motor.py), 11 tests, most of them from Codex's list:

- Asked for what they were really asked, the recorded games give back their own rewards and instructions, all 48.
- What the motor reads of the world is what the world itself computed: one of the world's tokens, made again from it, comes out the same in all eight layers.
- The world hears nothing: no gradient, no changed weight. Every part of the motor gets a gradient.
- Nothing comes from later, its own command at that moment included. The first guess doesn't change when the look does.
- Life, one frame at a time, gives what lessons give 64 at a time: beliefs, memory and commands.
- Only its own maze's past can be remembered. A place from here is right to the millimetre.
- What the fused attention computes is the score that is written down, to 0.1 nat (half precision).
- A game it played comes back as a lesson with the same pictures, places, commands, rewards and labels.

**Before any lesson, a question can already start** ([questions.txt](questions.txt)): the ones that care most for looks put 53% of their attention on the thing asked for (0.3% if spread evenly), 14 m away and out of view. When it has never been seen, only 13% goes to "nothing", and the rest to what looks a little like it: coming back empty has to be learned.

The whole program was rehearsed for 30 updates on short games, with a crash and a restart on purpose. That was to see that it runs, not to judge it.

**Faults these checks found, mended:** a place from here was rounded to 12 cm; memories that don't exist yet could spoil a chunk that reads them all; with memory cut to 64 steps, "nothing" was weighed as if all of it were there; an untrained motor would have spent its first games
standing still; a crash before the first checkpoint couldn't restart.

## Cost, added up from measured steps

| | |
|---|---:|
| One update (1,024 lessons, 5,120 memories each) | 4.2 s, 3.9 GB of GPU |
| One round of its own games (8 mazes, 1,000 steps) | about 3 minutes, 10 GB of RAM: the simulator draws on the processor |
| **The run:** 3,000 updates, 24 rounds, 4 exams on 48 held-out games | **about 5 hours**, 4 GB of disk |
| The official score, as it is | about 1.5 hours, nearly all in the large mazes. The same again for each control |

**Where an update goes** (4.3 s): the frozen world and its eye 1.1, the motor's own layers 0.3, writing out and asking the memories 2.9. Not optimised yet: that last part, and live play, where the world passes nine frames again to take in one and the GPU waits for the simulator.

At 4,000 steps the motor weighs 312,000 memories per maze at every step: a third of a second for eight mazes together.

```sh
# from this folder; a crash or a kill resumes from the last round
systemd-run --user --unit=maze-motor -p MemoryMax=12G -p MemorySwapMax=0 -p Restart=on-failure -p WorkingDirectory=$PWD \
  -E PYTHONPATH=$PWD:$PWD/../20261222_maze_3d -E MAMBA_DETERMINISTIC=1 -E PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -E JAX_PLATFORMS=cpu \
  $PWD/../../../.venv/bin/python -P train.py first 0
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

1. **The run:** 3,000 updates, 3 million lessons, about 5 hours of GPU, in one job capped at 12 GB.
2. **Deciding twice** costs a quarter of each update (4.2 s against 3.2), and until the eye learns from the motor nothing else reads the first guess. Keep it from the start (my advice: it is in the design, and the eye comes next), or add it with the eye.
