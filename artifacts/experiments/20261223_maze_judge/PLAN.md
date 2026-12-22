# A judge for the mazes, and a trial corpus of 240

**For:** the user and Codex. Written before the code; the motion test, the choice of frames, the ray rule and the smallest gain that counts were changed while testing the judge (RESULTS.md), before any trained model. The user agreed to both on 23 December ("Agreed; proceed with this"): **CPU only, nothing is trained, and nothing follows by itself.** The design they serve
is [PROPOSAL.md](../20261222_shift_audit/PROPOSAL.md).

## 1. The trial corpus (`collect.py`, then `census.py`)

240 new mazes (10 batches of 24, half 9 × 9 and half 15 × 15, 1,000 steps), from new seeds. What differs from the first corpus:

| Before | Now | Why |
|---|---|---|
| The prompt is painted as a border | The picture is clean. The prompt is stored apart, at every frame | The border entered 40% of cells, and the memory |
| The player never meets a wall (0.05% of moves) | A quarter of the mazes have bursts: 2% of decisions start eight forward commands (Codex, `20261222_camera_transfer`) | A world trained without walls lets a dream walk through them |
| Nothing says who chose a command | Each command is marked: path, noise or burst. Wall contacts and touched objects are stored | To measure coverage, and for the judge. No model reads them |

**The census decides whether to collect the rest,** by the four questions: walls (blocked moves, contacts entered with motion, recoveries), returns (long, from similar and from other directions), new ground, objects,
rewards and touches of the *wrong* object, turning on the spot. The first corpus is measured the same way beside it: bursts must not cost exploration, returns or rewards.

## 2. The judge

**It never imports Saccade.** `panel.py` writes the questions and their true answers from the simulator. A model answers in a file. `judge.py` grades the file. So the judge can't share the memory's mistakes, as the last one did three times.

96 new DEV mazes, played like the corpus. 96 FINAL mazes stay uncollected until the full corpus.

| Question | What the simulator gives | What a model must show |
|---|---|---|
| **See, from memory** | For each cell of the chosen frames: when nine points of its surface were last in view, from which direction. A ray in the simulator decides; the recorded depth images check it independently | Its own memory beats *no contents* (the average one) and *another maze's contents*, on places out of view for 65 steps or more |
| **Move** | All six commands from the same state, **and the same again with walls that let the body through** | At a first meeting with a wall, on commands not taken, it holds back more than on the same command at the same speed in the open, and more than a network that knows only the past commands and motions (`blind.py`) |
| **See, after a command** | The true next picture for each of the six | The picture it draws for a command is nearer to that command's than to the others', and nearest for more than half of them. The same is asked of the motion |
| **Count** | Which object is touched, for real steps and for the six commands | Reward if, and only if, the object is the prompted one. Changing the prompt changes neither the motion nor the picture |

**A long return, exactly:** at least five of the cell's nine points were in view 65 or more steps ago, and none in the last 64. **Similar view:** one of those old sightings was from within 30° of today's direction. Cells that
are neither long, recent nor new are reported, never judged.

**The frames:** 48 per maze. A third have the most long returns, up to a third show an object coming back after 65 steps, the rest are random.

**Decision for the memory,** by cells, both sizes pooled, intervals over the pairs of mazes that lend each other contents:
- **gain:** better than both references by more than 2% of its error: both 95% intervals above that, and both sizes;
- **harm:** worse than either, its interval below zero, on long returns; or over 2% worse than no memory on places just seen or never seen;
- **unclear:** anything else.

Similar and other views, objects, and walls against floor are reported apart. They locate a failure; they don't decide.

## 3. The judge is judged first (`test_judge.py`)

It must give the right verdict on answers we understand, made from the pictures themselves, without any model:

| Planted answer | Right verdict |
|---|---|
| Copies the true surface from its most similar old view | gain |
| The same, but sees only the last 64 steps | not a gain |
| Knows that something was there, not what | not a gain |
| Improves everywhere, with any contents | not a gain |
| Walls ignored, but exact velocity | doesn't know walls |
| Slowed by 10% everywhere; or only its own past motion | doesn't know walls |
| The recorded motion, or any one motion, whatever the command | ignores commands |
| An untrained network's answers | nothing passes |
| Rewards any object touched | ignores the prompt |

And the smallest real gain it can detect, from diluted copies of the first answer.

Then the judge, its mazes and its rules are frozen by hash. Reading a model needs the arm's changes, which are for a later discussion.
