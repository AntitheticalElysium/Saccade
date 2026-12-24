# Do the motor's questions emerge, if nobody assigns them?

25 December 2026. For the user's question on [the motor design](../20261224_maze_motor/DESIGN.md): its two questions ("where is that?", "what lies around me?") are chosen by hand, and the
second is a map of a flat maze. Our own agreed design says otherwise: one interface, and each reader learns its own questions ([EYE_AND_MEMORY.md](../../../saccade/design/EYE_AND_MEMORY.md), principle 3).

**Claim.** One general read, whose questions are learned from the teacher's commands alone, comes to do both jobs: it finds the thing asked for, and it uses the remembered layout.

**Competing explanations.** It imitates from the present view and its questions stay blurred. Or it never starts: on 20 December a question and a memory in unrelated codes never met (0 of 9 fits).

**Four small motors, one lesson** (the teacher's next command; no other loss, no label of what to recall):

| Motor | What it may ask |
|---|---|
| Present only | Nothing |
| Free, the goal as a name | Its own questions, over every stored patch: what was seen, where that is from the body, how long ago. The goal is a code of its own |
| Free, the goal as an experience | The same. The goal is written like any memory with only its "what" filled in, through the same encoder, and questions start in the keys' code (as Mamba's read already does) |
| My two questions | The pictured goal, and two overhead grids of 9 x 9 squares |

**Same for all:** frozen percept codes of the finished maze world, 960 large training mazes, the motor's size, the updates.

**The judge** uses none of the motors' machinery. Two scripted teachers forget: one the things, one the layout, after 64 steps. Where their command differs from the full teacher's, the lesson needs that memory. On 120
held-out large mazes: agreement with the full teacher there, against the forgetful one's command. Then two interventions: ask for another thing at the same moment, and cut the memory to 64 steps.

**What each outcome rules out**

| If | Then |
|---|---|
| Free matches my two questions | Assigning them is unnecessary. They go |
| Free with a name fails, as an experience succeeds | Only the shared code matters, and that is general |
| Free finds things but ignores layout | The spatial question needs help. Discuss what help is general |
| Free fails at both | The user's worry stands but so does the need for structure |

**Not decided here:** play. Agreement with a teacher isn't a score, small readers have promised too much before (4 to 7 times, 23 December), and the real motor reads the world's layers too.

## Amendment, 25 December, before the four motors were compared

**The recorded games give the answer away.** Their players knew the maze, and headed for the thing asked for half of the time. A motor without any memory, trained on those games' own goals, matched the full teacher in 55% of the lessons that need one, then
scored 0.8 when it played (a scripted player that sees only the present: 2.2). The motor with free questions, trained the same way, used its memory to copy the player: asked for another thing, it still went for the first one (41% against 36%), and scored 0.2.
This is the known copycat problem ([Wen et al. 2020](https://arxiv.org/abs/2010.14876)); a robot paper from June 2026 finds the same with learned retrieval ([Shah et al.](https://arxiv.org/abs/2606.25136)).

**So the goal is drawn apart from the player.** The teacher can say what it would do for each of the six things at every moment, at no cost. All four motors learn from a thing drawn at random, and the judge asks the same way. It is also what Craftax couldn't give us: one scene, several goals.

**Added:** each motor plays the first 1,000 steps of the 24 large mazes that the scripted players played.

The two motors trained on the recorded goals are kept as `present-recorded` and `experience-recorded`.

## Second amendment: compare like with like

After 16,000 updates, the motor with free questions used its memory but hardly looked at the thing asked for: 0.7% of its attention, against 0.5% if it looked at everything equally. **The wiring was at fault, not (yet) the principle.** The parts of a memory were added up and mixed
before they were compared, so the goal's look was lost among place and age: before any training, a question about the red thing put 0.7% of its attention on it. Comparing look with look gives 3.5 to 75% ([start.txt](start.txt)). It is the December failure
again: a question that brings back an average teaches nothing.

**Claim now.** The general read works when every part is compared with the same part, in its own code. **Competing:** imitation can't start these questions, and they must be assigned. **Separating:** two more motors, each the free one plus one change.

| Motor | Change |
|---|---|
| `parts` | what was seen is also compared with what is wanted |
| `every` | the same for every part: look, place, age. Each of the 128 questions starts with a random amount of care for each. No role is given |

`name` is dropped: the free motor already failed with an easier start.
