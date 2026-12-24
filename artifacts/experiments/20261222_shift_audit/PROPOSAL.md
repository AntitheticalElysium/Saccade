# One picture, four questions

**For:** the user and Codex. How to think about the move to a camera, and in what order to proceed. **Updated 23 December** with what the user agreed and Codex's reviews. The judge and the trial corpus exist
([20261223_maze_judge](../20261223_maze_judge/RESULTS.md)). **State, 23 December evening: steps 1 to 7 are done. The pilot's first checkpoint is a **gain** ([results](../20261222_maze_3d/RESULTS.md)): it remembers places, also from new directions, knows walls and follows commands.** Step 8 is ours to discuss.

## Two principles (agreed 23 December, in Codex's words)

**On memory.** *Saccade preserves situated evidence of its experiences. Each consumer learns how to associate, retrieve and organize that evidence at the level of abstraction its task requires. Object representations may emerge through
contextual encoding and retrieval, and are made persistent only when experience demonstrates a need for them.*

**On the body.** *Saccade learns a shared predictive model of the consequences of its interactions. New senses extend its observations and predictions through appropriate modality interfaces. All predicted consequences must describe the same
realized experience.*

What they mean for us:

- **Places stay patches.** One Craftax cell was one thing; in the mazes an object touches 6.5 cells, and in 44% of its views fills none. But over its history an object almost always filled one: 352 of 367 times the player was sent back to it (Codex).
- **The memory of places can't answer "where is it?"** It only offers what falls inside the present view: 36 of those 367 times (Codex). So before a motor, the agent needs a second question to the *same* store: by thing, over all places, with "I don't know" as an answer. No object
  slots until a fair test calls for them.
- **Every new sense is drawn by the one predictor,** through its own small encoder and decoder, **with its own normalised loss:** a battery is one number beside the picture's 1,880, and averaged with them it would be lost, as Craftax's inventory was. No separate world model per sensor.
- **Movement is drawn first,** by its own small head, because the place must be known before anything can be recalled there. Everything after it sees the movement that was drawn.
- **A reward is a consequence, not a value.** Predicting it belongs to the world. What an outcome is *worth* depends on goals and needs, and belongs to the agent (AL1, where needs like charge may define it).

## The idea

Craftax draws everything in one picture: where you are, what is around, your health and hunger, what you just earned. So one predictor, "draw the next picture", answered four different
questions at once, and we never had to tell them apart. **A camera separates them.** Every gap found today is one of these questions with an empty box.

| | 1. Move | 2. See | 3. Feel | 4. Count |
|---|---|---|---|---|
| **The question** | Where will I be after this command? | What is visible from there? | What happens to my body? | What did I earn, and what is asked next? |
| **Depends on** | the command, my motion so far, what stands in the way | the new viewpoint, and everything seen before with where it was seen from | my body so far, the command, the contact | what just happened, and the instruction |
| **Must not change with** (tested by intervention, not forbidden) | what the player knew; the motion that was recorded | the instruction; the distance of what is being drawn | the instruction | which of our looks we took |
| **What the data must vary** | different commands from the same place, walls included | returns from other directions and distances; new ground | load, slope, charge | instructions, successes and failures |
| **How to test it** | all six commands from one state | one viewpoint, with the remembered content exchanged | one state, another load | one scene, another instruction |
| **Who answers today** | the movement head | the denoiser, recent frames and memory | nobody (Craftax drew it) | the outcome heads |
| **What is missing** | sensed motion; walls in the data | the viewing direction; carrying what is recalled into the new view; a picture without the prompt | everything; mazes have no body, the rover does | the instruction as an input of its own |

**One interaction causes all four:** a wheel that slips moves the body less, the picture less, and drains the battery more (Codex). So the answers are drawn in order, each seeing those before it, and must tell one story. **The agent uses them:** the eye chooses where to look, the memory
keeps what was seen and from where, the belief sums up what matters, the motor (later) chooses. The instruction never changes the walls, but the agent remembers what it was looking for.

This isn't four networks. Today's parts already map onto the questions; only the body is new. It says what each part may read, what its data must contain, and how it is tested.

## Why this split

- **Robotics** has always separated a motion model, a measurement model and a map ([Thrun et al.](https://cs.pomona.edu/~ajc/other/Thrun%20et%20al_2005_Probabilistic%20robotics.pdf)). Ours are Move, See and the memory.
- **Causal learning:** if a model's parts match the world's own mechanisms, a new world changes only a few of them, and only those must be relearned ([Schölkopf et al.](https://arxiv.org/abs/2102.11107)).
  That is the hope for a rover, not a promise: other gravity changes movement, contact and energy at once. What matters is that a changed cause carries through to all its consequences.
- **Robot world models** go the same way: separating the robot's own part from the world lets a model carry over to another robot ([Hu et al.](https://arxiv.org/abs/2107.09047); [Kim et al.](https://arxiv.org/abs/2607.22535)).
- **The brain** tracks its own motion apart from what it sees, and recall passes through a change to the present viewpoint ([Bicanski & Burgess](https://elifesciences.org/articles/33752)).

## Four rules that follow

1. **No empty box.** Before a new world or body, fill the table. A box we can't fill is a gap.
2. **Change one cause, hold the rest.** Each question is tested alone, given the truth of what comes *before* it (never after: that would give the answer away), then all together. Scores on recorded play aren't enough: nine past commands predict 99.6% of
   forward motion here without seeing a single wall.
3. **The judge never uses the machinery it judges.** All three faults in our memory test broke this rule: it skipped the frames the reader skips, it called "seen" what the memory had stored, and it scaled its
   score by the prediction.

4. **Test the joint experience.** Parts that pass alone can still contradict each other (Codex).

## The object test, at the pilot's first checkpoint

Can the agent find a thing it can't see? With the world frozen, the same small reader is given the goal and one source at a time: the belief; the raw patches; the stored keys; each of the four stored values, then all four; several sightings together (Codex's list). It must name the
place, or say "never seen".

| If | Then the fault is in |
|---|---|
| raw patches succeed, stored values fail | what is written: 256 numbers squeezed into 16 per depth |
| stored values succeed, the agent's own recall fails | how it asks |
| only several sightings together succeed | grouping |
| none succeeds | seeing: the eye, or too coarse a picture |

**The references** ([results](../20261223_maze_object_test/RESULTS.md)): raw patches 89% found, and **an untrained Saccade's stored values already 80%,** because each object has one vivid colour. So a high score proves nothing. The test can show *damage* (below the untrained network), and *learning* only on the hard
cases: objects never asked for before (untrained 50%, raw 71%) and objects only ever seen small (0%, 18%). Saying "I don't know" is half of it: a rule on colours claims half of the objects it never saw. Mazes can't settle identity: every object is unique and still.

## To settle before dreams: one event, one outcome

Our design draws the physical world, then its outcome, then the look. **Today's evaluation draws the reward first, from the belief alone, then the picture, with separate random numbers** (`saccade/eval/ap1_replay.py`, found by Codex, checked). Each can be right alone and the
two disagree. In the judge's mazes every one of 843 rewards comes with a new instruction, and never one without the other. It doesn't affect AP1, nor AP1.5's readings. It needs its own decision before any choice is learned from dreams: the outcome must be read from what was drawn, before the look, by a head *trained* on
exactly that.

## What goes into the first pilot

I agree with Codex's list. By question:

| Question | In the pilot | Waits |
|---|---|---|
| **Move** | the last sensed motion, into Mamba and the movement head; a quarter of the players with bursts of forward commands, another quarter that turns around | — |
| **See** | a clean picture; the viewing direction in the reader's choice (+9.8 points in step 4 below); what is recalled turned towards the new view after pooling (+1.0: kept, and kept cheap) | footprints; turning the values of recent frames; two distances per cell; the sky as a direction |
| **Feel** | nothing: mazes have no body | its token, designed with the rover |
| **Count** | the instruction as an input to Mamba and the eye, never painted on the picture. Mamba's stored states may carry it: what I was looking for is part of the experience | drawing the next instruction, with dreams |
| **The agent** | the eye, the record and Mamba's own memory, as they are | asking about places out of view, before the motor |

**I withdraw my advice to add footprints now:** they also raise false matches, from 23 to 31% on
places never seen.

**Location.** I'd adopt Codex's wording, which is the middle way I suggested: *Saccade may use the geometry of its senses. It learns how to situate, associate, retrieve and reinterpret its experiences. Its estimate of
where it is stays relative, uncertain and correctable.* In the mazes, exact position is a declared ceiling, not the design.

## The order

| Step | What | State |
|---|---|---|
| 1 | Agree on the table and the principles | **Done,** 23 December |
| 2 | The judge, on new mazes | **Done and frozen:** right on 25 planted answers and on an untrained network; 1% false gains |
| 3 | A trial corpus and its census | **Done:** 240 mazes with clumsy players; 240 more where some players also turn around |
| 4 | Which facts about a sighting are worth telling the reader | **Done** ([results](../20261223_maze_memory_facts/RESULTS.md)): the direction, +9.8 points; carrying, +1.0 |
| 5 | The changes, in the arm | **Done:** the read and its gradients equal a direct computation, streaming equals whole passes, Craftax's addresses unchanged on 7.6 M candidates, a stopped run resumes exactly, no more memory than before |
| 6 | The full corpus | **Done:** 2,880 training mazes and 528 held out, whole and converted; the [census](../20261223_maze_judge/census-full.txt) matches the trial's |
| 7 | The pilot, to its first checkpoint, then the judge and the object test | **Done: gain** ([results](../20261222_maze_3d/RESULTS.md)) |
| 8 | The full run, on the user's word, then the same readings | **Done,** 24 December: memory, walls, commands and the instruction hold; looks have almost nothing left to earn |
| 9 | We discuss | — |

Nothing moves to the next step by itself.
