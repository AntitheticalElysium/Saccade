# One picture, four questions

**For:** the user and Codex. How to think about the move to a camera, and in what order to proceed. Nothing here is built.

## The idea

Craftax draws everything in one picture: where you are, what is around, your health and hunger, what you just earned. So one predictor, "draw the next picture", answered four different
questions at once, and we never had to tell them apart. **A camera separates them.** Every gap found today is one of these questions with an empty box.

| | 1. Move | 2. See | 3. Feel | 4. Count |
|---|---|---|---|---|
| **The question** | Where will I be after this command? | What is visible from there? | What happens to my body? | What did I earn, and what is asked next? |
| **Depends on** | the command, my motion so far, what stands in the way | the new viewpoint, and everything seen before with where it was seen from | my body so far, the command, the contact | what just happened, and the instruction |
| **Must not depend on** | what the player knew; the motion that was recorded | the instruction; the distance of what is being drawn | the instruction | which of our looks we took |
| **What the data must vary** | different commands from the same place, walls included | returns from other directions and distances; new ground | load, slope, charge | instructions, successes and failures |
| **How to test it** | all six commands from one state | one viewpoint, with the remembered content exchanged | one state, another load | one scene, another instruction |
| **Who answers today** | the movement head | the denoiser, recent frames and memory | nobody (Craftax drew it) | the outcome heads |
| **What is missing** | sensed motion; walls in the data | the viewing direction; carrying what is recalled into the new view; a picture without the prompt | everything; mazes have no body, the rover does | the instruction as an input of its own |

**The agent is what uses the answers:** the eye chooses where to look, the memory keeps what was seen and from where, the belief sums up what matters, the motor (later) chooses. A dream is the four
answers in order, 1 to 4, then a look.

This isn't four networks. Today's parts already map onto the questions; only the body is new. It says what each part may read, what its data must contain, and how it is tested.

## Why this split

- **Robotics** has always separated a motion model, a measurement model and a map ([Thrun et al.](https://cs.pomona.edu/~ajc/other/Thrun%20et%20al_2005_Probabilistic%20robotics.pdf)). Ours are Move, See and the memory.
- **Causal learning:** if a model's parts match the world's own mechanisms, a new world changes only a few of them, and only those must be relearned ([Schölkopf et al.](https://arxiv.org/abs/2102.11107)).
  That is what we want of a rover: other gravity changes Move, other light changes See.
- **Robot world models** go the same way: separating the robot's own part from the world lets a model carry over to another robot ([Hu et al.](https://arxiv.org/abs/2107.09047); [Kim et al.](https://arxiv.org/abs/2607.22535)).
- **The brain** tracks its own motion apart from what it sees, and recall passes through a change to the present viewpoint ([Bicanski & Burgess](https://elifesciences.org/articles/33752)).

## Three rules that follow

1. **No empty box.** Before a new world or body, fill the table. A box we can't fill is a gap.
2. **Change one cause, hold the rest.** Each question is tested alone, with the truth given for the other three, then all together. Scores on recorded play aren't enough: nine past commands predict 99.6% of
   forward motion here without seeing a single wall.
3. **The judge never uses the machinery it judges.** All three faults in our memory test broke this rule: it skipped the frames the reader skips, it called "seen" what the memory had stored, and it scaled its
   score by the prediction.

## What goes into the first pilot

I agree with Codex's list. By question:

| Question | In the pilot | Waits |
|---|---|---|
| **Move** | the last sensed motion, into Mamba and the movement head; 25% of mazes with bursts of forward commands | — |
| **See** | a clean picture; the viewing direction in the reader's choice; what is recalled carried into the new view, after pooling, per head | footprints; turning the values of recent frames; two distances per cell; the sky as a direction |
| **Feel** | nothing: mazes have no body | its token, designed with the rover |
| **Count** | the instruction as an input to Mamba and the eye, never to the picture or the memory | drawing the next instruction, with dreams |
| **The agent** | the eye, the record and Mamba's own memory, as they are | asking about places out of view, before the motor |

Carrying after pooling keeps most of the gain of doing it per sighting (48.3 against 49.3, Codex) and should cost much less; the slower form stays as the reference. **I withdraw my advice to add footprints now:** they also raise false matches, from 23 to 31% on
places never seen.

**Location.** I'd adopt Codex's wording, which is the middle way I suggested: *Saccade may use the geometry of its senses. It learns how to situate, associate, retrieve and reinterpret its experiences. Its estimate of
where it is stays relative, uncertain and correctable.* In the mazes, exact position is a declared ceiling, not the design.

## The order

| Step | What | Done when | Where, how long |
|---|---|---|---|
| 1 | Agree on the table | you and Codex sign it off | — |
| 2 | **The judge first:** new held-out mazes; "seen" from depth images; six commands from the same states; exchanged and neutral memory; another instruction | it rejects planted false gains, and is frozen | CPU, this evening |
| 3 | **A small corpus** (240 mazes), then a census for each question | walls, returns, objects and instructions are all covered; then the full corpus | CPU: about 25 minutes, then about 3 hours |
| 4 | **The changes above,** tested on what comes back from memory, not only on how | exact against slow references; gradients, speed and resume | CPU, then about an hour of GPU once AP1.5 and its readings finish (about 08:00) |
| 5 | **The pilot,** to its first checkpoint | each question read alone, then together | about 1.6 hours of GPU |
| 6 | We discuss, then decide on the full run | — | — |

Nothing moves to the next step by itself. The present `recall.py` is retired: besides the above, its drawn frames left the lighting as noise (Codex).
