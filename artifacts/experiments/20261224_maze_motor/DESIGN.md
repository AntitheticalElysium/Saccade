# A motor that asks its memory, and an eye that learns what looks are worth

**For:** the user and Codex, to discuss. 24 December 2026; section 3 rewritten on the 25th after the user's question ("is there a more general principle?") and [Codex's review](../20261224_maze_motor_review/RESULTS.md).
Built so far: the teacher, small motors to test the principle ([20261225_free_questions](../20261225_free_questions/PLAN.md)), and the motor itself, for review and untrained ([PLAN.md](PLAN.md)). It is a pilot of AW1's new half, the motor. In AW1 itself the world and the eye go on learning beside it; here both are frozen.

## 1. Why the eye and motor queries failed in Craftax

| What we tried | What happened | Why | Craftax's fault? |
|---|---|---|---|
| **The eye asks memory** (`20261219_phase4`, `20261220_eye_decision`) | No gain over an eye without the question; a constant answer did as well | It is paid for the next frame, which the present view nearly gives away. Nothing it could recall would have paid | **Mostly:** no need |
| The same, how the answer reached it (`20261220_retrieval`) | 56% on a recall test. When the answer could act on each window: 99.8% | The answer was added equally to all 49 windows, so it cancelled out of the ranking | No: wiring |
| The same, live (`20261220_joint_init`) | Creatures seen fell from 48 to 14% | The answer multiplied the eye's features, and 98% of it was the same in every scene: it became a bias | No: wiring |
| **The motor asks about places** (`20261217_memory_in_action`) | No more reward in free play. +0.025 on routes where most goals lay out of view | Out-of-view goals were rare: 22% of free choices, 79% of the built routes | **Yes:** no need |
| **The motor tells the eye its intention** (`20261220_aw1_campaign`) | The eye listened (its favourite look changed in half of the decisions) and gained nothing from the right intention over a wrong one | The intention was computed from the same history the eye already saw. The same scene never came with two different goals | **Yes** (Codex, "independent goals") |
| **The eye is paid for helping the motor** (same) | It learned it, for decisions that change a reward (correlation 0.19). Alone, it cost 0.74 nats on foreseeing death | One look per step, and danger needs it | **Yes** |
| **Recalling by content** (`20261220_retrieval`, `_learnability`) | Never started from unrelated codes (0 of 9 fits); 97 to 99% when question and memory began in the same code | A question that points nowhere brings back an average, which teaches nothing | No: learning |
| **Decide, look, then correct** (`20261220_aw1_campaign`) | **+6.6% reward** over deciding only after the look, on two sets of games | A first guess is kept, and the look adds a correction that starts at zero | It worked |

**So: Craftax explains the lack of need, not everything.** Two failures were wiring and one was learning. They would have followed us here.

**What the mazes change.** The thing asked for is out of view 85% of the time, the same corridor comes with different instructions, nothing is dangerous, and the instruction itself says what to ask.

## 2. How does the brain ask?

- **Any part of a memory can call back the rest.** Cued with one element of an event, people reinstate all of it, details nobody asked for included ([Horner et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4506995/)). The cue isn't a special kind of question. It is a piece of the experience itself.
- **What comes back becomes the next cue.** The hippocampus feeds its own answers back in as new questions, and the stronger that loop, the better people join separate events ([Koster et al. 2018](https://discovery-pp.ucl.ac.uk/10118276/1/big_loop_koster_duzel_final.pdf)).
- **What we look for is held in the code we see in** ([Bichot et al. 2015](https://www.cnbc.cmu.edu/braingroup/papers/bichot_etal_2015.pdf)). It needn't be a conscious picture: people who can't form images still put things in the right place
  ([Bainbridge et al. 2020](https://news.uchicago.edu/story/cant-draw-mental-picture-aphantasia-causes-blind-spots-minds-eye)).

(Horner: abstract, introduction and definitions read. The others: abstracts and summaries.)

## 3. The design

**The first version of this section had two hand-chosen questions,** "where is that?" and "what lies around me?", the second a map of 9 × 9 squares seen from above. The user objected: these are mechanisms for this maze, decided from above. That's right, and it broke our own agreed
design ("one interface, many questions; each reader learns its own", [EYE_AND_MEMORY.md](../../../saccade/design/EYE_AND_MEMORY.md)). The map assumes a flat floor, an upright body and rooms made of squares. The first question assumes that a goal is a thing with a look and that a place is the answer.

### The principle

**A question is an experience with parts missing. Memory fills them in.** Every entry of the store binds the parts of one moment: what was sensed, where it is from here, when, the situation (Mamba's state: what was asked for, done, and what came of it). Asking is giving some parts and getting back the rest:

| Who asks | Gives | Gets back |
|---|---|---|
| The denoiser, today | where | what |
| Mamba, today | the situation | what followed |
| "Find the red thing" | what | where, how long ago |
| "What's that way?" | where | what |
| A rover before a slope | what it looks like, what I'd do | what followed last time |

**So there is no goal query.** A goal is an experience the agent wants and hasn't got: a look, a place, a full battery. It is written with the same encoder as a memory, with the other parts left blank, and given to the tokens that ask. "Where is that?" is then one of the things they may learn to ask, and so is a map.

```text
  the goal: an experience with blanks ──┐
  belief, coarse view, last motion ─────┴─► motor and gaze tokens ◄─────────────┐
                                              │  each writes its own question   │  the answers change
                                              ▼                                 │  the tokens, which
                              the store: what · where from here · when ·        │  ask again
                              situation, for every moment                       │  (4 rounds)
                                              └───── whole entries, weighted ───┘
                                              │
                             first guess ─► the look ─► belief corrected ─► the next command
```

**What we build:** the entry's parts, one read, a few tokens, a few rounds. **What we don't:** which part a question gives, how many questions seek the goal, what to do with walls, when to stop.

It is also less than before: the read is the denoiser's own, minus its rule that a cell may only recall its own place.

### Do such questions appear by themselves?

**In other work, yes.** MERLIN's three memory questions were given no role; across five trained agents they came to look just ahead of the agent, at the doorways on the way, and at the goal ([Wayne et al. 2018](https://arxiv.org/abs/1803.10760), figure 3h-i). The Episodic Planning Network repeats one general attention over its memories: it
reaches 28.7 goals an episode where agents that read their memory once don't pass 14.5, and more rounds help on bigger maps ([Ritter et al. 2021](https://arxiv.org/abs/2006.03662)). Attending to every past observation, with its place relative to the body, beat other memories in houses never seen
([Fang et al. 2019](https://arxiv.org/abs/1903.03878)).

**In ours, tested in small** ([20261225_free_questions](../20261225_free_questions/RESULTS.md)): same frozen eye, same lessons (the teacher's next command), no label of what to recall, 120 large mazes never seen.

| Same command as the teacher, when it must | remember the thing | go for another thing instead |
|---|---:|---:|
| Present view only | 39% | 39% |
| My two questions | 68% | 68% |
| **Free questions** | **71%** | **74%** |

- **The goal question appears.** 24 of the 128 questions put 57 to 97% of their attention on the thing asked for, and move when the goal does. The best one's answer points 0.5 m from a thing 16 m away. (Codex had found 11 m for an untrained blend.)
- **One thing had to be right: compare like with like,** a look with looks. When the parts of a memory were mixed first, the question never started: December's failure again.
- **The view from above bought nothing,** not even for remembering walls. No motor learned to use old walls.
- **None of these small motors can play.** They turn left and right on the spot from the first second, my two questions included: no intention lasts from one step to the next, and the recorded games never show that situation. So this says that the questions emerge, not that the motor will be good.

**The one nudge we keep:** questions start with various amounts of care for what resembles the goal, from none to much. After that they are free.

### What changes from the 24 December version

- **The situation goes into the entry from the start** (I had left it for the rover). Leaving a part out because mazes don't need it is how a design becomes a maze design.
- **An intention must last.** The motor's tokens read their own last steps, and Mamba carries its commands.
- **Codex keeps two kinds of access,** by content and by relation. I'd have one: what relates a memory to the present, its place from here and its age, is simply part of the entry when it is read.

## 4. The teacher (built)

**Can we reuse the baselines'? No, they had none.** Dreamer, IMPALA, TWISTER, R2I and the [new paper](https://arxiv.org/abs/2611.09625) all learned from 100 to 400 million steps of their own play. The benchmark's offline data comes from a scripted walker heading to random points, not to the object asked for. I found no released weights. The best of them scores 54 on the large maze.

**So we use the remembering player** ([teacher.py](../20261224_maze_teacher/teacher.py)). It goes to the thing asked for if it has seen it, and explores otherwise.

| Official score | Small (9 × 9) | Large (15 × 15) |
|---|---:|---:|
| **Our teacher** | **26.6** (17 at worst) | **73.4** (48 at worst) |
| Human | 26.4 | 67.7 |
| Best published agent ([2611.09625](https://arxiv.org/abs/2611.09625), Table 3) | 33.8 | 54.1 |

- **It knows of no thing or wall that hasn't been in view.** When everything it hasn't noticed is replaced by a lie, it plays the same game step for step (6 of 6 mazes). It notices a thing only once it fills 25 pixels, near the size where Saccade's memory starts to hold it.
- **What it sees, it sees perfectly.** The simulator tells it which surface each ray hit and exactly where a noticed thing stands, and its route planner is scripted (Codex). So 73.4 is what a perfect demonstrator scores, not a result to set against agents that learn from pictures.
- **Every step is a lesson,** even after a random command: it always says what it would do. **For the next command only:** what it would do seven steps later depends on having done its own first six, and on recorded games its later labels
  differ from its own continuation in 18% of cases at the second command and 64% at the eighth (Codex). So we learn the next command, not the next eight.
- **It can label games it didn't play.** It needs only the pose and what was in view, not the pictures. On its own games it gives back 100% of its commands. So the 2,880 mazes the world learned from become the lessons. **Later it can label Saccade's own games the same way**, which is the known cure for a pupil that drifts from its teacher's path ([Ross et al. 2011](https://proceedings.mlr.press/v15/ross11a.html)).
- **The lessons need memory:** in 69% of them (large mazes; 84% in small ones) the thing has been noticed before and isn't in view now.
- **The recorded games gave the answer away.** Their players knew the maze, and headed for the thing asked for half of the time. A motor with no memory matched the teacher in 55% of the lessons that need one. So the teacher now says, at every moment, what it would do for *each* thing in the maze, and
  we draw the goal apart from the player. The right command depends on the goal in 84 to 88% of the moments. This is what Craftax could never give: one scene, several goals.
- **Collected in the night of 25 December:** all 2,880 training mazes, plus 72 for monitoring and checks and 240 probes. 14.7 million lessons, 5 MB, checked maze by maze ([census](../20261224_maze_teacher/census.txt)). The final test mazes were left alone.

## 5. What a look is worth, without the cost

**You're right that my replay idea is expensive:** drawing the later frames again for every alternative look. And today's eye is already an estimator: it guesses a look's worth before looking. What costs is its *lessons*, a measured comparison for 16 moments in 4,096, one step ahead.

**Training already computes most of the lesson.** When a later prediction reads the memory, the backward pass says how its error would change if the stored entry changed. Multiply that by how the entry would differ under another look, and you have the look's later worth.

Checked against the expensive measurement (`20261224_look_credit`; one look swapped, its memory rewritten, the later frames drawn again):

| 96 looks in 4 held-out mazes | Correlation with the measurement | Slope | Right direction |
|---|---:|---:|---:|
| All later places | 0.94 [0.84, 0.98] | 0.96 | 82%; 92% for the half that matters most |
| Places whose newest stored sighting was 65 steps old or more | 0.94 [0.88, 0.98] | 1.04 | 85%; 92% |

**A correction by Codex:** I first called the second row "out of view for 65 steps". Most of those places had just come back into view, in the last four frames; only 40 of 2,138 were first glances after a long absence. On all 54 such places in these mazes, with the
same swaps, the correlation is 0.98 and the direction right in 33 of 40. Four mazes, and still one swap at a time: choosing among 49 looks is untested.

By maze it goes from 0.71 to 0.98, lowest where none of the looks drawn mattered. One pass values all 1,000 looks of a maze in 6 seconds; measuring takes 3 seconds a look. **A tenth of the looks holds 60 to 85% of what is at stake.**

**So keep an estimate, as you say, and change where its lessons come from:** every look taken, valued by all that later read it, instead of 16 moments one step ahead. It needs one more pass of the writer, with other looks, to know what they would have stored.


- **It's the brain's kind of solution:** a trace left by the act, valued by an error signal that comes later ([Gerstner et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6079224/); [e-prop, Bellec et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367848/)). "How often will I need it" and "how much did it help" come out as one number, with no rule for either.
- **Its reach in training** is the chunk: up to 256 steps. Older entries carry no gradient.
- **It covers the way through the place memory only,** not through Mamba.
- **Room in these mazes is small:** choosing the better of two looks at every step would save about 2 to 4% of the later error. So the eye comes after the motor, which gives it goals.

## 6. How we'd judge it

- **Official score,** small then large, on the mazes the scripted players played. Always beside "given its exact position and depth".
- **What memory is worth:** the score with its memory cut to 64 steps, and with another maze's memory. Asked for another thing at the same moment, it should go there.
- **What its questions became.** We read them, as MERLIN's authors did, and give none a role: how much of each one's attention is on the thing asked for, on what lies ahead, on places it hasn't searched; and what happens to the score without each.
- **Does the goal steer the look?** Same moment, two goals: does the look that helps the motor most change? Craftax could never ask this.

## 7. Steps and cost

1. **Done:** the teacher's lessons on the recorded games.
2. **Built, for review** ([PLAN.md](PLAN.md)): the motor with the general read, in an arm. World frozen, as Codex also advises.
3. **Train it on two kinds of lessons from the start:** the recorded games, and its own, labelled by the teacher as it plays. Section 3 shows why the first kind isn't enough. Measured on the real motor: about 5 hours (my "about 2 hours" was a guess).
4. Play, judge, discuss. AL1 isn't needed.

## 8. Decided

The user agreed to the first three on the 25th. The fourth stands as proposed.

1. **The principle of section 3:** one read, questions that nobody assigns, a goal written as an experience with blanks. It replaces the two questions and the view from above.
2. **World frozen** for this first motor (my advice, and Codex's), or learning alongside as planned for AW1.
3. **Its own games among the lessons from the start** (my advice).
4. **The eye:** keep it as it is until the motor plays, then teach it with the free estimate (my advice, and Codex's).
