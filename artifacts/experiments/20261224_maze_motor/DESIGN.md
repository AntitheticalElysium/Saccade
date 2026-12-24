# A motor that asks its memory, and an eye that learns what looks are worth

**For:** the user and Codex, to discuss. 24 December 2026. Nothing here is built except the teacher; nothing has been trained. It is the first AW1 for a camera world.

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

## 2. How would a person do it?

- **One part of a memory brings back the rest:** the place, and even details that weren't asked for ([Horner et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4506995/)).
- **The sought thing is held ready in the visual system's own code** while searching, an "attentional template" ([Bichot et al. 2015](https://www.cnbc.cmu.edu/braingroup/papers/bichot_etal_2015.pdf)).
- **It needn't be a conscious picture:** people who can't form images still put things in the right place ([Bainbridge et al. 2020](https://news.uchicago.edu/story/cant-draw-mental-picture-aphantasia-causes-blind-spots-minds-eye)).
- **The place comes back relative to the body,** through a turn from the map's frame to one's own ([Bicanski & Burgess 2018](https://elifesciences.org/articles/33752)).
- **Then the way is played forward** to the remembered goal, before moving (in rats, [Pfeiffer & Foster 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3990408/)).

(Abstracts and summaries for these five; read in full: none.)

**Saccade already asks two questions of its store:** each screen cell asks "what was *here*?", and Mamba asks "when was I in a situation *like this*?". Both are real queries, and each answer enriches the token that asked. Nobody asks **"where is *that*?"**. It is the same store read the other way round.

**Checked, with nothing trained** (`picture.py`): the colour asked for, passed through Saccade's own eye, is compared with everything stored.

| The question | Points at the right thing |
|---|---|
| **The thing, pictured in the eye's own code** | **86.5%** [84, 89] |
| A random code of its colour, as in Craftax | 15% |
| Another thing's picture | 2% |
| *A reader trained for this test* | *92%* |

The thing is 14 m away and out of view (median); the place that comes back is wrong by **0.6 m and 2 degrees**. It can also say "never seen", rightly 88% of the time. The start-up problem of section 1 is gone before learning begins.

## 3. The design

```text
 the instruction ──► pictured by the eye's own encoder ───────┐
                                                              ▼
 belief, coarse view, last motion ──► FIRST GUESS ──► 1. "where is that?"   ──► its place from here, how long ago,
          │        (a motor stream beside the world)         │                   what was there, or "never seen"
          │                                                  └► 2. "what lies around me?" ──► a map from above,
          │                                                                                  drawn from the same store
          ▼
        the eye chooses its look ──► glimpse ──► belief corrected
                                                      │
                             first guess + correction (from zero) ──► the next 8 commands
```

**The motor stream** is the one that worked on 20 December: eight blocks of its own beside the world's, reading the world's layers, a first guess before the look, and a correction after it. The world never reads it.

**Question 1, "where is that?"** Over every cell stored in this maze.
- *Asked with* the pictured thing, plus a part from the motor's own state that starts at zero. So the situation can shape the question ("the nearest", "the one I saw last").
- *Matched against* the percept code of each stored cell: a new field, 16 numbers a cell, 2.6 KB a frame. Question and memory go through one projection at the start, then learn apart.
- *Brings back* the whole entry, weighted by the match: its place as seen from the body (direction and distance, as a code that can hold several places at once), its age, and what was stored there.
- *May answer* "never seen", with a learned score.

**Question 2, "what lies around me?"** Knowing where isn't knowing the way. A scripted player that remembers every object but walls for only 64 steps scores 52 on large mazes, against 72 when it remembers both.
- The store already answers "what was here?" for any camera. **So we ask it with an imagined camera, above the body looking down:** 9 × 9 squares of 2 m, and a second, coarser one for the rest of the maze.
- No new mechanism: a view from above is the case Saccade was born with (Craftax; `space.py`, `grid`). A square with nothing stored answers "unknown", which is what exploring needs.

Both answers are tokens the motor stream reads. It must learn to put them together: that is the part I'm least sure of.

**What we don't add:** a planner, a rule for exploring, a map module, a goal detector, a loss for recall. If imitation alone can't teach question 1 to sharpen, we'll see it early, and discuss.

**Situation-dependent associations** (your "rich context"): the entry can also carry Mamba's state at that moment. I'd leave it out here. Mazes have no hidden situations, and a question nobody needs is how we failed before. The rover will need it.

## 4. The teacher (built)

**Can we reuse the baselines'? No, they had none.** Dreamer, IMPALA, TWISTER, R2I and the [new paper](https://arxiv.org/abs/2611.09625) all learned from 100 to 400 million steps of their own play. The benchmark's offline data comes from a scripted walker heading to random points, not to the object asked for. I found no released weights. The best of them scores 54 on the large maze.

**So we use the remembering player** ([teacher.py](../20261224_maze_teacher/teacher.py)). It goes to the thing asked for if it has seen it, and explores otherwise.

| Official score | Small (9 × 9) | Large (15 × 15) |
|---|---:|---:|
| **Our teacher** | **26.6** (17 at worst) | **73.4** (48 at worst) |
| Human | 26.4 | 67.7 |
| Best published agent ([2611.09625](https://arxiv.org/abs/2611.09625), Table 3) | 33.8 | 54.1 |

- **It only knows what Saccade could know.** When everything it hasn't noticed is replaced by a lie, it plays the same game step for step (6 of 6 mazes). It notices a thing only once it fills 25 pixels, near the size where Saccade's memory starts to hold it.
- **Every step is a lesson,** even after a random command: it always says what it would do.
- **It can label games it didn't play.** It needs only the pose and what was in view, not the pictures. On its own games it gives back 100% of its commands. So the 2,880 mazes the world learned from become the lessons, with no new disk space, in about 4 core-hours. **Later it can label Saccade's own games the same way**, which is the known cure for a pupil that drifts from its teacher's path ([Ross et al. 2011](https://proceedings.mlr.press/v15/ross11a.html)).
- **The lessons need memory:** in 58 to 65% of them it heads for a thing it remembers and can't see (14 mazes).

## 5. What a look is worth, without the cost

**You're right that my replay idea is expensive:** drawing the later frames again for every alternative look. And today's eye is already an estimator: it guesses a look's worth before looking. What costs is its *lessons*, a measured comparison for 16 moments in 4,096, one step ahead.

**Training already computes most of the lesson.** When a later prediction reads the memory, the backward pass says how its error would change if the stored entry changed. Multiply that by how the entry would differ under another look, and you have the look's later worth.

Checked against the expensive measurement (`20261224_look_credit`; one look swapped, its memory rewritten, the later frames drawn again):

| 96 looks in 4 held-out mazes | Correlation with the measurement | Slope | Right direction |
|---|---:|---:|---:|
| All later places | 0.94 [0.84, 0.98] | 0.96 | 82%; 92% for the half that matters most |
| Places out of view for 65 steps or more | 0.94 [0.88, 0.98] | 1.04 | 85%; 92% |

By maze it goes from 0.71 to 0.98, lowest where none of the looks drawn mattered. One pass values all 1,000 looks of a maze in 6 seconds; measuring takes 3 seconds a look. **A tenth of the looks holds 60 to 85% of what is at stake.**

**So keep an estimate, as you say, and change where its lessons come from:** every look taken, valued by all that later read it, instead of 16 moments one step ahead. It needs one more pass of the writer, with other looks, to know what they would have stored.


- **It's the brain's kind of solution:** a trace left by the act, valued by an error signal that comes later ([Gerstner et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6079224/); [e-prop, Bellec et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367848/)). "How often will I need it" and "how much did it help" come out as one number, with no rule for either.
- **Its reach in training** is the chunk: up to 256 steps. Older entries carry no gradient.
- **It covers the way through the place memory only,** not through Mamba.
- **Room in these mazes is small:** choosing the better of two looks at every step would save about 2 to 4% of the later error. So the eye comes after the motor, which gives it goals.

## 6. How we'd judge it

- **Official score,** small then large, on the mazes the scripted players played. Always beside "given its exact position and depth".
- **Each part has a predicted cost:** without question 1 it should fall towards the player with 64 steps of memory (15 on large mazes); without question 2, towards 52. Asked with another object's picture, it should go to that object.
- **Does the goal steer the look?** Same moment, two instructions: does the look that helps the motor most change? Craftax could never ask this.

## 7. Steps and cost

1. The teacher labels the corpus: about 4 core-hours, under a memory cap.
2. Train the motor with the **world frozen**: simpler to read, and the world's error is flat. About 2 hours of GPU for as many updates as on 20 December; probably more, since that motor was short of practice.
3. Play, judge, discuss. AL1 isn't needed.

## 8. To decide

1. **The two questions,** and the view from above for the second.
2. **World frozen** for this first motor (my advice), or learning alongside as planned for AW1.
3. **The eye:** keep it as it is until the motor plays, then teach it with the free estimate (my advice).
