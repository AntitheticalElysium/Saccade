# One memory, asked one way, by a whole agent: the test

**For:** the user and Codex, to discuss. 25 December 2026, night. **Nothing here is built or trained.** Only what is marked *measured* has been run, on agents already finished.

## What we want to know

The user accepted the shape: *a memory, a question and an answer are the same kind of thing, an experience, some of whose parts are filled* ([the design](../../../saccade/design/EYE_AND_MEMORY.md#one-way-of-asking-agreed-25-december-the-user)).
So far its weights were found by search, on finished agents. Only training can say:

1. **Does an agent learn to ask by itself,** from the losses it already has?
2. **Can its askers live with one key,** or do they pull it apart?

## The parts are the fields

**The user's question:** how are the parts chosen, and are they the memory's fields? I had named ten by hand. Seven were fields. Three I had made from fields: a look freed from the light, a whole view squeezed into one code, and "that need was met", which in Craftax I even read from the simulator.

**The rule from now on (the user):** a part is a field, and a field is whatever one of the agent's organs delivers. A new organ adds a field to every memory, a blank to every question, a weight to every asker. Nobody chooses.

*Measured* ([fields.txt](fields.txt)), on the finished agents. Weights found on half of the monitor worlds, read on the other half, both ways:

| In % | Parts I picked | Plain fields | Fields, two learned views each |
|---|---:|---:|---:|
| **Craftax.** Motor: where is one of what I want? | 70 | 70 | 70 |
| World: what stands there now? The same, where it changed | 100; 99 | 100; 99 | 100; 99 |
| World: how does it look now? | 66 | 66 | 66 |
| Belief: is something good coming? Harm? (50: no idea) | 72; 67 | 72; 67 | 73; 67 |
| Value: how long until it goes well? (50: no idea) | 65 | 65 | 66 |
| **Mazes.** Motor: where is what I want? | **88** | **83** | **86** |
| World: how does it look now? | 56 | 56 | 56 |
| Belief: is something good coming? Value: how long? | 95; 61 | 95; 61 | 95; 61 |

- **Nothing chosen by hand was needed,** but for the motor in the mazes: 5 points [3, 7]. A second view of each field, learned from what two visits to one place share, wins back 4.
- **What the hand-made parts were hiding:** "that need was met" is simply two fields together, what the instruction said and what came of it. "The look freed from the light" is a second way of comparing the same field.
- *Limits:* what the motor wishes for (the picture of the thing, daylight) was still given to it, in all three columns. And the views were learned from pairs, not from the agent's own losses.

**Others have done this.** [mFAR](https://arxiv.org/abs/2410.20056) (paper and code) searches records made of any number of fields: one score per field, added with weights that the question sets. With the same weights for every question it got 23% fewer first answers right. Its weights share a fixed total, "more stable".
[ALCOVE](https://papers.nips.cc/paper_files/paper/1990/hash/8fe0093bb30d6f8c31474bd0764e6ac0-Abstract.html) (paper), a model of how people learn categories, keeps every example and learns by gradient descent how much each dimension counts. It first learns what goes with what, and only then where to attend: what our December fits
showed too (`20261220_retrieval_learnability`). [ReMEmbR](https://arxiv.org/abs/2409.13682) (paper) lets a robot ask hours of memories by text, by place or by time, one field at a time, and asks again with what it found.

## What is built

| | Today | In the test |
|---|---|---|
| **A memory** | what each reader needed, chosen by us | one field per organ: look, sharp look, where it is; light, where I stood, my motion, my command, what the display or the instruction says, belief, when. Two more join on the way (claim 3) |
| **Its key** | the world: a mixture of six things; the motor: another | one, the same for every asker: each field centred, scaled, and seen through two learned views |
| **A question** | the world: free, 2 heads that blend and 2 that take the newest; the motor: free, with two likenesses set by hand | in each part, what is present, changed as the asker learns to; how much each part counts (the shares add up to 1), how sharply, how recent: all set by the asker at that moment |
| **At the start** | sharpness given by hand, head by head | shares, sharpness and recency spread out over the questions, so that they begin different. No part is assigned to anyone |
| **The world** | 4 questions per spot, among the sightings of that spot | the same number, the same sightings, the same contents and gates |
| **The motor** | 8 tokens, 4 rounds, on a frozen world; given a picture of what is asked | the same 8 tokens and 4 rounds, from the first step, beside a world that learns. **No picture:** it must learn to imagine what it wants |
| **Mamba, the eye** | | unchanged |

- **Losses:** the ones we have. The motor learns the next command only, and nothing of it enters the world but through the shared key. Its loss joins the others under the same balance, so that no asker shouts.
- **What goes:** the world's mixed key and its two kinds of heads, the motor's hand-set likenesses, the picture of the goal, every choice of parts.

## The run: one agent per world, a fifth of a full training each, one night

| | Craftax | Mazes |
|---|---|---|
| **Why this world** | Things change and get used up, light comes and goes, lives follow each other | The same place is seen from other angles, and an instruction says what to want |
| **The motor watches** | the corpus's own expert (AW1's rule, its random commands left out). It leans on what it saw long ago: 30% of its choices depend on more than 64 steps back (`20261219_memory_demand`) | the teacher, whose next command is known for every thing in every maze. The instruction is redrawn, so that the walk doesn't give it away |
| **Compared with** | AP1.5 at the same point of its own training: same seed, same games in the same order | the maze agent of 24 December, likewise |
| **One update,** *measured* | 1.52 s, and 0.58 s for the motor (timed in the mazes) | 2.16 s, and 0.58 s |
| **5,000 updates** (5.1 M frames) | **2.9 h** | **3.8 h** |

**Why only a fifth.** The question is whether something is learned or lost, and memory shows early. *Measured,* on the checkpoints the finished agents kept: after a tenth of its training, AP1.5 already redrew places from an earlier life with 10 times less error than without its memory (11 times after a fifth);
the maze agent, places long out of view, 1.7 times after a tenth. We read at a tenth, then at a fifth.

**No second arm to begin with.** What each claim must be told from is inside the run, or already trained: today's agents *are* the arm with a key for each reader. A run of the new form with a key each is needed only if something is lost.

## Four claims

| Claim | The rival explanation | What separates them | It falls if |
|---|---|---|---|
| **1. Nothing is lost.** The world remembers as well with the general question as with its own special reader | The two runs differ in other ways | Read with memory on and emptied: a loss must be in what memory gives, not in what is in view | its error is over 5% above today's at both checkpoints, on places long out of view, or on places that changed and were seen since |
| **2. It learns to ask.** Its weights end near the best ones, and what it recalls decides what it does | They stayed where they began; or the present view and Mamba do the work | Search for better weights on the trained agent. Give it another world's memories. Hand it the right memory: does it fail to find, or to use? | searching finds more than 3 points; or, on moments that need an old memory, another world's memories cost the motor less than 10 points in the mazes (the pilot: 36), or nothing measurable in Craftax |
| **3. A new organ joins by itself.** | Anything added gets used, or nothing does | At the first checkpoint two organs join every memory: **what came of it** (reward, ending), and **a broken one** that gives pure noise | the first is still ignored at the end though a search says it would help; or the broken one keeps any weight that matters |
| **4. The askers can share one key.** | They don't disturb each other because they don't use it | Claim 2. And after each asker's own step on the key, the *other's* loss is read again ([Fifty et al. 2021](https://arxiv.org/abs/2109.04617)) | one asker's step undoes, on average, more than a tenth of what the other's own step gains |

*Moments that need an old memory* are told by someone who forgets: the mazes' teacher and Craftax's expert are asked what they would do without what is older than 64 steps. Where they change their mind, memory is needed.

*The marks are mine, to be agreed.* Such readings are known to about 3%, hence 5. A tenth is a working value.

*Why "what came of it" is the organ that joins late:* the panel says what it is worth. In the mazes the motor finds what it wants 76% of the time from the outside alone, 84% when it can also ask "where did this go well?".

## What each outcome decides

| If | Then |
|---|---|
| **All four hold** | Both agents go on to the end: 11 hours more for Craftax, 15½ for the mazes. They are the next AP1, motor included, and the form becomes canonical |
| **1 falls** | First, claim 2's search: do better weights bring it back? Then the form is right and its learning too slow. If not, one more night in that world with a key for each asker. If the loss goes, sharing was to blame: one way of asking, a key each. If it stays, the world keeps its own reader, and the form is for those that search |
| **2 falls, but the best weights work when handed over** | The shape is right and learning it is the problem: look at how questions start, not at new machinery |
| **2 falls, handed over or not** | Recall isn't what the motor lacks. Stop and look at the motor |
| **3 falls** | Fields can't simply be added: each new organ needs a test of its own |

## The eye stays as it is (I had proposed otherwise)

I had said the eye would ask too. Our own record says it has no use for it yet: two studies in December, its own question and an address shared with others, gained nothing (`20261219_phase4`, `20261220_joint_init`). The panel then showed that memory's doubt tells where the world will be wrong. So I checked whether it also tells what a look is worth.

*Measured* ([eye_need.txt](eye_need.txt)), at 576 moments of Craftax and 480 of the mazes, all 49 looks scored by the eye's own teacher: how strong the match is, how much memories disagree, how far they are from what is seen, whether the spot was ever looked at. **None goes with a look's worth: correlations of 0.04 at most.** Added to
what Craftax's eye already predicts, they bring −0.005 nats [−0.016, +0.005]; the eye alone brings +0.013 [+0.002, +0.024].

**Why:** the eye is paid for the next frame only, and memory has nothing to say about that. It gets a reason to ask when a look can pay later, through what everyone recalls. The means exist (`20261224_look_credit`); these two worlds leave it little to gain. The rover's camera should.

## Also read, with no claim

- What each question ends up leaning on, asker by asker, against what the panels found.
- Whether the motor asks its answers again ("and what stands there now?"): by search, worth 15 points in Craftax.
- Whether the second view of a look has become free of the light and of the angle. If not, what two visits to one place share could teach it, but that would be a new loss, and yours to decide.

## What this test can't tell

- **Whether better recall makes a better player.** The motor watches here, it doesn't play. The pilot lost its games by not sticking to a decision, not by forgetting.
- **One seed, a fifth of a training.** A small loss could close by the end, or open.
- Rival memories kept apart, how many times to ask, who else hears an answer: phases 4 to 6 of [the programme](../20261225_way_of_asking/PLAN.md).
- A place that isn't known exactly, and lives long enough for a search over everything to cost too much.

## The main risk: "the newest" was built in, and must now be learned

- **By search, a weight on recency does as well** as taking the newest first: 99% where things changed.
- **By learning, not yet.** *Measured* in AP1.5: after a whole training, the score of its two blending heads falls by 0.3 to 0.6 when a memory's age is multiplied by 2.7. The search finds 30 for "what stands there now?", 1 for "how does it look?". They had newest-first heads beside them, and may never have needed
  more. But in December a reader with blending heads only was right about 6 points less often where things had changed ([20261218_capability_reader](../20261218_capability_reader/RESULTS.md)).
- **So questions start with recencies spread out,** from 0.3 to 30, each its own, as language models have done with success ([ALiBi](https://arxiv.org/abs/2108.12409)). A question that needs the newest then finds one ready, and only has to be used.
- **Where it would show:** Craftax, places that changed, after a tenth of the training, about an hour and a half in. If it is lost, claim 2's search says at once whether more recency brings it back.

## What else could go wrong

| Risk | What we'd see, and when |
|---|---|
| Without a picture of the goal, the motor may never learn to imagine it | The first checkpoint: does what it recalls show the thing? It can start from another part, "where this instruction went well" |
| The motor's gradient drowns the world's in the shared key | Claim 4's reading, every 100 updates from the start |
| 6 GB of graphics memory | The rehearsal. Today's agents peak at 4.0 to 4.1 GB at this stage; the motor's part runs after the world's has been freed |

## Before the run

1. The code, for review: one file for the fields, the key and the question; two kernels changed; the same edits applied to both worlds' packages.
2. Trials on made-up worlds, and against plain PyTorch, gradients included. With the late organs masked, nothing may change by a bit.
3. The judges written and frozen before training: places that changed for Craftax, the moments that need memory in both worlds.
4. A rehearsal of 200 updates in each world.

## Files

`fields.py`, `fields.txt`: parts by hand against plain fields. `eye_need.py`, `eye_need.txt`: does memory know what a look is worth? `recency.py`, `motor_time.py` and `measured.txt`: the plan's other numbers. `run.sh` runs them.
