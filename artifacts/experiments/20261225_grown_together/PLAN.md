# One memory, asked one way, by a whole agent: the test

**For:** the user and Codex. Agreed on 26 December 2026 (the user): the eye stays out, the motor gets no picture of its goal, the marks stand, **Mamba asks too, and what surprised is a field**. Launched the same night at the user's word, once
[everything below](#what-was-checked-before-the-run) had passed. Only what is marked *measured* had been run before.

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

```
 each organ fills one field of every memory
 ┌──────┬───────┬───────┬───────┬────────┬─────────┬──────┬────────┬───────────┬────────────────┐
 │ look │ sharp │ where │ light │ motion │ command │ told │ belief │ what came │ what surprised │  (+ a broken organ: noise)
 └──────┴───────┴───────┴───────┴────────┴─────────┴──────┴────────┴───────────┴────────────────┘
   for each thing seen   │        for the whole moment             └── known one step later; join halfway
                         ▼  compared field by field, each in two learned ways: ONE KEY
 QUESTION = the same fields: what is present, what is wished for, or nothing
 score    = sharpness x (share of each field x its likeness, added up) - recency x log(age);   beside it, "nothing"
                         │
     ┌───────────────────┼──────────────────────────┐
  DENOISER             MAMBA                       MOTOR                                   EYE
  4 questions for      4 questions at each         32 questions, 4 times, before and       asks nothing
  each spot, among     moment, over all earlier    after the look, over all it has seen
  that spot's          moments of its world        (5,120 memories drawn per lesson)
  sightings
  gets its own notes   gets a view of its own of   gets the look, the moment, where it is
  on that spot         the whole moment            from here
        └──────────── all are told how strong the match was, and how old ────────────┘
```

| | Today | In the test |
|---|---|---|
| **A memory** | what each reader needed, chosen by us | what each organ delivered, as it is |
| **Its key** | three: the world's mixture of six things, Mamba's 8 addresses, the motor's own | one, the same for every asker: each field centred, scaled, and seen through two learned views |
| **A question** | the world: free, 2 heads that blend and 2 that take the newest; Mamba: an address; the motor: free, with two likenesses set by hand | what goes in each part, how much each part counts (the shares add up to 1), how sharply, how recent: all set by the asker at that moment |
| **At the start** | sharpness given by hand, head by head | shares, sharpness and recency spread out over the questions, so that they begin different. No part is assigned to anyone. The motor's questions hold the present; Mamba's hold nothing, so each blends the whole past over a span of its own |
| **The denoiser** | 4 questions per spot, among the sightings of that spot | the same number, the same sightings, the same contents and gates |
| **Mamba** | reads a blend of notes that it had to learn to write; another world's cost it 0.1 of 105 | asks the rows themselves, before its 4th layer as today; what to take from them is learned at the time of asking, so no lesson has to travel back in time |
| **The motor** | 8 tokens, 4 rounds, on a frozen world; given a picture of what is asked | the same 8 tokens and 4 rounds, from the first step, beside a world that learns. **No picture:** it must learn to imagine what it wants. It learns from half of the streams, to halve its time |
| **The eye** | | unchanged |

- **Losses:** the ones we have. The motor learns the next command only, and nothing of it enters the world but through the shared key. Its loss joins the others under the same balance, so that no asker shouts.
- **What goes:** the world's mixed key and its two kinds of heads, Mamba's key, addresses and learned notes, the motor's hand-set likenesses, the picture of the goal, every choice of parts.
- **What surprised** is what came with the next frame less what Mamba had expected of it: the reward, bin by bin, and the ending. Signed, in the forecast's own units, from the forecast that the agent makes anyway.
- **Which moments Mamba may ask:** those before the present block of 64 steps, whose frames are computed at once. Codex measured no loss against a delay of 5 steps (`20261223_feedback_review`: 0.09403 against 0.09401).
- **In the mazes the world too lives under the redrawn instruction** (below): it sees the same walls as today's agent, but other wishes and rewards.

### Where surprise went, and why Mamba asks

On 23 December, storing *what the agent had failed to foresee* saved 5 to 6 thousandths of a nat of next-reward loss late in a world, where Mamba's own memory gave 1.4 (`20261223_memory_read`, `20261223_own_errors`; confirmed by Codex). I left it out of the first form of this plan without
saying so, and left Mamba's read as it was because recalling *what followed* added at most 0.4 points to what it knows (`20261225_one_recall`). That panel never tried surprises. The user asked; it fits:

- **As a field:** its organ is the comparison between what was foreseen and what came.
- **As a question:** December's sum over a world is the question that holds nothing; its four time spans are four weights on recency; "in situations like this one" is a share on the parts of the moment; and "nothing" is what one knew before: little evidence, small answer.
- **It is what a real rover does** ([Ostafew et al. 2016](https://www.dynsyslab.org/wp-content/papercite-data/pdf/ostafew-jfr16.pdf), eqs 18 to 25): it stores the situation with how far it ended from its simple model's forecast, and asks by likeness, with a learned relevance for each component. When conditions change,
  [a later one](https://arxiv.org/abs/1803.04065) picks the past run that best explains the last seconds, and forgets nothing.
- **Recalling by likeness can act as Bayesian inference** ([Shi et al. 2010](https://sites.socsci.uci.edu/~lpearl/courses/readings/ShiEtAl2010InPress_ExemplarBayesApprox.pdf), eqs 3 and 12), if the memories sample what one may meet and likeness follows likelihood.
- **The brain is less direct.** In [a 2024 model](https://clewettlab.psych.ucla.edu/wp-content/uploads/sites/16/2025/04/rouhani2024_jocn_preprint.pdf) surprise shapes the context in which things are stored; I found no study where the stored error itself is recalled.
- **What came may do as well.** *Measured by Codex* (`20261223_context_review/heads_belief.json`, DEV): blended over everything, surprise saves 5.9 and the outcome itself 4.2; from moments like the present one, 5.3 and 5.2, since today's forecast supplies the expectation. The size of the surprise without its
  direction: 0.5. Both are fields here; the agent chooses.


## The run: one agent per world, a fifth of a full training each, one night

| | Craftax | Mazes |
|---|---|---|
| **Why this world** | Things change and get used up, light comes and goes, lives follow each other, and each world has rules of its own | The same place is seen from other angles, and an instruction says what to want |
| **The motor watches** | the corpus's own expert (AW1's rule, its random commands left out). It leans on what it saw long ago: 30% of its choices depend on more than 64 steps back (`20261219_memory_demand`) | the teacher, whose next command is known for every thing in every maze. The instruction is redrawn, so that the walk doesn't give it away |
| **Compared with** | AP1.5 at the same point of its own training: same seed, same first weights, same games in the same order, same noise | the maze agent of 24 December, likewise |
| **One update,** *measured* at full size, stores full | 2.5 s (today's agent alone: 1.5) | 3.2 s (2.2) |
| **5,000 updates** (5.1 M frames) | **3.5 h,** and 20 minutes for two monitors and two releases of the eye | **4.5 h,** and 15 minutes |

**Why only a fifth.** The question is whether something is learned or lost, and memory shows early. *Measured,* on the checkpoints the finished agents kept: after a tenth of its training, AP1.5 already redrew places from an earlier life with 10 times less error than without its memory (11 times after a fifth);
the maze agent, places long out of view, 1.7 times after a tenth and 2.3 after a fifth (3.5 at the end; the frozen judge of `20261223_maze_judge`). After a fifth, the maze's memory already saves 91% of what it saves at the end. We read at a tenth, then at a fifth.

**No second arm to begin with.** What each claim must be told from is inside the run, or already trained: today's agents *are* the arm with a key for each reader. A run of the new form with a key each is needed only if something is lost.

## Five claims

| Claim | The rival explanation | What separates them | It falls if |
|---|---|---|---|
| **1. Nothing is lost.** The world remembers as well with the general question as with its own special reader | The two runs differ in other ways | Read with memory on and emptied: a loss must be in what memory gives, not in what is in view. In pictures, never in codes: each agent has codes of its own (`judge.py`) | its error is over 5% above today's at both checkpoints, on places long out of view, or on places that changed and were seen since |
| **2. It learns to ask.** Its weights end near the best ones, and what it recalls decides what it does | They stayed where they began; or the present view and Mamba do the work | Search for better weights on the trained agent. Give it another world's memories. Hand it the right memory: does it fail to find, or to use? | searching finds more than 3 points; or, on moments that need an old memory, another world's memories cost the motor less than 10 points in the mazes (the pilot: 36), or nothing measurable in Craftax |
| **3. A new organ joins by itself.** | Anything added gets used, or nothing does | At the first checkpoint organs join every memory from then on: **what came of it** (reward, ending) with **what surprised** in it, and **a broken one** that gives pure noise | the first is still ignored at the end though a search says it would help; or the broken one keeps any weight that matters |
| **4. The askers can share one key.** | They don't disturb each other because they don't use it | Claim 2. And at every update, what each asker's real step on the key does to the *other's* loss, to first order: the product of their gradients, from different streams, so that noise can't pass for agreement (after [Fifty et al. 2021](https://arxiv.org/abs/2109.04617)) | one asker's step undoes, on average, more than a tenth of what the other's own step gains |
| **5. Mamba learns the rules of its world** (Craftax; added on the 26th) | Its forecast is better for some other reason | The same life, but Mamba asks another world's past, of the same age; or nothing. And today's agent on the same steps | late in a held-out world (from step 1,265 on), its forecast of the next reward is worse than today's (the whole 95% interval above zero); or another world's past costs it nothing measurable (the interval reaches zero; today's memory: 0.1; December's surprises: 13) |

*Claim 5 in the mazes:* they have no hidden rules, and today's agent learned its rewards from walks that gave the answer away. Its reward forecasts there are read, but compared with nothing.

*Moments that need an old memory* are told by someone who forgets: the mazes' teacher and Craftax's expert are asked what they would do without what is older than 64 steps. Where they change their mind, memory is needed. *Measured* in Craftax (`needs.py`, 144 held-out worlds, the
games replayed command for command): 25% of the moments (*seen after the readings:* 20% of those awake; while the player sleeps, the game ignores its commands, and what the expert would rather do means nothing). There the motor is compared with the expert's *favourite* command: the one it gave is a draw, and is its favourite 70% of the time.

*The marks are mine, to be agreed.* Such readings are known to about 3%, hence 5. A tenth is a working value.

*How claim 3 is read* (made precise during the night, before any of its readings): an organ is **used** if blanking it changes what an asker does or foresees by a measurable amount, its whole 95% interval on one side of zero. The broken one **matters** if blanking it does, for better or for
worse. The motor: `exam.py`, field by field. Mamba: `blank.py`, the same lives with fields of its past left blank; a share given to a part that holds nothing counts for nothing, so it also reads what its questions hold. The denoiser: its shares, and the search of claim 2, which turns every field up and down.

*Why "what came of it" is the organ that joins late:* the panel says what it is worth. In the mazes the motor finds what it wants 76% of the time from the outside alone, 84% when it can also ask "where did this go well?".

## What each outcome decides

| If | Then |
|---|---|
| **All five hold** | Both agents go on to the end: about 16 hours more for Craftax and 20 for the mazes (*corrected on the 26th from the speeds of the run;* I had written 11 and 15½, from an estimate of the motor's cost made before it was built). The form becomes canonical. *Corrected on the 27th:* I had written "they are the next AP1, motor included". The motor stays out of AP1 and joins in AW1 (the user; `saccade/design/AGENT.md`, decision 3, item 6). It is here to see whether three askers can share a key while they all learn |
| **1 falls** | First, claim 2's search: do better weights bring it back? Then the form is right and its learning too slow. If the world wastes its weight on contextual fields, a world that may only ask with sensory ones is the cheapest thing to try. If neither, one more night in that world with a key for each asker. If the loss goes, sharing was to blame: one way of asking, a key each. If it stays, the world keeps its own reader, and the form is for those that search |
| **2 falls, but the best weights work when handed over** | The shape is right and learning it is the problem: look at how questions start, not at new machinery |
| **2 falls, handed over or not** | Recall isn't what the motor lacks. Stop and look at the motor |
| **3 falls** | Fields can't simply be added: each new organ needs a test of its own |
| **5 falls** | If its past is asked but tells it nothing: look at what it takes from the rows, against December's sums. The rest of the test stands without it |

## Another fifth, the mazes only (26 December, the user's decision)

**The question:** does more of the same training solve the motor's problem by itself? After a fifth its recall had only begun ([RESULTS.md](RESULTS.md)). *Written before the run went on.*

**What runs:** the mazes' agent goes on from update 5,000 to 10,000, unchanged: same games in the same order, same lessons, losses and schedule (`on.sh`). Its known faults stay too, so that time is the only thing that changes. Checkpoints at 7,500 and 10,000. About 5 hours, then an hour and a half of readings. The paired lessons that Codex proposes stay an option for later.

| Reading | Now | It is solved if |
|---|---:|---|
| **Its recall decides what it does:** what another maze's memories cost it where an old memory is needed (`exam.py`) | 1.9 points [−0.2, 4.1]; 1.0 at a tenth | **10 points or more** at 10,000: the mark of claim 2, as it stood |
| **It finds what it has only seen:** the same, for things out of view for 65 steps whose instruction has never paid | 0.7 [−1.0, 2.4] | read, no mark |
| **It does as it is told:** the same walk under two instructions that call for different commands; how often both are right (`pairs.py`, all 48 mazes) | 4% in Codex's test (10 mazes) | read, no mark. December's motor there: 41% |
| Focus, rounds, chain (`anatomy.py`); the world against today's agent at the same ages (claim 1); the shared key (claim 4) | | read, no mark |

| If | Then |
|---|---|
| **It passes 10 points** | Time was what it needed. Craftax goes on too |
| **It grows, and stays below** | We look at the curve together: how much longer, or a start |
| **It doesn't grow** (under 4 points) | More of the same isn't enough. A start, or lessons in which the memory decides |

*Read on the night of the 26th:* 5.5 points [1.8, 8.9], the middle case ([RESULTS.md](RESULTS.md#another-fifth-the-mazes-is-time-all-it-needs)).

**What this can't tell:** time from experience. In its second fifth the agent meets many walks again under another instruction, about five times more often than in the first (Codex's count, `20261226_memory_review/EXPOSURE.md`). If it gets there, we will know that nothing had to be added, not which of the two did it.

## The eye stays as it is (I had proposed otherwise)

I had said the eye would ask too. Our own record says it has no use for it yet: two studies in December, its own question and an address shared with others, gained nothing (`20261219_phase4`, `20261220_joint_init`). The panel then showed that memory's doubt tells where the world will be wrong. So I checked whether it also tells what a look is worth.

*Measured* ([eye_need.txt](eye_need.txt)), at 576 moments of Craftax and 480 of the mazes, all 49 looks scored by the eye's own teacher: how strong the match is, how much memories disagree, how far they are from what is seen, whether the spot was ever looked at. **None goes with a look's worth: correlations of 0.04 at most.** Added to
what Craftax's eye already predicts, they bring −0.005 nats [−0.016, +0.005]; the eye alone brings +0.013 [+0.002, +0.024].

**Why:** the eye is paid for the next frame only, and memory has nothing to say about that. It gets a reason to ask when a look can pay later, through what everyone recalls. The means exist (`20261224_look_credit`); these two worlds leave it little to gain. The rover's camera should.

## Also read, with no claim

- What each question ends up leaning on, asker by asker, against what the panels found. **A prediction (the user's old split between sensory and contextual evidence, 26 December):** starting neutral, the world comes to lean on look, light and recency, Mamba on belief, display, outcomes and surprise, the
  motor on both. We build no wall: in the mazes the motor finds its goal 76% of the time by sensory cues, 73% by contextual ones, 84% by both; the rover's best question crosses the wall ("when the ground looked like this, how much did I slip?"); and someone would have to say, for each new organ, who may use it.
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
- **Where it would show:** Craftax, places that changed, after a tenth of the training, about two hours in. If it is lost, claim 2's search says at once whether more recency brings it back.

## What else could go wrong

| Risk | What we'd see, and when |
|---|---|
| Without a picture of the goal, the motor may never learn to imagine it | The first checkpoint: does what it recalls show the thing? It can start from another part, "where this instruction went well" |
| The motor's gradient drowns the world's in the shared key | Claim 4's reading, at every update from the start |
| 6 GB of graphics memory | The rehearsal: 4.2 to 4.4 GB, as today's agents (4.0 to 4.1); the motor's part runs after the world's has been freed |
| At its second half, a full training reads blocks of 256 steps: Mamba's newest memory would then be up to 256 steps old | Not in this test. To settle before going on to the end. *Proposed on the 26th:* stay at blocks of 64, and take a step every four blocks as today's agents do in that half. Long blocks save no time (*measured* in today's agents, per 1,024 frames: 1.72 s against 1.57 in Craftax, 2.44 against 2.45 in the mazes). They were meant to teach Mamba's own state over longer spans; what it asks of the store needs no such lesson |

## What was checked before the run

**The comparison is fair.** *Measured:* at the first update, every loss of the new Craftax agent equals AP1.5's to the last digit logged (nine losses): same weights, same games, same looks, same noise, and a memory that says nothing yet. In the mazes the pictures' loss is equal too; only what
hears the redrawn instruction differs, in the fourth digit.

**Trials** (`test_asking.py`, 6; `test_arm.py`, 14 in each world, on real games):

| What | Against |
|---|---|
| The denoiser's asking, Mamba's and the motor's | the formula written out plainly, question by question; gradients too |
| What each memory holds, and when | the recorded game: what came and what surprised arrive one step later, never at a life's end |
| Nothing comes from later | later frames, rewards and commands changed: no prediction moves before them. A frame's own reward, changed alone, tells nobody anything about that frame |
| Mamba's past | its own world's rows, from before the chunk; emptied when another world begins, in the middle of a chunk too |
| The eye's compiled pass and the trainer | the same beliefs for the same looks |
| Everything else begins as before | the first weights and both random states of today's agents |
| The lessons | the command given, never a random one; in the mazes the teacher's, for the redrawn instruction, with its rewards |
| Who disturbs whom | made-up gradients with known quarrels, under noise ten times larger |
| The motor can learn at all | two streams learned by heart |
| A training stopped and started again | the same training uninterrupted: no farther apart than two uninterrupted ones (one part in 10,000 to a million) |

**Rehearsals at full size,** in both worlds: stores full, organs joining, the eye's release, a checkpoint, the monitor, a second life from that checkpoint. Peaks of 4.2 and 4.4 GB of 5.7, no allocation refused.

**Mistakes of mine that this caught:**
- The motor's present held the reward of the very next frame. Hidden now.
- My first reading of claim 4 took small steps and read the losses again: the steps changed them less than rounding does. Replaced by the product of the gradients, at every update.
- Comparing the two agents' errors in their own codes: each agent's codes are its own. Now in pictures.
- The motor cost three times what I had planned (I had left out its clean pass over the world), and the card was full to the last megabyte. It now watches half of the streams, the denoiser's gradient is computed with a quarter of the arithmetic, and the peak is back near today's.
- A sum over four heads that the kernel compiler (Triton 3.7.1) silently counts twice. Found by finite differences; without the guard against it, the trial fails.
- Surprise, left out of the design without a word (above).

**A suspicion that was wrong:** that the denoiser could find the reward of the frame it is drawing in the row before it. It can't: it asks only what is older than its four-frame window. A trial guards it now.

## Files

- **The form:** `asking.py` (fields, the key, the question, the denoiser's kernels), `motor.py` (the motor and how it learns), `watch.py` (what it watches). `edits.py` and `build.py` make each world's package from the one its finished agent was trained with, by exact replacements; Mamba's asking is in
  `edits.py`.
- **The judges:** `judge.py` (claims 1 and 5), `exam.py` (claims 2, 3 and 4), `blank.py` (claim 3 for Mamba), `needs.py` and `needs_maze.py` (which moments need an old memory).
- **Another fifth:** `on.sh` trains and reads; `pairs.py` (the same walk under two instructions), `codex_pairs.py` (Codex's own 386 pairs, on any checkpoint), `by_heart.py` (the exam on mazes that it learned from; added while the readings ran). `results.py` makes all the tables.
- **The night:** `night.sh` trains and judges both agents, one after the other; `rehearse.py`. `run.sh` runs everything.
- **Checks made for the plan:** `fields.py`, `eye_need.py`, `recency.py`, `motor_time.py`, with their `.txt`, and `measured.txt`.
