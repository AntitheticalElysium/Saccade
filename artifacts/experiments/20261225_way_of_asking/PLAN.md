# How Saccade should ask its memory: a programme

**For:** the user and Codex, to discuss. 25 December 2026, third version. **Nothing here has been built or run,** except phase 1 and what is marked *measured*.

The first two versions asked how to fix a motor in a maze. The user: Saccade doesn't end in Memory Maze, nor in the rover. The question is **how an agent recalls**, whatever it does and wherever it lives, and the brain is the guide. Worlds are instruments: they show whether a faculty works. They never justify one.

## How the brain recalls, and what Saccade does today

| | In the brain | Saccade today |
|---|---|---|
| **1. The cue** | The whole present state can be a cue, and any part of an event can bring back the rest ([Horner et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4506995/)). What we are after limits which parts count ([Morcom & Rugg 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3516616)) | Three cues whose parts I chose by hand: the world asks by place, Mamba by situation, the motor by look, situation, place and age |
| **2. Whether to recall** | Selective. People recall more when they are unsure what comes next. A network taught only to predict learned the same: recall when uncertain, hold back when a wrong memory would cost, ask more when things feel familiar ([Lu, Hasson & Norman 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9000961)) | Always: every reader, at every step |
| **3. Settling** | Fast recall shows one memory at a time and flickers between rivals ([Jezek et al. 2011](https://doi.org/10.1038/nature10439)). Regularities across many come more slowly ([Richards et al. 2014](https://doi.org/10.1038/nn.3736)), perhaps by a pathway of their own ([Schapiro et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5124075), a model) | The world: sharp or blended. Mamba: always a blend of everything. The motor: either |
| **4. What comes back** | The event, not an answer. The areas that were active then are active again, each in its own code ([Danker & Anderson 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2853176); the index theory, [Teyler & DiScenna 1986](https://doi.org/10.1037/0735-7044.100.2.147)). A place is turned into "from here" ([Bicanski & Burgess 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6122954), a model) | A private value for each reader. What one recalls, the others never hear |
| **5. Judging it** | Feeling that something is familiar and recalling it come apart: one patient lost the first and kept the second ([Bowles et al. 2007](https://pmc.ncbi.nlm.nih.gov/articles/PMC1995093)). After recall, a frontal area chooses among what came up ([Badre & Wagner 2007](https://doi.org/10.1016/j.neuropsychologia.2007.06.015)) | "Nothing" is a possible answer for some readers. None is told how good the match was |
| **6. And then?** | The answer goes back in as the next cue ([Koster et al. 2018](https://discovery-pp.ucl.ac.uk/10118276/1/big_loop_koster_duzel_final.pdf)). An episode unfolds forward, faster than it was lived, and skips ([Michelmann et al. 2019](https://doi.org/10.1038/s41562-018-0491-4)) | The motor: four fixed rounds. Entries are linked to what followed, but only Mamba's read uses it, one step ahead |

**What this doesn't settle.** Much of it comes from people recalling words and pictures in a scanner, and from rats on tracks. Some of it is models. It gives principles to test, not numbers to copy.

## The question underneath

**Is recall one act of the whole agent, or a private act of each part?**

- **One act, shared.** The brain has one hippocampal system; what it completes is reinstated across the cortex. In Lu, Hasson & Norman's model the cue is the whole state, and the answer is added back to that state. For Saccade: the belief asks, the event comes back into the belief, and the world, the eye, the motor and later the value read it there.
- **One way of asking, many askers.** What the hippocampus sends differs by where it goes, though its most active cells send to several areas at once ([Ciocchi et al. 2015](https://doi.org/10.1126/science.aaa3245), abstract). Our own pilot of 20 December gave three readers a common cue, and places that had changed were predicted 13% worse (`20261220_joint_init`; one short run). This is what our design says today.

Phases 2 to 4 are useful either way. Phase 5 decides between them.

## What a mechanism must pass to get in

1. **A principle of the brain,** with its evidence, and a reason why it helps any agent.
2. **We'd want it if no benchmark existed.**
3. **It serves unlike jobs or unlike worlds:** at least two consumers, or Craftax and the mazes, with the same code. The rover joins when it is there.
4. **It costs nothing where it isn't needed,** and can be used when it is.
5. **It is learned through the objectives the agent already has.** No recall loss, no rule.

A score in a game never decides. The readings are each consumer's own loss, and the recall panel of Phase 1.

## The phases

One at a time. Each ends with a discussion, and any of them may change the next.

### Phase 1. What can bring back what? *(no training)* · **Done, 25 December: [RESULTS.md](../20261225_recall_panel/RESULTS.md)**

**Why first.** Everything after depends on whether our entries are *events*, bound together, or lists of parts. We have never looked.

**The recall panel.** Take a moment from the agent's past. Hide some of its parts: what was seen, where, when, the situation, what was done, what followed. Give the rest as the cue. Does the right moment come back, and are the hidden parts right? Every combination, in Craftax and in the mazes, with the same code.

- **The brain's own test:** in people, recalling one part of an event predicts recalling its other parts (Horner). Is that so here?
- **Rival explanation:** neighbouring moments look alike, so anything seems recalled. So only moments from another visit count, more than 64 steps away, against two baselines: the newest entry, and another world's memory.
- **It decides:** whether to go on, or to mend how events are written first. **It then serves as the yardstick for every later phase.**

*Phases 2, 3, 4 and part of 6 were then measured without training, for all the askers and not only Mamba: [one operation for every asker](../20261225_one_recall/RESULTS.md). The user accepted its shape on 25 December, and that a part is simply a field of the memory. The next step is phase 7, one full test of it: [grown together](../20261225_grown_together/PLAN.md).*

### Phase 2. The cue: chosen parts, or the whole state?

**Claim.** A cue made from the whole present state, whose parts are weighted by the moment, does at least as well as the parts I picked for each reader. **Rival.** The picked parts were right, and more parts only blur the cue.

- **Three forms, same size, same number of reads:** today's hand-picked parts; the whole state with equal weights; the whole state, each question setting its own weights (the masks of [Csordás & Schmidhuber 2019](https://arxiv.org/abs/1904.10278); the motor can already do it).
- **In two unlike consumers:** Mamba, which predicts, and the motor, which acts.
- **It decides:** whether a cue is something we design or something the agent learns. Watch places that have changed, where December's common cue failed.

### Phase 3. Whether to recall

**Claim.** A learned gate, fed by the agent's own uncertainty and by how familiar the moment is, avoids harm from wrong memories. **Rival.** An empty answer already does that.

- **Where a memory can mislead,** which we have in number: an earlier life in the same world (46,566 training cases, *measured*, [lives.txt](lives.txt)), a place that has changed, a look-alike.
- **Three forms:** always recalling; an empty answer; a gate.
- **Its signature is Lu's:** open when the present leaves a gap, closed when recent events already fill it.
- **It decides** whether recall is an act that the agent chooses, and whether readers should be told how good a match was.

### Phase 4. One event, several, or the gist?

**Claim.** An agent needs both: single events, and what many have in common. A blend can't give the first (*measured*, [average.txt](average.txt): from the average of two memories, which place goes with which look is known 9% of the time, 86% from the two side by side). **Rival.** A second blend of the same size does as well.

- **One event:** Mamba, its own state cut to 64 steps. "Did this already pay, *since I was reborn*?" 332,569 training cases. Remove that one event: the forecast must fall back. Remove another: it must not move.
- **Several, kept apart:** two past events that fit the cue equally well and differ in what followed.
- **The gist:** today's blend, which must lose nothing.
- **It decides** whether there are one or two kinds of recall, as the two pathways suggest, and whether rivals need to take turns.

### Phase 5. What comes back, and who hears it?

**Claim.** One recall into the belief, the whole event, serves everyone. **Rival.** The belief is too narrow (256 numbers), and each part must ask for itself.

- **Two forms with the same number of memories read:** private recalls, as today; or one recall inside Mamba, which the world, the eye and the motor hear only through the belief. The world keeps its reading by place in both: completing a view is closer to perceiving than to remembering an event.
- **Two signs to look for:** a part that never asked is helped by what another part's cue brought back; and nobody loses.
- **It decides the question underneath.**

### Phase 6. And then? From one recall to the next

**Claim.** The answer should become the next cue. **Rivals:** many questions at once; or a deeper reader.

- **First across moments:** what was recalled is in the belief, and the belief asks again at the next step. That is depth for free, and it is the brain's loop.
  **Wrong for Mamba as built** (found on 27 December): its question is formed below the layer where the answers enter, so it never hears them ([20261227_mamba_rounds](../20261227_mamba_rounds/RESULTS.md)).
- **Then within a moment,** and only if that isn't enough: a round that can repeat, and a learned number of rounds.
- **Then forward in time:** following an event to what came after it. It is also the road to replay and to dreams.
- **Known already, not to be tested again:** neither way is better in general (table below).

### Phase 7. Grown together

Whatever has passed, as one faculty, present from the first step of a new AP1, in more than one world. Against today's three readers: every consumer's own loss, the recall panel, the cost. Only then does it become canonical, and AW1's motor and eye, then AL1's value and dreams, are built on it.

## What we already know

**Asking in steps, or many questions at once?** A chain is needed when the next question is in the last answer. Many at once are better when the facts are independent: quicker, easier to learn, no mistake passed on.

| Evidence | One step | Several steps |
|---|---|---|
| Questions that need two facts ([End-to-end memory networks](https://arxiv.org/abs/1503.08895), errors, 10,000 examples) | 62% | **1.3%** |
| Questions that need one fact (same) | 0% | 0% |
| Counting (same): 1,000 examples, then 10,000 | **15.9%**, then 14.8% | 17.9%, then **6.1%** |
| Text questions with one fact ([Adaptive-RAG](https://arxiv.org/abs/2403.14403), SQuAD, exact answers) | **27.8%** | 24.4%, for 9 times the time |
| Text questions with a chain of facts (same, MuSiQue) | 13.8% | **23.0%** |
| Two independent facts to compare ([ParallelSearch](https://arxiv.org/abs/2508.09303), 2wiki) | **69.1%**, asking both at once | 62.4%, one after the other |

Counting is a warning: with little data the steps looked harmful, with ten times more they won. **Harder to learn isn't unable.** So we read learning curves, not only ends.

**Works read for this** (code too where it is public):

| Work | What they did | What it changes here |
|---|---|---|
| [Episodic Planning Networks](https://arxiv.org/abs/2006.03662), 2021 (paper; only its environments are public) | An agent in unknown places. Readers that *ask and average* (MERLIN, MRA) learned to explore, not to plan a route: 14.5 goals. **Letting the memories attend to each other,** several times with the same weights: 28.7. One round wasn't enough | **Not a mechanism to copy.** Its agent didn't know where its memories lay from each other; ours do. And it would put a small planner inside the memory, where we agreed that memory keeps and readers ask |
| [From memories to maps](https://arxiv.org/abs/2506.19686), 2025 (paper) | Looked inside a transformer that finds its way from memory. The route is marked *among the memories*, spreading from the goal; the decision then needs only the memories of where it stands | The same conclusion, found independently |
| [Scene Memory Transformer](https://arxiv.org/abs/1903.03878), 2019 (paper) | A robot's memories attend to each other, then one question reads them. Without the first part, its search score falls by 23.7 | The same, in realistic houses |
| [DETR](https://arxiv.org/abs/2005.12872), 2020 (paper and code) | 100 questions at once to one picture. After one round, several find the same object; once questions see each other between rounds, the duplicates go | For "several": one volley repeats itself. A second round that sees the first may be all the turn-taking we need |
| [Slot attention](https://arxiv.org/abs/2006.15055), 2020 (paper and code) | Questions compete for each thing, so that no two take the same one | The simplest tool if rounds aren't enough |
| [Masked DNC](https://arxiv.org/abs/1904.10278), 2019 (paper and code) | "The query key contains partial information (it is a partial memory)." Each question chooses **which parts to compare and how sharply**. With the masks, errors fell from 15.3% to 11.0% | It is our principle, and our motor can do the same: a question may add to what it looks for, which changes both. *Measured* on the pilot: from 0.6 to 3.4 times its head's starting sharpness, moment by moment |
| [Grokked transformers](https://arxiv.org/abs/2405.15071), 2024 (paper) | Two-step questions fail on new combinations when each step has its own weights: the second step never learned what the first knows. Shared weights repair it, slowly. Comparing two facts at once doesn't have this problem | Our four rounds each have their own weights. Not settled: sharing them did *worse* in the memory networks (11.0% against 7.9% errors) |
| [ParallelSearch](https://arxiv.org/abs/2508.09303), 2025 (paper; its code isn't reachable) | Trained on both kinds of question, one model takes 2.1 steps for independent facts and 3.6 for chains | Depth can adapt to the question. It was rewarded for that, with the kinds labelled |

## Still open, and what is known (moved here from the memory design, 25 December)

### Rival memories: kept apart, or averaged? (phase 4)

- **Fast recall keeps them apart, by taking turns.** When a rat's surroundings are switched at once, its recall network flickers between the two places, often with a
  complete replacement from one cycle of about 125 ms to the next, "rather than sliding through a continuum of intermediate activity states" ([Jezek et al. 2011](https://doi.org/10.1038/nature10439)).
  At a fork, the two possible paths alternate in the same way ([Kay et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7126188)). In people, competing memories come back at
  different moments of the same rhythm ([Kerrén et al. 2022](https://elifesciences.org/articles/80633); seen after repeated recall).
- **Blending exists, slowly or by another path.** Mice that met many goal places match their distribution better after 30 days than after one ([Richards et al. 2014](https://doi.org/10.1038/nn.3736)).
  A model of the hippocampus gives single episodes and regularities a pathway each ([Schapiro et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5124075)). People's choices
  are explained better by recalling single past outcomes than by a running average ([Bornstein et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5490260)).
- **A chain brings back several, but not all, and only if it doesn't turn back.** In a model that predicts how many words people recall, each word calls the one most like it, except the
  one just recalled. It ends up going round in circles: about √(3πM/2) of M are found ([Naim et al. 2020](https://arxiv.org/abs/1905.02403)).
- **Focus is not binary, but success may be.** People either fail to recall a place or recall it with varying precision
  ([Harlow & Yonelinas](https://pmc.ncbi.nlm.nih.gov/articles/PMC4466092)). In the model closest to attention, a cue can settle on one memory,
  on the average of a few alike, or on the average of all ([Ramsauer et al. 2020](https://arxiv.org/abs/2008.02217)).
- **What an average loses,** measured on the motor's codes (`20261225_way_of_asking`): two memories side by side say which place goes with which look 86% of the time, their average 9%.
  An entry is a sum of its parts, so an average keeps the parts and loses who belongs to whom.
- **Ours:** every question returns one average. The motor is built to ask 32 at a time, and each could settle on a different match, but nothing makes
  them differ. In the pilot they didn't: 4 questions, eight times each.
- **Candidates:** taking turns, where a later round passes over what an earlier one found (the world's newest-first heads already do this along
  time); or returning the best few as separate answers. "Several" must mean several places or events, not several sightings of one.
- **The need:** in mazes each thing has its own colour, so rival matches are rare. Similar situations that ended differently are the real case.

### How many times to ask: can it be learned? (phase 6)

| | Who decides the depth | How |
|---|---|---|
| [LoopFormer](https://arxiv.org/abs/2602.11451) (read in full) | **The user.** Its authors name depth per input as future work | One block repeated, told where it is and how big its step is. A short route is trained to end where the full one does. 1.5 times the training computation |
| [T-LoopFormer](https://arxiv.org/abs/2609.15160) | Each token, before it starts | A small router reads its first state. 3.7 loops of 8 on average |
| [Frey et al. 2026](https://arxiv.org/abs/2603.08391) | Each token, at every loop | A learned chance of stopping weighs every loop's result. The ordinary loss alone; no penalty on depth |
| [MEMO](https://arxiv.org/abs/2001.10913) | The reader of a memory, at every hop | It stops once its attention no longer moves, as in a model of human recall (REMERGE). Trained by reward, with a cost per hop |

- **What fits us:** Frey's stopping needs no new objective and no rule, and MEMO's signal is the natural one for a memory: ask again while the
  answers still change. LoopFormer's training is the shortcut idea our denoiser already uses. It would make depth adjustable, not learned.
- **A warning from LoopFormer:** simply stopping early in a looped model gives states that barely change from loop to loop. Depth has to be trained for.
- **What stands in the way:** the motor's four rounds have their own weights, each beside another pair of the world's layers. Learned depth needs a
  round that can be repeated.
- **First reading, without training:** in the finished motor, does leaving out each round change its choices, and do its questions differ?

**A chain, or many questions at once?** Neither is better in general. A chain is needed when the next question is in the last answer; independent facts are better asked for together, being easier to
learn and quicker. When old walls decide the way in a large maze (measured without a model, `20261225_way_of_asking/way.txt`), one volley around the body gives the right command 12% of the time, a pure chain 81%
after four steps, and one step followed by a volley 88%: first where the thing is, then all the old walls near the line to it.

## What our failed experiments ask of a fair test


| Rule | Where we learned it |
|---|---|
| **Count the need before training.** No need, nothing learned | Mamba's December read had 10 training cases of a cross-life fact (`20261220_joint_init`). The read of 18 December learned no use for memory at all (`20261218_memory_in_belief`) |
| **Hand the answer over in one arm.** If the consumer can't use it when it is given, the test says nothing about recall | Craftax's hidden rules, given outright, changed nothing (1.003 times the error, `20261220_law_demand`) |
| **The question must be able to start:** like compared with like | 0 of 9 fits started from unrelated codes (`20261220_retrieval_learnability`) |
| **One switch between the arms,** same weights, lessons and code path | "The live loop runs away" was a cut gradient in one arm only (`20261223_own_errors`, corrected by Codex) |
| **Compare with another world's memory,** or with the one event removed. Never with an empty memory | Most of Mamba's gain was "what kind of world is this" (`20261221_phase5`) |
| **Rule out "the newest wins"** | The one head that stayed open on 18 December was a delay line of five steps (`20261218_memory_in_belief`) |
| **In the agent's own reader,** not a small probe | Small readers promised 4 to 7 times too much (`20261223_mamba_write_depth`) |
| **Read learning curves, not only the end** | Counting, above |

**Lessons the pilot motor added** ([RESULTS.md](../20261224_maze_motor/RESULTS.md)): look at what the parts really do before comparing them (its eight tokens were copies), and look at the agent living before proposing a cure (it lost games in which its memory had the answer).
