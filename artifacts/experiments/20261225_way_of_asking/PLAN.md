# One way of asking: what to test, and how to test it fairly

**For:** the user and Codex, to discuss. 25 December 2026, second version: rewritten after reading who has done this before. **Nothing here has been built or run,** except the counts and readings marked *measured*. The idea and its open questions: [EYE_AND_MEMORY.md](../../../saccade/design/EYE_AND_MEMORY.md), "Open: one way of asking".

**The questions.** Does a reader need to ask *in steps* (depth), or *many questions at once*? To find *one* memory or a *blend* (focus)? To get *several different* ones, kept apart? Does one form of question serve every consumer?

## When is a chain better, and when are many questions better?

**A chain is needed when the next question is in the last answer,** and there are more possibilities than questions to cover them. **Many at once are better when the facts don't depend on each other:** nothing waits, no mistake is passed on, and it is easier to learn. In principle a chain can do whatever a volley can, since each step may ask many things and ignore what it was told. So a volley never wins on ability, only on ease of learning, time and robustness.

| Evidence | One step | Several steps |
|---|---|---|
| Questions that need two facts ([End-to-end memory networks](https://arxiv.org/abs/1503.08895), errors, 10,000 examples) | 62% | **1.3%** |
| Questions that need one fact (same) | 0% | 0% |
| Counting (same): 1,000 examples, then 10,000 | **15.9%**, then 14.8% | 17.9%, then **6.1%** |
| Text questions with one fact ([Adaptive-RAG](https://arxiv.org/abs/2403.14403), SQuAD, exact answers) | **27.8%** | 24.4%, for 9 times the time |
| Text questions with a chain of facts (same, MuSiQue) | 13.8% | **23.0%** |
| Two independent facts to compare ([ParallelSearch](https://arxiv.org/abs/2508.09303), 2wiki) | **69.1%**, asking both at once | 62.4%, one after the other |

Counting is a warning: with little data the steps looked harmful, with ten times more they won. **Harder to learn isn't unable.**

**In our mazes, the best is one step and then a volley** (*measured*, [way.txt](way.txt)). When old walls decide the way to a thing out of view:

| How it asks | The command is right |
|---|---:|
| One volley, all old walls within 3 squares of the body | 12% (28% within 4) |
| Step by step: plan, look up the squares it crosses, plan again | 33% after one step, 55% after two, **81% after four**, 95% after eight |
| **First where the thing is, then all old walls within 3 squares of the line to it** | **88%, in two steps** |

There are at most about 24 walls that close to the line, and the motor is built to ask 32 questions a step. *(The pilot asked 4: its eight tokens were copies of each other, [RESULTS.md](../20261224_maze_motor/RESULTS.md). Its successor doesn't start that way.)*

## What others have built, and what it tells us

| Work | What they did | What it changes here |
|---|---|---|
| [Episodic Planning Networks](https://arxiv.org/abs/2006.03662), 2021 (paper; only its environments are public) | An agent in unknown places. Readers that *ask and average* (MERLIN, MRA) learned to explore, not to plan a route: 14.5 goals. **Letting the memories attend to each other,** several times with the same weights: 28.7. One round wasn't enough | The nearest to us, and a third way beside chain and volley. It may be why none of last night's four small motors learned to use old walls |
| [From memories to maps](https://arxiv.org/abs/2506.19686), 2025 (paper) | Looked inside a transformer that finds its way from memory. The route is marked *among the memories*, spreading from the goal; the decision then needs only the memories of where it stands | The same conclusion, found independently |
| [Scene Memory Transformer](https://arxiv.org/abs/1903.03878), 2019 (paper) | A robot's memories attend to each other, then one question reads them. Without the first part, its search score falls by 23.7 | The same, in realistic houses |
| [DETR](https://arxiv.org/abs/2005.12872), 2020 (paper and code) | 100 questions at once to one picture. After one round, several find the same object; once questions see each other between rounds, the duplicates go | For "several": one volley repeats itself. A second round that sees the first may be all the turn-taking we need |
| [Slot attention](https://arxiv.org/abs/2006.15055), 2020 (paper and code) | Questions compete for each thing, so that no two take the same one | The simplest tool if rounds aren't enough |
| [Masked DNC](https://arxiv.org/abs/1904.10278), 2019 (paper and code) | "The query key contains partial information (it is a partial memory)." Each question chooses **which parts to compare and how sharply**. With the masks, errors fell from 15.3% to 11.0% | It is our principle, and our motor can do the same: a question may add to what it looks for, which changes both. *Measured* on the pilot: from 0.6 to 3.4 times its head's starting sharpness, moment by moment |
| [Grokked transformers](https://arxiv.org/abs/2405.15071), 2024 (paper) | Two-step questions fail on new combinations when each step has its own weights: the second step never learned what the first knows. Shared weights repair it, slowly. Comparing two facts at once doesn't have this problem | Our four rounds each have their own weights. Not settled: sharing them did *worse* in the memory networks (11.0% against 7.9% errors) |
| [ParallelSearch](https://arxiv.org/abs/2508.09303), 2025 (paper; its code isn't reachable) | Trained on both kinds of question, one model takes 2.1 steps for independent facts and 3.6 for chains | Depth can adapt to the question. It was rewarded for that, with the kinds labelled |

**So we needn't test** that chained questions need steps, or that one volley finds duplicates. **Only we can say** whether it matters with 128 questions at hand, from the teacher's commands alone, on decisions that count.

## What the failed experiments ask of a fair test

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

## Is there a need? *(measured)*

| Need | Where | How often | Script |
|---|---|---|---|
| **One memory** | Large mazes: where is the thing asked for? | Decides 36% of the decisions when it is out of view | [mazes.txt](mazes.txt) |
| **Many independent ones** | Large mazes: which squares have I searched? | 11% of exploring decisions, 21% after step 300 | [mazes.txt](mazes.txt) |
| **A step, then a volley** | Large mazes: the old walls on the way to it | 7% of the decisions, but 52 against 72 points of score (`20261224_maze_score`) | [way.txt](way.txt) |
| **Several alike, kept apart** | **Nowhere.** No two things of a maze look alike | 0 of 120 mazes. It has to be made | [mazes.txt](mazes.txt) |
| **One event, for Mamba** | Craftax: did this already pay, *since I was reborn*? | 332,569 training cases, if Mamba's own state is cut to 64 steps; in 46,566 more, an earlier life is a match that misleads | [lives.txt](lives.txt) |

## Test A. In steps, or all at once?

The maze motor, trained on the same lessons, with one switch:

- **In steps:** as today. A later question has seen the earlier answers.
- **All at once:** the same questions, weights and reads, but every question is formed before any answer is seen, of this frame or of the frames before it (its last thoughts carry them). The answers are then given as usual.
- **Handed over:** in steps, and the place it needs to find is written into its input.

**Lessons on which each should win, with the prediction written down first:**

| Lesson | Kind | Prediction |
|---|---|---|
| The thing asked for | One fact | A tie. If not, the switch itself does harm and the test is void |
| Exploring, when squares searched long ago decide | Many independent facts | A tie in the end; all at once learns it as fast or faster |
| **"The other one"** | The second question depends on the first answer | In steps wins |
| The way there, when old walls decide | A step, then a volley | In steps wins, *if* the motor can turn walls into a way at all. The works above say it may not: then handed over fails too, and it is Test D's question |

**"The other one":** two things of a maze get the same colour. After touching one, the motor is asked for that colour again. This is foraging: not the rock I have just sampled. Recorded games can be replayed exactly with one thing repainted (*measured*: same path to the last digit, 24 s of one processor per game).

"Go to the nearest" would be a poor test: a single question solves it 91% of the time ([twins.txt](twins.txt)). "The other one" has shortcuts too:

| Shortcut | Picks the right one |
|---|---|
| The farther of the two | 49%, once 64 steps have passed since the touch |
| The one seen longest ago | 75%: 94% soon after the touch, 53% after 256 steps |
| Heading for the average of the two | gives the right command in 20% of the moments where it matters |

So it is judged only where distance and time since seen both point to the wrong one: 6,692 such moments in the 120 held-out mazes. An averaged answer can't solve it (*measured* on the motor's own codes, [average.txt](average.txt)): two memories side by side say which place goes with which look 86% of the time, their average 9%. A memory is a sum of its parts, so an average keeps the parts and loses who belongs to whom.

**What we read:** the same command as the teacher, by kind of lesson, **along the training and at the end**, on 120 mazes never seen; whether both of the two alike are found, by two questions or one after the other; then the same with another maze's memory. Intervals are about ±2 points, ±4 on old walls (25 December). One training each, so a gap under 5 points is called unresolved, not a win.

| If | Then |
|---|---|
| The predictions hold | Keep a **short chain of wide volleys**. Then ask whether the number of steps can be learned (Test C) |
| A tie everywhere, all well learned | Many questions replace the chain. Depth stays small and fixed |
| "The other one" fails in both, and **handed over** does well | Rounds that see each other aren't enough. Then, and only then, build turn-taking or competition between questions |
| **Handed over** fails too | The motor can't use such a fact. Nothing is learned about recall |

## Test B. Can Mamba recall one event? The focus question

**Claim.** A focused read recovers a fact that only one past event holds. **Rival.** A second blended read of the same size does as well. **The need:** Mamba's own state is cut to 64 steps, so that it forgets what has already paid. *(Known, 20 December: its belief that an old achievement will pay again then rises from 1% to 25%.)*

Three arms beside today's blended read, which stays: nothing; a second blended read; a focused read in the motor's form. The ordinary outcome losses and nothing else.

- **"Did it already happen?" (first lives).** A sum can answer it. The blend should do well.
- **"Did it happen since I was reborn?" (later lives).** Earlier lives are matches that mislead. Only the right event answers it.
- **The check:** remove that one event from the store, and the forecast must fall back. Remove another, and it must not move.
- **The trap:** a reader that always says "already paid" looks good on repeats. So first payments in a new life are read beside them.

This shows a capability, not a gain for today's agent: Mamba, uncut, already remembers this. It matters for worlds that outlast its state.

## Test C. Can depth be learned? Only if Test A shows that steps matter

One round that can be repeated, with a learned chance of stopping after each ([Frey et al. 2026](https://arxiv.org/abs/2603.08391)), against the fixed four. Its signature is not the average number of steps but where they go: more on dependent lessons, one on the others, as ParallelSearch's did.

## Test D. Can memories work the way out among themselves? Only if the way there stays unlearned

What the three navigation works share, and we don't have. In the form that costs least ([Episodic Planning Networks](https://arxiv.org/abs/2006.03662), appendix A.4): a set of working tokens reads the store, then they attend to each other, several times with the same weights. Our motor already has this shape, with 8 tokens. Theirs had 50 for 100 memories, and kept 92% of the full version's score. The switch would be their number, and one set of weights.

## Before Test A: a motor whose questions differ

The pilot's eight tokens were copies of each other, so it asked 4 questions a step, eight times each, and it didn't chain: with every question formed blind it lost 0.7 points out of 65 ([RESULTS.md](../20261224_maze_motor/RESULTS.md)). Comparing "in steps" with "all at once" on such a motor would mean nothing.
The repaired one is trained first, on the same budget.

## The general form

It waits for the pilot, then for Test B: the same form of question, in a second consumer with another job. If it works in both, it becomes the one way of asking. The world keeps its place rule, for its cost.

## Order and cost

Test A, then B; C and D only on their conditions. One at a time, each discussed. Test A: about half an hour to replay the games, then three trainings of about half an hour each, from the pilot's measured speed and learning curve. Test B's cost isn't measured yet.
