# One way of asking: what to test, and how to test it fairly

**For:** the user and Codex, to discuss. 25 December 2026. **Nothing here has been built or run,** except the counts and readings marked *measured*. The idea and its open questions: [EYE_AND_MEMORY.md](../../../saccade/design/EYE_AND_MEMORY.md), "Open: one way of asking".

**The questions.** Does a reader need to ask *in steps* (depth)? To find *one* memory or a *blend* (focus)? To get *several different* ones, kept apart? And does one form of question serve every consumer?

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

## Is there a need? *(measured)*

| Need | Where | How often | Script |
|---|---|---|---|
| **One memory** | Large mazes: where is the thing asked for? | Decides 36% of the decisions when it is out of view | [mazes.txt](mazes.txt) |
| **A chain:** what you look for second depends on what you found first | Large mazes: the old walls on the way to it | 7% of those decisions, but 52 against 72 points of score (`20261224_maze_score`) | [mazes.txt](mazes.txt) |
| **Many at once** | Large mazes: which squares have I searched? | 11% of exploring decisions, 21% after step 300 | [mazes.txt](mazes.txt) |
| **Several alike, kept apart** | **Nowhere.** No two things of a maze look alike | 0 of 120 mazes. It has to be made | [mazes.txt](mazes.txt) |
| **One event, for Mamba** | Craftax: did this already pay, *since I was reborn*? | 332,569 training cases, if Mamba's own state is cut to 64 steps; in 46,566 more, an earlier life is a match that misleads | [lives.txt](lives.txt) |

## Test A. In steps, or all at once? One experiment for depth and for "several"

**Claim.** Asking in steps finds what one volley of questions can't. **Rival.** With 128 questions at a time, order doesn't matter. **The switch.** The maze motor, trained twice on the same lessons:

- **In steps:** as today. A later question has seen the earlier answers.
- **All at once:** the same questions, weights and reads, but every question is formed before any answer is seen, of this frame or of the frames before it (its last thoughts carry them). The answers are then given as usual.
- **Handed over:** in steps, and the place it needs to find is written into its input.

Three kinds of lessons, in the same training:

1. **The thing asked for.** One memory is enough, so the first two must tie. If they don't, the switch itself does harm and the test is void.
2. **The way there,** where old walls decide.
3. **"The other one".** Two things of a maze get the same colour. After touching one, the motor is asked for that colour again. This is foraging: not the rock I have just sampled. Recorded games can be replayed exactly with one thing repainted (*measured*: same path to the last digit, 24 s of one processor per game).

**Why "the other one" and not "the nearest one".** *Measured* ([twins.txt](twins.txt)): "the nearest" would be solved by a single question 91% of the time. For "the other one":

| Shortcut | Picks the right one |
|---|---|
| The farther of the two | 49%, once 64 steps have passed since the touch |
| The one seen longest ago | 75%: 94% soon after the touch, 53% after 256 steps |
| Heading for the average of the two | gives the right command in 20% of the moments where it matters |

So it is judged only where distance and time since seen both point to the wrong one: 6,692 such moments in the 120 held-out mazes.

**Why averaging can't solve it either.** *Measured* on the motor's own codes ([average.txt](average.txt)). Two memories side by side tell which place goes with which look 82% of the time, their average 8%. A memory is a sum of its parts, so an average keeps the parts and loses who belongs to whom.

**What we read:** the same command as the teacher, by kind of lesson, on 120 mazes never seen; whether both of the two alike are found, by two questions or one after the other; then the same with another maze's memory. Intervals are about ±2 points, ±4 on old walls (25 December). One training each, so a gap under 5 points
is called unresolved, not a win.

| If | Then |
|---|---|
| In steps wins on 2 or 3 | Chaining earns its place. Next question: can the number of steps be learned? (Test C) |
| They tie, and both do well | Many questions replace a chain. Depth stays small and fixed, and nothing is added for "several" |
| They tie, both do badly, **handed over** does well | Recall is the obstacle, and neither chaining nor many questions solves it. Then, and only then, build **taking turns**: a question that passes over what was already found |
| **Handed over** does badly too | The motor can't use such a fact. Nothing is learned about recall |

## Test B. Can Mamba recall one event? The focus question

**Claim.** A focused read recovers a fact that only one past event holds. **Rival.** A second blended read of the same size does as well. **The need:** Mamba's own state is cut to 64 steps, so that it forgets what has already paid. *(Known, 20 December: its belief that an old achievement will pay again then rises from 1% to 25%.)*

Three arms beside today's blended read, which stays: nothing; a second blended read; a focused read in the motor's form. The ordinary outcome losses and nothing else.

- **"Did it already happen?" (first lives).** A sum can answer it. The blend should do well.
- **"Did it happen since I was reborn?" (later lives).** Earlier lives are matches that mislead. Only the right event answers it.
- **The check:** remove that one event from the store, and the forecast must fall back. Remove another, and it must not move.
- **The trap:** a reader that always says "already paid" looks good on repeats. So first payments in a new life are read beside them.

This shows a capability, not a gain for today's agent: Mamba, uncut, already remembers this. It matters for worlds that outlast its state.

## Test C. Can depth be learned? Only if Test A shows that steps matter

One round that can be repeated, with a learned chance of stopping after each ([Frey et al. 2026](https://arxiv.org/abs/2603.08391)), against the fixed four. Its signature is not the average number of steps but where they go: more on 2 and 3, one on 1.

## The general form

It waits for the pilot, then for Test B: the same form of question, in a second consumer with another job. If it works in both, it becomes the one way of asking. The world keeps its place rule, for its cost.

## Order and cost

Test A, then B, then C, one at a time, each discussed. Test A: about half an hour to replay the games, then three trainings of about half an hour each, from the pilot's measured speed and learning curve. Test B's cost isn't measured yet.
