# The first maze motor

**For:** the user and Codex. 25 December 2026. One training run, one seed, the world and the eye frozen. [Plan](PLAN.md), [design](DESIGN.md).

## The pilot (3,000 updates, 1¾ hours): it plays, from its memory, but it asks only one thing

**A mistake of mine limits everything below.** The motor has eight tokens so that it can ask eight different things. I gave all eight the same input and nearly the same start. Training made them copies: 0.1 to 0.2% apart. It asked 4 questions a step, eight times each, not 32. Last night's small motors gave each token its own view of the input, and I had dropped that. The next motor has it back.

| Official score | The pilot | Its teacher | Remembers 64 steps | Sees only the present |
|---|---:|---:|---:|---:|
| Small mazes (24, 1,000 steps) | **15.2** [10.9, 19.4] | 26.6 | 19.2 | 7.3 |
| Large mazes (24, 4,000 steps) | **15.5** [8.1, 24.2] | 73.4 | 14.5 | 8.5 |

*The last three are scripted players on the same mazes ([20261224_maze_score](../20261224_maze_score/RESULTS.md)). Saccade is given its exact position and depth.*

**Same command as the teacher, on 48 held-out recorded games:**

| After | All | In view | Must remember the thing | Explores | Error (nats) |
|---|---:|---:|---:|---:|---:|
| 800 updates | 63.2% | 86.2% | 66.1% | 45.6% | 0.852 |
| 1,500 | 66.8% | 88.2% | 69.1% | 51.7% | 0.779 |
| 2,300 | 69.5% | 90.9% | 72.1% | 53.9% | 0.704 |
| 3,000 | 70.2% | 91.3% | 72.2% | 56.2% | 0.687 |

### What its questions do

`rounds.py`, on 8 held-out large mazes: few, so read the size of the numbers, not their decimals. Points of agreement with the teacher lost when something is taken from the finished motor:

| Taken away | All moments | The thing's old place decides | Old walls decide |
|---|---:|---:|---:|
| Nothing (agreement) | 64.7% | 69.9% | 34.7% |
| All answers from memory | 15.5 [9.8, 22.0] | **28.2** [16.8, 38.4] | −4.9 [−11.2, 2.4] |
| Its memory, for another maze's | 21.8 [14.2, 29.3] | 36.3 [18.2, 53.4] | 1.5 [−8.7, 11.8] |
| Round 1; 2; 3; 4 | 2.7; 4.5; 0.5; −0.3 | 4.8; 8.3; 1.1; −0.1 | 0.6; 1.2; −3.3; −1.8 |
| **The chain:** every question formed before any answer is seen | 0.7 [0.1, 1.5] | 1.7 [0.2, 3.9] | −1.2 [−2.5, 0.4] |

- **It uses its memory to find the thing asked for.** The same question serves in each round, and either of the first two nearly replaces the other. The last two add almost nothing.
- **It hardly chains.** Its later questions do move when they are blinded (28 to 45% of their attention), but its commands don't change.
- **It doesn't use old walls.** The works on planning from memory would predict that ([20261225_way_of_asking](../20261225_way_of_asking/PLAN.md)), and so would eight copies of one token. This run can't tell which.

### What it doesn't show

- **Why it loses.** Added after replaying its 24 small official games (the same scores to the point; `official-9.pt` beside its weights). In 8 it stops scoring in the first half, for good. **In 7 of those 8 it knows where the thing is,** and the thing isn't in view. It turns left, right, left, right on the spot, 65 to 96% of its commands, half sure of each. It was never
  taught to keep to a decision. That is no failure of memory.
- Whether the score comes from memory: the run with memory cut to 64 steps was dropped, since the motor is being replaced.
- One seed; scores swing a lot from maze to maze: 1 to 32 in the small ones, 0 to 79 in the large. In 11 of the 24 large ones it scored 5 or less; in two, 63 and 79, like its teacher.

## Evaluation made faster

The judge plays 12 mazes at once instead of 8, with one simulator process each; reads up to two million memories at a time instead of half a million; and the teacher comments while the network thinks. Old and new play the same games bit for bit (4 mazes, 120 steps, drawn commands: pictures, commands, rewards, labels). A step takes 93 ms for 12 mazes at the start and 183 ms with 3,900 steps of memory, so a condition should take about 20 minutes, not 36.

## The next run: the same, with a view of its own for each token

Same budget, lessons, mazes and seed. The log now says how far apart the tokens are.

**Stopped by the user's decision after its first exam (update 800),** level with the pilot at the same point: 62.7% like the teacher against 63.2%, 66.0 against 66.1% when it must remember, 44.1 against 45.6% when it explores. Its tokens stayed different, about 14% apart. Two of last night's small motors already suggested it: with clearly different questions one did no
better (`20261225_free_questions`). So the copies were a mistake, but probably not what holds the motor back.
