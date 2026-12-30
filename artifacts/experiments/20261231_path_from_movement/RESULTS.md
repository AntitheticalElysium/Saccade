# Mamba feels its steps and doesn't learn to add them up

**For:** the user and Codex. 31 December 2026, night. Processor only, about 20 minutes per training. [Plan and marks](PLAN.md), written before each result. One seed.

## Short answer

- **AP1.7's long-range failure is reproduced by its six Mamba layers alone,** with nothing but their own sensed movement: no picture, no memory, no other task.
- **The spatial head and its lesson are not at fault.** With the counted place as one more sense, the same head and the same lesson are 1.6 m off after 256 steps, against 10.3 m.
- **Separating "where" from "how sure" for the position** (Codex's running test) doesn't bring the long range back here, and it ruins the short one.

## 1. AP1.7 knows more than it says

Its stored answers on 96 held-out mazes, poor sensor ([chain.py](chain.py)). Metres off:

| Steps back | Asked directly | Its own 4-step answers, chained by hand | The same, one heading bias removed | Its sensor added up |
|---:|---:|---:|---:|---:|
| 16 | 1.43 | 0.66 | 0.44 | 0.22 |
| 64 | 10.95 | 4.87 | 2.02 | 0.58 |
| 256 | 10.64 | 17.43 | **5.66** | 1.33 |

- **Saying "I haven't moved"** gives 10.56 m at 256 steps: asked directly, it knows nothing there.
- **The bias:** its 4-step headings are turned by the same amount in every maze, −2.6° at the last checkpoint and +2.9° at the one before. An output of a network drifts by that much between two checkpoints, and a path adds it up. (The bias removed was measured on the other half of the mazes.)

## 2. The same layers with movement only

One dose is AP1.7's pilot: 2,500 updates of 16 walks by 64 steps. Metres off (degrees off), 96 held-out walks, poor sensor:

| | 1 step back | 16 | 32 | 64 | 256 |
|---|---:|---:|---:|---:|---:|
| AP1.7 itself | 0.04 | 1.43 | 5.83 | 10.95 | 10.64 (90°) |
| **AP1.7's lesson, movement only** | 0.05 | 0.92 | 3.52 | 9.36 | **10.32** (91°) |
| ... twice the dose | 0.04 | 0.59 | 2.68 | 8.31 | 10.13 (90°) |
| ... three times | 0.01 | 0.40 | 1.96 | 7.23 | 10.05 (90°) |
| Position by squared error, its uncertainty apart | **0.77** | 2.09 | 3.73 | 6.56 | 9.47 (85°) |
| ... twice the dose | 0.60 | 1.74 | 3.09 | 5.40 | 9.28 (85°) |
| The same for the heading too | 0.55 | 2.57 | 4.20 | 6.76 | 10.01 (84°) |
| **AP1.7's lesson, with the counted place as a sense** | 0.03 | 0.44 | 0.67 | 0.99 | **1.62** (4°) |
| *The sensor added up, by hand* | *0.03* | *0.22* | *0.36* | *0.58* | *1.33 (4°)* |

- **A step is 0.35 m long.** With the position by squared error, the learner no longer knows its last step. It is somewhat better at 64 steps (6.6 m against 9.4), and no better than chance on heading at 256.
- **Why:** by Codex's own measurement in AP1.7, that lesson makes the pull on Mamba 2,000 times weaker for the last 4 steps, and ten times stronger beyond 64.

## 3. About the "360 times"

Codex found the lesson 360 times more sensitive to a metre of error at 1 step than at 256. Multiplied by the size of the errors themselves, the two pulls are nearly equal: 0.95 and 0.67. For the position it is mostly the unit. For the heading a real imbalance is left, 139 to 1 at Mamba's fourth layer (Codex's preflight), and it is no better here once freed.

## What this can't tell

- **Nothing about recognising a place,** or revising where two hidden places lie. Counting steps isn't understanding space. AP1.7 couldn't show either: an agent 10 m off can't be seen correcting a drift of 1.3 m.
- **Whether a full training would teach the counting.** Three doses of ten were tried. Its reach grows, slowly: at 64 steps 9.4, 8.3, then 7.2 m; nothing yet at 256. A smaller learning rate, longer lessons or another start might too.
- **What Codex's run will give in the whole agent,** which also sees. Its own snapshots will say.
- *Both freed* was stopped after one dose and *position* after two, to leave the machine to Codex's training.
