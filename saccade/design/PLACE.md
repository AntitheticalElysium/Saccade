# Where am I? A learned sense of place

**For:** the user, and Codex as reviewer. **Status, 28 December 2026, night.**
**Agreed** (the user, 27 December): a running belief of the place, with its doubt; Mamba as its judge, asking the memory at every step; no graph of positions, no list of guesses, no rule about which memory to prefer. It has to be learned inside AP1 (28 December), from recordings that may lack true positions and distances.
**Proposed here, after the night's tests, and not yet agreed:** its own movement as the teacher, in place of the next picture; and memories that settle for a while before their place is final.
**Not met yet:** learning from recordings whose movement is poor, or that lack distances (sections 3 and 5).
**Behind it:** [movement teaches sight](../../artifacts/experiments/20261228_motion_teaches_sight/RESULTS.md) (mine) · [distance and movement from pictures](../../artifacts/experiments/20261228_sensed_place/RESULTS.md) (Codex) · [the sense of place](../../artifacts/experiments/20261227_spatial_belief/RESULTS.md) and [Codex's review of it](../../artifacts/experiments/20261227_localization_review/RESULTS.md) · [asking again](../../artifacts/experiments/20261227_mamba_rounds/RESULTS.md).

## In short

> **Movement is right over a short way and wrong over a long one. Sight is the other way round. So each helps the other.**
> 1. **Movement teaches sight,** wherever it was recorded well: how far things are, and which looks belong to one place.
> 2. **Over a long way, sight corrects movement:** at every step Mamba asks the memory "where have I seen this?".
> 3. **Once a stretch is over, it settles:** what its end has revealed is carried back along it, and its moments are filed for good.

It is what the world already does, turned round. The world hides the look and foresees it from the place. Here the agent hides its place and finds it from the look. Both complete an experience that has a blank in it, with the same memory and the same way of asking.

**No second network, no graph of positions, no explicit loop closure, no list of guesses, no rule about when to ask or which memory to prefer.**

## 1. One step

```
                       the sensed step
                             │
 1 MOVE            the place I believed in moves along
                             │
 2 FORESEE         the world draws the next picture from there
                             │
 3 SEE, ASK        the real picture arrives, and Mamba asks, three times over:
                             │         "where have I seen these surfaces?"   ──► places
                             │         "when was it like this?"  (as today)  ──► moments
 4 JUDGE           a small spatial head reads Mamba: how far to trust what it recognised, and how unsure it is
                             │
 5 FILE            this moment goes under that place, with Mamba's belief beside it
                             │
 6 SETTLE          when the stretch is over: what its end revealed is carried back along the last 128 steps. Older places are final
```

- **The world never draws a picture from a place refined by that same picture:** it would be told the answer. Hence the order. Nor may it be given a doubt that the picture has already changed: Codex caught my prototype at that. What the judge adds to the doubt counts from the next step on.
- **The last four pictures, which the world sees directly, stay tied to the present by the sensed steps.** Otherwise every right correction would tear them away from the present, and look like a mistake.
- **In a dream there is no sight:** the place goes on with the foreseen steps.

## 2. How the place is found: the memory fills the blank

One formula, the agreed one. A memory's score is how much its look is like what is seen, less how far it lies from where the agent now believes that surface to be. Summed over the memories, it says how well a place fits all that is seen.

- **The place that fits best is one step up that hill,** worked out in closed form; three rounds, three steps. How steep the hill is says how sure sight is, in each direction. Along a bare wall it is flat: sight says nothing there.
- **The step is weighed against the counted place by the two doubts** (a Kalman step), for a whole stretch of 64 frames at once ([Särkkä & García-Fernández 2021](https://arxiv.org/abs/1905.13002)). So Mamba still trains in one pass, its rounds before its fourth, fifth and sixth layers.
- **What Mamba adds is judgement:** how much to trust each answer now, and how fast the doubt grows. It hears what came back, how well it fits, how old it is and how unsure the agent was then.
- **What it needs from the memory is there already:** the looks' part of the shared key, each surface's place, and two more numbers per moment, the doubt.

## 3. What teaches it

**The lesson.** Each stream feels its movement worse than it was recorded, by a degree of its own, from not at all to a poor robot's; now and then it slips without feeling it. It lives by what it feels, and files its moments where it believes itself to be. The answer: where the *recorded* movement says it went. The denoiser learns a picture by taking the noise off it; this learns a place by taking the noise off it. It needs no extra pass, and no world that can already draw.

**It needs movement that was recorded well.** The mazes' recordings are exact, so AP1.6 can use it. Taught by a poor robot's recordings it fails (10% of old memories within 25 cm; 16% with a lesson that asks only for the way back after being displaced on purpose, against 44%): they are half a metre off after 50 steps, so they can't teach even over a short way, and the memories filed by them are too misplaced to practise on. A good robot's are 0.2 m off after 50 steps and
0.75 m after 1,000. **Whether that is enough isn't tested.** It decides whether real recordings can teach it, or whether the agent must learn its place in simulators first.

**Why not the next picture, as I had proposed.** Codex tested it on the finished maze agent: it points the right way for 74% of shifts, but 39% when there is also a turn, and a better picture can come from a *worse* place that dodges the old memories. And in AP1 it can't work at first: the world can't judge a place before it can draw.

**In brains:** a fly's compass learns what the scenery says from the fly's own turning ([Fisher 2019](https://doi.org/10.1038/s41586-019-1772-4), [Kim 2019](https://doi.org/10.1038/s41586-019-1767-1)). Kittens that were carried saw as much as those that walked, and didn't learn depth ([Held & Hein 1963](https://doi.org/10.1037/h0040546)). A leading model of the hippocampus is taught its place by the count of its steps ([Whittington 2020](https://doi.org/10.1016/j.cell.2020.10.024)).

**What it gave** (a small module alone, no world model, unseen mazes of 1,000 steps, a poor robot's movement):

| | How far off | Old memories within 25 cm of where it looks for them |
|---|---:|---:|
| Never asks | 1.69 m | 7% |
| The best judge I had made by hand | 0.88 m | 34% |
| **Taught by its own movement** | **0.55 m** | **44%** |
| ... and with looks that belong to other surfaces | 0.67 m | 33% |
| ... and without anything older than 64 steps | 1.42 m | 9% |

Its recordings' movement was exact. When its own is exact too, it stays within 3 cm.

## 4. When a memory's place becomes final

**What limits it is no longer its sight, but its map.** With memories filed where it truly was, the same module stays within 0.21 m. Its own were filed while it was drifting, and stay where they are. Under that rule even a perfect recogniser gets only 36% of old memories within 25 cm (`ceiling.py`).

**So a memory should settle before it is final.** On 24 mazes never read before (within 25 cm; a lighter setting than above):

| | Small mazes | Large mazes |
|---|---:|---:|
| Files each moment at once, for good | 40% | 17% |
| **Carries back what a stretch's end revealed, over the last 128 steps** | **49%** | **23%** |
| ... and lets those 128 steps ask the memory once more | 54% | 28% |
| ... or any two older stretches, instead | 50% | 28% |

- **I'd start with carrying back alone.** It is a closed form and costs nothing. To ask once more, Mamba would have to live those steps a second time; the checkpoints can tell whether that is worth it.
- **Old memories needn't move.** Repairing the last 128 steps does as well as living any part of the past again. So the agreed rule holds, after a short delay: a moment's place is worked out while it is fresh, then left alone.
- **It resembles the brain's replay.** Right after a run, rats replay their path backwards from where they are, even after a single lap ([Foster & Wilson 2006](https://doi.org/10.1038/nature04587)). In the model of [Evans & Burgess (2019)](https://papers.neurips.cc/paper_files/paper/2019/file/aa68c75c4a77c87f97fb686b2f068676-Paper.pdf), replay is what corrects the map, and such backward sequences come out by themselves.
- **What it costs:** its doubt gets too small: inside its own 68% ring 43% of the time when it carries back, 32% when it also asks once more, 53% with neither. It never trained with settling; whether it learns to be honest again when it does is open. Codex finds the same gain and the same flaw on other readings.

## 5. How far is what I see?

A place can only be recognised if surfaces lie where they should, and two thirds of what recognition brings comes from the *shape* of the place.
- **If the robot senses distance** (the rover does), it is used.
- **If not, the eye estimates it, and movement teaches that too:** how much a surface shifts between two views, when I know how I moved, says how far it is. Codex learned it without labels: 89 to 91% of distances within a factor of 1.25. With nothing but the movement's speed as a guide, a single camera learns true distances ([PackNet, 2020](https://arxiv.org/abs/1905.02693)).
- **The price today:** given such estimates without having trained on them, my module goes from 0.50 to 0.66 m off (Codex). It should learn with the distances it will live with.
- **Pictures without any movement can't teach either:** a camera alone can't tell a small near thing from a large far one. Such recordings can still teach looks.

## 6. Inside AP1, from the first update

| | |
|---|---|
| **What the recordings must hold** | pictures, commands, and a well recorded movement (the mazes': exact). Distances if they were sensed; else the eye's guesses, on which this hasn't been trained yet |
| **From the first update** | every stream lives by its own places: the world draws from them, the memory is filed under them. What it feels of its movement is made worse little by little, over the first fifth of the training. Otherwise the world would first meet a memory full of misplaced moments, and learn to ignore it |
| **Added losses** | two, both answered by the recorded movement: where am I; and, without a sense of distance, how far is it |
| **Added cost** | my module alone, unoptimised: about 0.4 s per update for 16 streams of 64 frames, 12 surfaces a frame, 2,048 memories, three rounds. Too much for a run that should fit in 13 hours: it needs a kernel of its own, as the denoiser's asking has |

**What changes in the code** (the maze package first; `saccade/` only once judged):
- **The store** files under the believed place, with two more numbers for the doubt. It is asked from the place counted before the picture.
- **Mamba's rounds** (`Recollection`) also ask about the surfaces in view, and hear what came back; a small spatial head after each.
- **The world,** when in doubt, is offered an old memory in one cell drawn within the doubt around its point.
- **The trainer** makes what each stream feels of its movement worse, and adds the two losses.
- **A test for leaks:** turn and shift the simulator's coordinates at random; nothing in the agent may change.

## 7. How we will know

At AP1.6's checkpoints, on mazes never seen; the simulator's truth is for the judges only.

| | What is read | It falls if |
|---|---|---|
| **It keeps its place** | How far off, and old memories within 25 cm, beside never asking and the ideal recogniser. Control: it asks **another maze's memories** | It closes less than half of the gap to the ideal; or another maze's memories do as well |
| **It leaves a right place alone** | Movement exact | More than 10 cm off |
| **The world gains** | Hidden places redrawn from its own places, against exact places and against counted ones | Less than half of what drift costs is won back |
| **It loses nothing** | Reward forecasts; pictures drawn from exact places | Over 5% worse than AP1.6's marks |
| **Its doubt is honest** | How often it is inside its own rings | Under half of the stated share |

Then what emerged by itself: several guesses where two places look alike; being found again after a slip; a map that remains when the memories are taken away.

## 8. Where I'm least sure

1. **Real recordings.** The lesson fails on a poor robot's, and nobody has tried a good one's.
2. **Mamba as the judge.** Tonight's judge was a small recurrent network of 64 units, trained for nothing else. Whether Mamba learns it beside its other lessons is untested. If it can't, that small network is there.
3. **Large mazes.** 23% within 25 cm and 47% within 50 cm, even when what an end reveals is carried back.
4. **Distances estimated by the eye,** when looks and distances are learned at the same time as the place.
5. **The world's patience.** At 25 cm off, today's agent draws the next picture with 2.2 times the error. One that grows up with doubt may cope better, or may learn to ignore its memory.
6. **The first hours.** The eye is untrained then. Codex's small test with an untrained eye gained little (2.1 to 1.6 m).
7. **Believing itself.** It corrects itself with memories that it filed itself. Settling makes that worse, not better.

## 9. What it replaces

- **The next picture as teacher,** with its second draw of each stretch (27 December). It missed its mark. It may still refine a place once the world draws well.
- **The first version's second network** (commit 8d08c7c4), **November's localiser** ([20261124_learned_location](../../artifacts/experiments/20261124_learned_location/RESULTS.md)) with its thresholds and its graph of positions, and **the afternoon's refitted positions** ([RESEARCH.md](../../artifacts/experiments/20261227_memory_correction/RESEARCH.md)). Refitting every position would still be the most exact map (73% within 25 cm in the simulation), if one were ever needed.
