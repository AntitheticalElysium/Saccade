# Where am I? A learned sense of place

**For:** the user and Codex. **Status, 28 December 2026.**
**Agreed** (the user): a running belief of the place, with its doubt; Mamba asks the memory at every step; no graph of positions, no list of guesses, no rule about which memory to prefer (27 December). **The recorded movement is its teacher. Memories are never corrected, their place included. It is tested and improved as fine-tunes of AP1.6,** which itself is trained with exact places (28 December). In the end it has to be learned inside AP1, from recordings that may lack true positions and distances.
**Built by Codex** in the maze world: [its candidate](../../artifacts/experiments/20261228_ap16_candidate/RESULTS.md), made to learn all this from an AP1's first update. The fine-tune can start from its code. It still recomputes the places of the last 128 steps, as an earlier version of this document proposed; that is to be switched off ([section 4](#4-a-memory-is-never-corrected)).
**Behind it:** Codex's [joint world](../../artifacts/experiments/20261228_camera_world/READOUT.md), [what can teach it](../../artifacts/experiments/20261228_relative_teacher/RESULTS.md), [its rounds](../../artifacts/experiments/20261228_camera_world/ROUNDS.md) and [distances from pictures](../../artifacts/experiments/20261228_sensed_place/RESULTS.md); my [movement teaches sight](../../artifacts/experiments/20261228_motion_teaches_sight/RESULTS.md) and [is a correction worth it](../../artifacts/experiments/20261228_fixed_places/RESULTS.md); before that, [the sense of place](../../artifacts/experiments/20261227_spatial_belief/RESULTS.md).

## In short

> **Movement is right over a short way and wrong over a long one. Sight is the other way round. So each helps the other.**
> 1. **Movement teaches sight,** where it was recorded well: how far things are, and which looks belong to one place.
> 2. **Sight corrects movement:** at every step Mamba asks the memory "where have I seen this?", and the present place is put right.
> 3. **What is filed stays as it was filed.**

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
 5 FILE            this moment goes under that place, with Mamba's belief beside it, for good
```

- **The world never draws a picture from a place refined by that same picture:** it would be told the answer. Hence the order. Nor may it be given a doubt that the picture has already changed.
- **In a dream there is no sight:** the place goes on with the foreseen steps.

## 2. How the place is found: the memory fills the blank

One formula, the agreed one. A memory's score is how much its look is like what is seen, less how far it lies from where the agent now believes that surface to be. Summed over the memories, it says how well a place fits all that is seen.

- **The place that fits best is one step up that hill,** worked out in closed form; three rounds, three steps. How steep the hill is says how sure sight is, in each direction. Along a bare wall it is flat: sight says nothing there.
- **The step is weighed against the counted place by the two doubts** (a Kalman step), for a whole stretch of 64 frames at once. So Mamba still trains in one pass, its rounds before its fourth, fifth and sixth layers.
- **What Mamba adds is judgement:** how much to trust each answer now, and how fast the doubt grows. *Not shown yet:* in Codex's young world (2% of an AP1), giving this judge the state of another maze's Mamba changes nothing, and neither does hiding the first two answers from Mamba. What the rounds do bring is a finer place (0.9 points).

## 3. What teaches it

**The lesson.** Each stream feels its movement worse than it was recorded, by a degree of its own, from not at all to a poor robot's. It lives by what it feels, and files its moments where it believes itself to be. The answer: where the *recorded* movement says it went. The denoiser learns a picture by taking the noise off it; this learns a place by taking the noise off it.

**How well must the movement be recorded?** Codex's joint worlds, learned from scratch; how often the newest old sighting lands in the right cell, over 72 walks felt through a poor sense of movement (movement alone 16.7 to 16.8%):

| The recordings that taught it | With sight | |
|---|---:|---|
| Exact | 25.1% | |
| A good robot's: 18 cm off after 50 steps, 92 cm after 1,000 | 22.1% | two thirds of the gain |
| A poor robot's (my module): 53 cm off after 50 steps | | nearly nothing |
| Commands only, no movement sensed (tested on commands too) | 22.0 → 22.4% | nearly nothing |

**Commands alone fail on turning.** Knowing the turns exactly would take that last case from 22.0 to 43.6%, knowing the steps only to 25.7%. A rough sense of turning gives it 33.2%, and assuming that the body is left-right symmetric 28.1%. So the rover needs its gyroscope, as animals need their inner ear.

**The next picture as teacher,** which I had proposed first, missed its mark: 74% right for a shift, 39% with a turn.

**In brains:** a fly's compass learns what the scenery says from the fly's own turning ([Fisher 2019](https://doi.org/10.1038/s41586-019-1772-4), [Kim 2019](https://doi.org/10.1038/s41586-019-1767-1)). Kittens that were carried saw as much as those that walked, and didn't learn depth ([Held & Hein 1963](https://doi.org/10.1037/h0040546)). Rats retune how far a step takes them when landmarks disagree ([Jayakumar 2019](https://doi.org/10.1038/s41586-019-0939-3)).

## 4. A memory is never corrected

**The rule** (the user): what was seen, felt and done is written once. So is the place under which it was filed. Only the present place is put right.

**An exception was proposed and dropped.** Moments filed while the agent drifts lie in the wrong place, and with true distances it paid to recompute them for 128 steps (+7 points). With distances guessed from pictures, as in Codex's maze world, it doesn't: **+1.1 points [0.2, 1.9]**, and 0.3% on the world's error where it returns. It also let the future reach the motor's lessons, through places corrected later (Codex).

**In the brain,** what happened isn't the same thing as the map it hangs on, and the map does get corrected: rats' grid patterns start out local and become one coherent map with experience ([Carpenter 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4425461)), and if the replay ripples of mice are silenced while they learn, place cells don't keep their places ([Roux 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5446786)). But one can also do without. People who learned a maze with impossible shortcuts
found their way in it with a map whose pieces don't fit together, and were "completely unaware" of it ([Warren 2017](https://par.nsf.gov/servlets/purl/10214057)). (Abstracts read, of all three.)

**When to look again:** the correction has no weights, so any checkpoint can be read with it and without. It may be worth it for a robot that senses distance well.

## 5. How far is what I see?

- **If the robot senses distance** (the rover does), it is used.
- **If not, the eye estimates it, and movement teaches that too:** how much a surface shifts between two views, when I know how I moved, says how far it is. 89 to 91% of distances come within a factor of 1.25, without a label (Codex).
- **They work, at a price.** Put into the finished walks, true distances would bring only 1.7 points, against 52.9 for true movement. But they also decide how well a place is recognised: on the same 24 walks, a small module beside the world put 37% of the newest sightings in the right cell with true distances, and 23 to 25% with guessed ones, whether or not it had been trained on them. A robot that senses distance should find its way clearly better.
- **Pictures without any movement can't teach metres:** a camera alone can't tell a small near thing from a large far one.

## 6. A fine-tune of AP1.6

**Why not from the first update, as first wanted** (the user, 28 December): the design still has open questions ([section 8](#8-where-im-least-sure)). On a finished agent, a tenth of a training answers one in about an hour; from the start, each answer costs a night. And AP1.6 with exact places is the best judge there is: it shows how well the same world draws when nothing is in doubt.

| | |
|---|---|
| **What the recordings must hold** | pictures, commands, and movement recorded about as well as a good robot senses it. No true position, no true distance |
| **What each stream feels** | its movement, made worse by a degree of its own; a quarter of them feel it as recorded |
| **Added losses** | two: where am I (the recorded movement answers); how far is it (two neighbouring views must agree) |
| **Added corrections, kept aside while training** | how far to trust its own steps, read from its own earlier mistakes; and whether a step was longer or shorter than felt, from how the view shifted. Fitted at a checkpoint, they bring 20 → 25%. Used while it learns, they do a little harm (−1.4 points) |
| **Time** | about an hour for 2.6 million frames (1.5 s per update of 1,024 frames, and a tenth more for the added parts) |

**It can fail for a reason of its own:** a world that never had to doubt a place, or a Mamba too settled to take up a new question (in December, one made nothing of a read that was added late). So AP1.6 keeps its full state at 10%, 20% and 50% of its training: if the grown agent resists, a younger one can be tried before the design is blamed.

## 7. How we will know

After each fine-tune, on mazes never seen; the simulator's truth is for the judges only.

| | What is read | It falls if |
|---|---|---|
| **It keeps its place** | The right cell, for places long out of view, beside movement alone. Control: it asks **another maze's memories** | It gains nothing; or another maze's memories do as well |
| **It leaves a right place alone** | Movement exact | More than 5 points lost, once its trust is fitted |
| **The world gains** | Its error where it returns, against exact movement | Less than half of what drift costs is won back |
| **It loses nothing** | Rewards foreseen; pictures drawn in view | Over 5% worse than AP1.6's own |

**Where it stands** (Codex's young world, poor movement): drift costs 4.4% more error where the agent returns; sight wins back a third of it as trained, half with the corrections kept aside.
Then what emerged by itself: several guesses where two places look alike; being found again after a slip; a map that remains when the memories are taken away.

## 8. Where I'm least sure

1. **Most old sightings still miss their cell** under poor movement (25% hit, 70% with exact movement; 19% in large mazes).
2. **Mamba as the judge** (section 2).
3. **As trained, sight disturbs a right place:** 70 → 55% in the right cell with exact movement, though the world hardly minds (+0.3% error). The corrections kept aside repair most of it (68%).
4. **Real recordings.** All of this drift is simulated, and the body moves on flat ground.
5. **Its doubt** is too small under drift.

## 9. What it replaces

The next picture as teacher, places that settle over 128 steps, the first version's second network (commit 8d08c7c4), and [November's localiser](../../artifacts/experiments/20261124_learned_location/RESULTS.md) with its thresholds and its graph of positions. Refitting every position would still be the most exact map (73% of old memories within 25 cm in the simulation, against 36% for a perfect recogniser that never corrects one), if one were ever needed.
