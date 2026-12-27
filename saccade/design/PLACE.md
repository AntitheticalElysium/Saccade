# Where am I? A learned sense of place

**For:** Codex, which reviews it, and the user. **Status, 27 December 2026:** the idea is the user's, and agreed. The form below is my proposal. Nothing is built, and nothing will be before the review.
**Where it applies:** wherever the agent isn't handed its exact place: the rover, and the mazes once we take the exact place away there, which a fair score needs anyway.
**Behind it:** the checks, their numbers, and how much was read of each paper are in [RESULTS.md](../../artifacts/experiments/20261227_spatial_belief/RESULTS.md).
**Under discussion (27 December, night):** the user asks whether Mamba itself should be the head, asking at every step. The evidence says yes ([RESULTS.md](../../artifacts/experiments/20261227_spatial_belief/RESULTS.md), check 5 and the section after it). If agreed, sections 1, 4, 6 and 7 change: hold the review until then.
**From the review I'd like:** what breaks this. My own doubts are in [section 7](#7-where-im-least-sure).

## In short

> Saccade keeps a running belief of where it is, and of how sure it is. A small recurrent head moves it with every step it senses, and refines it from what it sees, from what Mamba believes, and from where the shared memory has seen this before. Each moment is filed under the place believed in at the time, and is never moved.
> It learns from the loss we already have: the next picture.

**No graph of positions, no explicit loop closure, no list of guesses, no rule about which memory to prefer.** What to trust, how unsure to be, which places are still possible: all of that has to come out of what the head and the readers learn. [Section 5](#5-how-we-will-know) says how we'll see whether it did.

## 1. One step

```
                       the sensed step
                             │
 1 MOVE            the place I believed in moves along
                             │
 2 FORESEE         the world draws the next picture from there ──► right place, right memories, right picture:
                             │                                     THIS TEACHES THE HEAD
 3 SEE, ASK        the real picture arrives. Now and then: "where have I seen this?"
                             │         └──► the shared memory answers with places, and with the state I was in there
 4 REFINE          HEAD: its own state + the picture + Mamba's belief + the answers ──► the place, and how unsure
                             │
 5 FILE            this moment goes under that place, for good, with the head's state as one more field
```

1. **Move.** `x⁻ = x ∘ step`. The place is where the camera stands and which way it faces. On the rover it includes the height, and gravity gives the tilt.
2. **Foresee.** The world asks its memory from `x⁻`, as it does today from the exact place. It hears the head's state as one more token, as it hears Mamba's. In doubt, it is also offered memories that land *next to* the cell that asks. How much that distance counts, its reader learns already (`lie`).
3. **See, and now and then ask.** Each cell in view puts the question to the memory in the agreed way: four questions, their parts filled with what is present, and with where this surface is from here. What comes back is an experience: where that surface was filed, how strong and how old the match is, and the state the head was in then.
   For each question, the one movement that lays the whole view on its answers is worked out in closed form. That gives four places. From there it is asked twice more.
4. **Refine.** `x = x⁻ ⊕ (own + Σ followₖ · (placeₖ ⊖ x⁻))`. The four `follow` and a "stay" add up to one. `own` is the head's own small correction, made at every step, answer or no answer: for ground that slips, or a wall that isn't where the head's state expected it. The head also says how unsure it is, in metres and in degrees.
5. **File.** The row is written as today, laid out from `x`. The head's state goes with it, by the agreed rule that a field is whatever one of the agent's organs delivers. Mamba and the others meet it there; so will the motor, in AW1.

In a dream there is no sight: the head goes on with the foreseen steps. A dreamed picture is no evidence of where one is.

**Two traps:**
- **The world must never draw a picture from a place refined by that same picture:** it would be told the answer. Hence the order above. Mamba's message to the world already obeys this rule (`b_pred`).
- **The last four pictures, which the world sees directly, stay tied to the present by the sensed steps.** Otherwise every right correction would tear them away from the present, and look like a mistake.

## 2. Given, learned, left to emerge

| **Given** | **Learned,** over many worlds (weights) | **Left to emerge,** within a life (state) |
|---|---|---|
| How a step and a turn move what is around; how a point falls into the camera | What to ask, and what counts in an answer | Several possible places at once |
| A sense of its own turning, and of gravity | Which evidence to trust | Finding itself again when lost |
| That a memory is filed under a place | How fast doubt grows, how ground slips | Which visit's memories to prefer |
| | | A map |

**Why the geometry is given:** the brain has its compass before the eyes open ([Tan 2015](https://doi.org/10.1016/j.cub.2014.12.030)). In networks that only predict, a coherent map formed only when they were told which way they faced ([Levenstein 2024](https://doi.org/10.1101/2024.04.28.591528)). And a movement worked out in closed form from learned
matches beats one that a network puts out ([Wang & Solomon 2019](https://arxiv.org/abs/1905.03304)).

## 3. Three things that aren't built, and why they can come by themselves

**Several guesses at once.** I had asked for them to be kept apart. The user objected, and the evidence is on their side.
- A plain recurrent network of 256 units, with noisy steps and walls that all feel alike, found its place about as well as a filter with 1,000 explicit guesses. A method with a single guess did far worse ([Kanitscheider & Fiete 2017](https://arxiv.org/abs/1609.09059)).
- Networks trained only to predict the next symbol come to hold the full odds over what is hidden ([Shai 2024](https://arxiv.org/abs/2405.15943)). A recurrent network that predicts as well as possible has to.
- *Against:* with only 10,000 walks to learn from, a network with explicit guesses learned better than one without, the more so the larger the maze ([Ma 2020](https://arxiv.org/abs/1905.12885)). So leaving it to emerge may cost data. That several guesses matter at all is clear from a system that had nothing else: 30% of its trips
  located with one, 77% with 128 ([Karkus 2021](https://arxiv.org/abs/2105.07593)).
- *Here:* the world looks from one place at a time. The alternatives live in the state, and each new question brings the places themselves back. The four answers aren't kept.

**Which memories to prefer.** I had proposed a rule: those of the visit just recognised first. It's gone. Instead, the reader gets what it needs to learn a preference. An answer brings back the state the head was in then, and the head can take it on, as in the [Spatial Memory Pipeline](https://doi.org/10.1101/2020.11.11.378141). Its state then resembles
that visit, and so do the memories filed during it. In people too, what comes back brings its neighbours in time ([Kahana 1996](https://doi.org/10.3758/BF03197276)).

**A map.** I had said the map would be the memories, and that the head would only know how to find itself. That was too quick.
- *In a network's state, within one life:* a network trained only to predict its own first-person views held a map of a city it had never seen: each building appeared in it when first seen, and the others stayed ([Gregor 2019](https://arxiv.org/abs/1906.09237)). Blind agents in houses new to them grew one for the sake of a goal, and a
  second agent handed their state took shortcuts ([Wijmans 2023](https://arxiv.org/abs/2301.13261)). What could be read from both was a plan seen from above.
- *In a network's weights, within one run:* a 1 MB network learned a room in 3D from colour and depth alone, was its own map, and found the camera with it. It rehearsed old frames, so as not to forget ([iMAP 2021](https://arxiv.org/abs/2103.12352)).
- *In the brain,* at two speeds:
  - in mice that merely explore, the activity of the hippocampus as a whole gradually takes the shape of the room, along with replay in sleep ([Guo 2024](https://doi.org/10.1016/j.celrep.2024.115028));
  - a man without a hippocampus could still lay out the region of his childhood, and never learned his new neighbourhood ([Teng & Squire 1999](https://doi.org/10.1038/23276)). In mice, a place code grows slowly in the cortex, and only if the hippocampus is intact ([Mao 2018](https://doi.org/10.1073/pnas.1803224115)). So a map can end up outside the store
    of memories, and needs the store to grow;
  - in flying bats it is three-dimensional ([Yartsev & Ulanovsky 2013](https://doi.org/10.1126/science.1235338)), though its measure holds only locally ([Ginosar 2021](https://doi.org/10.1038/s41586-021-03783-x)).
- *What it takes, and what we give it:*
  - **a way to act.** A head that can only follow the memory's answers has no use for a map. Hence `own`, and its token to the world;
  - **a need.** Most steps pass without an answer from the memory, and some stretches without sight (section 4);
  - **predicting several steps ahead without seeing,** not just one (Gregor; Levenstein). The stretches without sight do that for the place;
  - **no easier route.** In agents that could *see*, Wijmans found no convincing sign of a map. Our memory may be such a route, and that is the likeliest reason for none to grow. In the state, a map also fades for what hasn't been seen for long (Gregor).
- *Later:* in AL1 the weights learn during life and old experience is rehearsed, so a slower map could grow there.

## 4. What teaches it

- **The lesson is in the next picture.** For today's maze agent, being off by 25 cm makes its error 2.2 times larger. From up to 1 m or 20° off, going half-way back lowers it at least nine times in ten, and just as often at a single noise level, which is all a training step has. However far off the other place is, the right one foresees better in 94 to 99% of frames
  (24 mazes).
- **Today it can't reach the head.** Which memories are looked up is a hard choice (`PlaceStore.candidates`), and how two views lie to each other passes no gradient (`Recall.backward`).
- **So draw the same stretch twice, with the same noise:** once from the places believed in, once with place and doubt nudged at random. The difference in error says which was better, and so which way to go. One extra draw is enough however many numbers are nudged ([Spall 1992](https://doi.org/10.1109/9.119632)). No new loss, and only a forward pass more.
  - The nudge moves the stretch *as one* against the older memories. Its own recent memories carry the same error as the agent, and would only confirm it.
  - Lost, there is no slope left to follow. So now and then the nudge goes all the way to an answer that wasn't followed.
  - The lesson goes back through the head's steps, its question, and into Mamba. Not into the encoder.
- **Its state learns in the ordinary way too,** through its token to the world. Whatever it holds that helps to foresee the picture pays: a wall out of view, or another place where it might be. This is where a map would come from. Several guesses are worth holding for both lessons.
- **First the head alone, then both.** The finished maze agent has never doubted a place, which makes it the strictest teacher there is. While the head learns to place itself, the world stays as it is. Only then do they learn together, and the token joins. The other way round, a head that knows nothing would teach the world to ignore places.
- **The steps it senses drift.** Each stream draws its own drift, from none up to a poor robot's (5% slip, 5° per 100 m), and now and then one big slip. Streams without drift keep the world strict.
- **It asks at random moments:** one step in eight on average, sometimes several in a row, sometimes not once in a hundred. And for stretches of 4 to 32 steps it gets the sensed steps only. In the Spatial Memory Pipeline sight corrected one step in ten, because otherwise "the integration of velocities would be unnecessary". In life it asks at the same rates.

## 5. How we will know

On the maze agent, once its AP1 is done. The simulator's truth is for the judges only. All readings are on mazes never seen.

| | What is read | It falls if |
|---|---|---|
| **0. The lesson points home** (nothing trained) | 25 cm to 1 m off, one noise level per frame: which way does the lesson of a stretch point, averaged over 16 nudges (one update's worth in test 1)? | It is more than 45° from the way home in over 2 stretches of 10 |
| **1. The head holds the place** (the head alone learns) | How far off it is, against its old memories. Floor: counting steps. Ceiling: the ideal filter of `drift.py` on the same walks. Control: it asks **another maze's memories** | It closes less than half of the gap; or another maze's memories do as well |
| **2. The world gains** (both learn; run once with the head, and once without, to see what the world does by itself about drift) | Hidden places redrawn, by the frozen maze judge, against the agent with exact places | Less than half of what drift costs is won back; or, given exact places, its error is over 5% above today's |

**0 to 2 decide, in that order, and each can stop the work.** Then we read what emerged:

| | What is read | It didn't emerge if |
|---|---|---|
| **3. Several guesses** | Where two old places look alike: does a reading of the state give each its true odds? After a false recognition or a big slip: how soon is it back? | The odds are no better than always betting on the best match; or it stays lost |
| **4. The preference for a visit** | Where a misplaced memory is newer than the right one: how often is the right one taken? | No more often than with the head's state blanked in the memories |
| **5. The doubt** | Does it grow with the walk, and shrink when something *old* is recognised, but not something recent? | It follows neither |
| **6. A map** | After 500 steps the memories are taken away. What can be read, from the head's state, of the walls around that are out of view? How long does it hold its place by sight alone? | No more than from an untrained head, from the last views, or from Mamba |

If something didn't emerge, we find out why before anything is added by hand. For the map, the first suspect is the easier route: the same reading, after some streams have learned without their old memories.

**Checked already, without training:**

| | |
|---|---|
| Does sight hold the answer at all? (`find.py`: matching written by hand, one frame, the agent's own codes) | Lost: within 1 m in 50% of frames, within 25 cm and 5° in 31%. By depth alone 24 and 10%, with wrong looks 12 and 2%. Slipped by 1 m: back within 1 m in 78%, within 25 cm and 5° in 35%. So one frame isn't enough. Several have to add up, which is the head's job |
| Do old memories need moving? (`drift.py`: an ideal head) | Leaving them where they were filed gives nine tenths of what refitting every position gives, in having a right memory within reach. The rest is ghosts: memories filed just before a correction |

## 6. What changes in the code

| Part | Today | Change |
|---|---|---|
| **The store and its lookup** | One exact place per frame | The same code, given two: it is asked from `x⁻`, and files under `x` |
| **The last four pictures** | The same exact geometry | Laid out by the sensed steps. The denoiser takes its geometry separately from the store's already |
| **In doubt** | A memory is offered to the one cell it lands in | An older memory is offered to one cell drawn within the doubt around that point, so the lists stay as long as today. Not the present stretch's own rows: the kernel's gradient counts on one cell per asking frame (`_recall`, `Edge`) |
| **The key** | Eight fields, all taken in the newest agent (the test organ's place went to the command carried out) | A ninth, 16 numbers. The motor's key is at its limit of 256 and has to give some up |
| **The question** | The motor's way of asking already returns where each memory is from here (`motor.remember`) | The same, one token per cell. Its answers go to the closed-form movement |
| **The head** | – | One recurrent cell of 256, a small output layer, the running place: about a million weights. Computed step by step, all streams at once |
| **What it may ask** | – | Rows from before the present stretch of 64 steps, like Mamba |
| **The trainer** | One draw per stretch | A second, forward only: for a quarter of the streams, and for all of them while the head learns alone |
| **A test for leaks** | – | Turn and shift the simulator's coordinates at random: nothing in the agent may change |

**Cost, my estimate, to be measured.** The question: 0.3 to 0.7 s per update, since it asks about as many questions as the motor, which takes some 0.65 s in Codex's profile. The second draw: about 0.15 s. On maze updates of 1.8 s, that makes 2.3 to 2.7 s. A fit needs few points, so asking from fewer cells is the first thing to cut.
Test 1 and each run of test 2 would be about 2,500 updates: one to two hours each.

## 7. Where I'm least sure

1. **Its own state, or Mamba's?** Mamba already hears the steps, asks the memory and learns from the next picture, and one belief for everything would be simpler. I give the head its own because each of its steps depends on its last answer, which Mamba's pass over a whole stretch at once can't do.
2. **Is the second draw a good enough teacher?** The evidence comes from steps straight towards home, and from an agent that never doubted a place. The lesson will grow fainter once the world doubts too. Two alternatives: nudge each frame by itself, which teaches far more per draw but needs a second view in the lookup, for the older rows; or let a true gradient through, since a lookup made fuzzy by the doubt is smooth. That means teaching the kernel to pass it on (`pair`).
3. **From small errors to large ones?** Trust learned while the slope still reaches should carry over, since it depends on how well an answer fits and not on how far it is. Untested.
4. **Right after a big correction,** the memories of the last minute lie beside the old ones, and they are the newest. Should the last stretch come along? In the simulation, bending it cut what ghosts cost by 40 to 60%. But that is one more rule, and I'd start without it.
5. **Averaging.** `Σ follow · step` can land between two places. The lesson punishes it, but nothing forbids it.
6. **Believing itself.** It corrects itself with memories that it filed itself. It is told how old each answer is, and may not ask its last stretch. Is that enough over a long life?
7. **Looking wider also finds what isn't there.** With footprints three cells wide, apparent matches on ground never seen rose from 23 to 31% ([Codex](../../artifacts/experiments/20261222_camera_transfer/RESULTS.md)). Is hearing the doubt enough for the reader to discount them?
8. **Enough data?** Holding several guesses, or a map, may take more walks than a short fine-tune gives.
9. **On the rover,** whose AP1 will be a full run: exact places first, or drifting ones from the start?

## 8. What it replaces

- **November's localiser** ([20261124_learned_location](../../artifacts/experiments/20261124_learned_location/RESULTS.md)): tracking, proposals, verification both ways, commit gates and a trail graph, each with its thresholds, frozen before the world could teach it anything. The user had asked for the present form then.
- **This afternoon's proposal** ([RESEARCH.md](../../artifacts/experiments/20261227_memory_correction/RESEARCH.md)): positions worked out again from links between moments. Dropping it closes no door. Each row keeps the step it sensed, and recognitions can be asked again, so the positions could still be fitted if ghosts ever became a problem.
