# Where am I? A learned sense of place

**For:** Codex, which reviews it, and the user. **Status, 27 December 2026, night.** Agreed by the user: a running belief of the place, with its doubt; old memories never moved; the next picture as teacher; **Mamba as the judge, asking at every step.** The form below is my proposal. Nothing is built, and nothing will be before the review.
**Where it applies:** wherever the agent isn't handed its exact place: the rover, and the mazes once we take the exact place away there, which a fair score needs anyway.
**Behind it:** the checks, their numbers, and how much was read of each paper: [the sense of place](../../artifacts/experiments/20261227_spatial_belief/RESULTS.md), [asking again](../../artifacts/experiments/20261227_mamba_rounds/RESULTS.md).
**From the review I'd like:** what breaks this. My own doubts are in [section 8](#8-where-im-least-sure).

## In short

> Saccade keeps a running belief of where it is, and of how sure it is. The steps it senses move the place along. **Mamba judges it:** at every step it asks the shared memory "where have I seen this?", weighs the answers, and says through a small spatial head how far off the count is, and how unsure it is. Each moment is filed under the place believed in at the time, and is never moved.
> It learns from the loss we already have: the next picture.

| Who | Does what |
|---|---|
| **Arithmetic** | carries the place: a few numbers, moved by each step |
| **The shared memory** | keeps what was where |
| **Mamba** | judges: whom to believe, how far off the count is, how unsure it is. Its belief holds what else the place could be, and perhaps a map |

**No second network, no graph of positions, no explicit loop closure, no list of guesses, no rule about when to ask or which memory to prefer.** All of that has to come out of what Mamba and the other askers learn. [Section 6](#6-how-we-will-know) says how we'll see whether it did.

## 1. One step

```
                       the sensed step
                             │
 1 MOVE            the place I believed in moves along
                             │
 2 FORESEE         the world draws the next picture from there ──► right place, right memories, right picture:
                             │                                     THIS IS THE TEACHER
 3 SEE, ASK        the real picture arrives, and Mamba asks:
                             │         "where have I seen these surfaces?"   ──► places
                             │         "when was it like this?"  (as today)  ──► moments
                             │         and again, from what came back
 4 JUDGE           SPATIAL HEAD reads Mamba: how far to follow each answer, my own correction, how unsure I am
                             │
 5 FILE            this moment goes under that place, for good, with Mamba's belief beside it, as today
```

1. **Move.** `x⁻ = x ∘ step`. The place is where the camera stands and which way it faces. On the rover it includes the height, and gravity gives the tilt.
2. **Foresee.** The world asks its memory from `x⁻`, as it does today from the exact place, and hears Mamba's message, as today. In doubt, it is also offered memories that land *next to* the cell that asks. How much that distance counts, its reader learns already (`lie`).
3. **See and ask.** Each cell in view puts the question to the memory in the agreed way: four questions, their parts filled with what is present and with where this surface is from here, weighed by Mamba's state. What comes back: where that surface was filed, how strong and how old the match is, and what Mamba believed then.
   For each question, the one movement that lays the whole view on its answers is worked out in closed form. That gives four places. They enter Mamba like its other answers.
4. **Judge.** `x = x⁻ ⊕ (own + Σ followₖ · (placeₖ ⊖ x⁻))`. The four `follow` and a "stay" add up to one. `own` is Mamba's own correction, answer or no answer: for ground that slips, or a wall that isn't where its state expected it. The spatial head reads all this from Mamba's output, with the doubt in metres and degrees: about ten numbers.
5. **File.** The row is written as today, laid out from `x`.

In a dream there is no sight: the place goes on with the foreseen steps. A dreamed picture is no evidence of where one is.

**Two traps:**
- **The world must never draw a picture from a place refined by that same picture:** it would be told the answer. Hence the order above. Mamba's message to the world already obeys this rule (`b_pred`).
- **The last four pictures, which the world sees directly, stay tied to the present by the sensed steps.** Otherwise every right correction would tear them away from the present, and look like a mistake.

## 2. A whole stretch at once, in three rounds

Mamba is trained on 64 steps in one pass. That works here too, because only the place depends on the last answer, and the place is arithmetic.

- **The first round** asks along the path counted from the beginning of the stretch, which is known beforehand. Mamba weighs the answers over the stretch, and the corrections are added up along it. That gives a better path.
- **The second round** asks along that better path: "if I'm there, does what I see fit?" **The third** asks once more.
- So the rounds sit before Mamba's fourth, fifth and sixth layers. Its lower half hears the senses, its upper half talks with the memory. They share the memory's keys, made once per stretch.

**Mamba's other questions use the same rounds** (agreed, 27 December), from the first step of the next maze agent, [AP1.6](../../artifacts/experiments/20261227_ap16_mazes/PLAN.md). Until then it asked once, before the fourth layer, and couldn't follow up on what it recalled, in the same step or later: its question was formed below the place where the answers enter. A round further up hears them, those of this step and of the steps before. Don't expect better reward
forecasts from it: in Craftax there was no sign of any. It is for comparing, revising and following up what was recalled ([asking again](../../artifacts/experiments/20261227_mamba_rounds/RESULTS.md)).

## 3. What a memory says about place

| | Today | Then |
|---|---|---|
| **The place** (a few numbers) | exact: where the camera stood, which way it faced; each surface's point laid out from it | the same, **as believed at the time, with its doubt:** two more numbers |
| **Mamba's belief** (256 numbers, a field of the key already) | what it believed | the same field, now also shaped by finding its place: what else it could be, what this visit is like, perhaps a map |

- **Both are kept, because they do different work.** The numbers let a stored point be projected into the present view. The belief lets a moment be found because things seemed the same then.
- **Anyone can ask by place.** "Near here" is worked out from where the asker believes itself to be, as the motor does today, so it takes no room in the shared key. Mamba gets it too: "what happened the last time I was here?"
- **How far to look** follows from the doubt now and the doubt then, together.
- *A caution:* the belief field is Mamba's output, a summary of a state of some 98,000 numbers. A map could sit in the state without showing in the field.

## 4. Given, learned, left to emerge

| **Given** | **Learned,** over many worlds (weights) | **Left to emerge,** within a life (state) |
|---|---|---|
| How a step and a turn move what is around; how a point falls into the camera | What to ask, and what counts in an answer | Several possible places at once |
| A sense of its own turning, and of gravity | Which evidence to believe, and when not to listen | Finding itself again when lost |
| That a memory is filed under a place | How fast doubt grows, how ground slips | Which visit's memories to prefer |
| | | A map |

**Why the geometry is given:** the brain has its compass before the eyes open ([Tan 2015](https://doi.org/10.1016/j.cub.2014.12.030)). In networks that only predict, a coherent map formed only when they were told which way they faced ([Levenstein 2024](https://doi.org/10.1101/2024.04.28.591528)). And a movement worked out in closed form from learned
matches beats one that a network puts out ([Wang & Solomon 2019](https://arxiv.org/abs/1905.03304)).

**Why Mamba and not a specialist:**
- Being lost looks like a changed world. Only a network that sees both can tell which it is.
- Its cell suits the job: its state is turned at each step by an angle computed from the input, and the angles add up. On returning to places in a small grid world, a Mamba without such turns is right 38% of the time, with them 84% ([MapFormers, 2026](https://arxiv.org/abs/2511.19279)).
- Models of its family already keep their place by prediction alone: one watches four rooms for 501 steps and redraws them for 500 more, with a fifth of the error of a recurrent network or a transformer ([S4WM](https://arxiv.org/abs/2307.02064)).
- What breaks them is holding *what was where* for long. That stays with the memory.

**What isn't built, and why it can come by itself:**
- **Several guesses.** Plain recurrent networks hold them: 256 units matched a filter with 1,000 explicit guesses ([Kanitscheider & Fiete 2017](https://arxiv.org/abs/1609.09059)). It may cost data ([Ma 2020](https://arxiv.org/abs/1905.12885)).
- **Preferring one visit's memories.** An answer brings back what Mamba believed then, and Mamba can take it on, as in the [Spatial Memory Pipeline](https://doi.org/10.1101/2020.11.11.378141). Its belief then resembles that visit, and so do the memories filed during it.
- **When to listen.** On ground never seen, the question still "recognises" something, metres away. Mazes teach this by themselves: in half of the steps between 65 and 250, most of the view is new.
- **A map.** It can grow in a network's state within one life ([Gregor 2019](https://arxiv.org/abs/1906.09237); [Wijmans 2023](https://arxiv.org/abs/2301.13261)), and brains have one outside the store of memories ([Teng & Squire 1999](https://doi.org/10.1038/23276)). `own` gives it a way to act. But Mamba can always look things up, so there may be no need for one. We read whether
  it grew, and don't force it.

## 5. What teaches it

- **The lesson is in the next picture.** For today's maze agent, being off by 25 cm makes its error 2.2 times larger. From up to 1 m or 20° off, going half-way back lowers it at least nine times in ten, and just as often at a single noise level, which is all a training step has. However far off the other place is, the right one foresees better in 94 to 99% of frames
  (24 mazes).
- **Today it can't reach the place.** Which memories are looked up is a hard choice (`PlaceStore.candidates`), and how two views lie to each other passes no gradient (`Recall.backward`).
- **So draw the same stretch twice, with the same noise:** once from the places believed in, once with place and doubt nudged at random. The difference in error says which was better, and so which way to go. One extra draw is enough however many numbers are nudged ([Spall 1992](https://doi.org/10.1109/9.119632)). No new loss, and only a forward pass more.
  - The nudge moves the stretch *as one* against the older memories. Its own recent memories carry the same error as the agent, and would only confirm it.
  - Lost, there is no slope left to follow. So now and then the nudge goes all the way to an answer that wasn't followed.
  - The lesson goes back through the arithmetic, the spatial head, Mamba and its questions. Not into the encoder.
- **First Mamba alone, then both.** The finished maze agent's world has never doubted a place, which makes it the strictest teacher there is. While Mamba learns to place itself, beside its usual lessons, the world stays as it is. Only then do they learn together. The other way round, a judge that knows nothing would teach the world to ignore places.
- **The steps it senses drift.** Each stream draws its own drift, from none up to a poor robot's (5% slip, 5° per 100 m), and now and then one big slip. Streams without drift keep the world strict.
- **Nothing limits when it asks.** At every step, 33% of old memories lie within 25 cm of where the agent looks for them, against 20% at one step in eight (`often.py`, a stand-in judge).

## 6. How we will know

On the maze agent, once its AP1 is done. The simulator's truth is for the judges only. All readings are on mazes never seen.

| | What is read | It falls if |
|---|---|---|
| **0. The lesson points home** (nothing trained) | 25 cm to 1 m off, one noise level per frame: which way does the lesson of a stretch point, averaged over 16 nudges (one update's worth in test 1)? | It is more than 45° from the way home in over 2 stretches of 10 |
| **1. Mamba holds the place** (the world stays as it is) | How far off it is, against its old memories. Floor: counting steps. Ceiling: the ideal filter of `drift.py` on the same walks. Control: it asks **another maze's memories** | It closes less than half of the gap; or another maze's memories do as well |
| **… and loses nothing** | Its reward forecasts, and the pictures drawn from exact places | Either gets more than 5% worse |
| **2. The world gains** (both learn; run once as designed, and once without the question by sight, to see what they do by themselves about drift) | Hidden places redrawn, by the frozen maze judge, against the agent with exact places | Less than half of what drift costs is won back; or, given exact places, the error is over 5% above today's |

**0 to 2 decide, in that order, and each can stop the work. If Mamba can't do it, or pays for it elsewhere, a second network takes over the judging** (the version of commit 8d08c7c4). Then we read what emerged:

| | What is read | It didn't emerge if |
|---|---|---|
| **3. Several guesses** | Where two old places look alike: does a reading of the state give each its true odds? After a false recognition or a big slip: how soon is it back? | The odds are no better than always betting on the best match; or it stays lost |
| **4. The preference for a visit** | Where a misplaced memory is newer than the right one: how often is the right one taken? | No more often than with the belief blanked in the memories |
| **5. The doubt** | Does it grow with the walk, and shrink when something *old* is recognised, but not something recent? | It follows neither |
| **6. A map** | After 500 steps the memories are taken away. What can be read, from Mamba's output and from its whole state, of the walls around that are out of view? How long does it hold its place by sight alone? | No more than before this training, or from the last views |

If something didn't emerge, we find out why before anything is added by hand.

**Checked already, without training the agent:**

| | |
|---|---|
| Does sight hold the answer? (`find.py`: matching written by hand, one frame) | Lost: within 25 cm and 5° in 31% of frames, by depth alone 10%, with wrong looks 2%. So several frames have to add up |
| Do old memories need moving? (`drift.py`: an ideal head) | Leaving them where they were filed gives nine tenths of what refitting every position gives, in having a right memory within reach. The rest is ghosts: memories filed just before a correction |
| Is a hand-made judge enough? (`often.py`) | No. The best brings a third of old memories within 25 cm, against 96% with exact places. One that tracked its own doubt believed false recognitions on new ground, and did hardly better than never asking |

## 7. What changes in the code

| Part | Today | Change |
|---|---|---|
| **The store and its lookup** | One exact place per frame | The same code, given two: it is asked from `x⁻`, and files under `x`. Two more numbers per row, the doubt |
| **The last four pictures** | The same exact geometry | Laid out by the sensed steps. The denoiser takes its geometry separately from the store's already |
| **In doubt** | A memory is offered to the one cell it lands in | An older memory is offered to one cell drawn within the doubt around that point, so the lists stay as long as today. Not the present stretch's own rows: the kernel's gradient counts on one cell per asking frame (`_recall`, `Edge`) |
| **The key** | Eight fields, all taken in the newest agent | None added: the belief is one of them |
| **Mamba's asking** (`Recollection`) | Four questions about moments, before the fourth layer | The same, before the fourth, fifth and sixth; and four about the surfaces in view, with a closed-form movement (the motor's way of asking already returns where each memory is from here) |
| **The spatial head** | – | One small layer on Mamba's output, the same after each round |
| **What it may ask** | Rows from before the present stretch of 64 steps | The same rows. Of their surfaces, 8,192 drawn per stream |
| **The trainer** | One draw per stretch | A second, forward only: for a quarter of the streams, and for all of them in test 1 |
| **A test for leaks** | – | Turn and shift the simulator's coordinates at random: nothing in the agent may change |

**Cost, my estimate, to be measured.** The old surfaces are the same for a whole stretch, so they are fetched once. Asking from a third of the cells, three rounds: 0.3 to 0.6 s per update. The second draw: 0.15 s, or 0.5 for all streams. On maze updates of 1.8 s, that makes 2.3 to 2.9 s. Test 1 and each run of test 2 would be about 2,500 updates, or two hours each.

## 8. Where I'm least sure

1. **A trained Mamba may ignore a new question.** In December one was given a new read and learned no use of it ([20261218](../../artifacts/experiments/20261218_memory_in_belief/RESULTS.md)). Here the answers are legible, in metres, and go straight to the spatial head as well. Is that enough for a short fine-tune, or must it grow up with the question?
2. **Is the second draw a good enough teacher?** The evidence comes from steps straight towards home, and from an agent that never doubted a place. The lesson will grow fainter once the world doubts too. Two alternatives: nudge each frame by itself, which teaches far more per draw but needs a second view in the lookup, for the older rows; or let a true gradient
   through, since a lookup made fuzzy by the doubt is smooth. That means teaching the kernel to pass it on (`pair`).
3. **New ground.** Mamba has to learn when not to listen, and not to count the same wrong answer again at each step.
4. **From small errors to large ones?** Trust learned while the slope still reaches should carry over, since it depends on how well an answer fits and not on how far it is. Untested.
5. **Right after a big correction,** the memories of the last minute lie beside the old ones, and they are the newest. Should the last stretch come along? In the simulation, bending it cut what ghosts cost by 40 to 60%. But that is one more rule, and I'd start without it.
6. **Averaging.** `Σ follow · step` can land between two places. The lesson punishes it, but nothing forbids it.
7. **Believing itself.** It corrects itself with memories that it filed itself. It is told how old each answer is, and may not ask its last stretch. Is that enough over a long life?
8. **Looking wider also finds what isn't there.** With footprints three cells wide, apparent matches on ground never seen rose from 23 to 31% ([Codex](../../artifacts/experiments/20261222_camera_transfer/RESULTS.md)).
9. **On the rover,** whose AP1 will be a full run: exact places first, or drifting ones from the start?

## 9. What it replaces

- **This evening's first version** (commit 8d08c7c4): the same, judged by a second recurrent network that asked at one step in eight. My reason for it was wrong: I said each of its steps depended on its last answer, but only the place does.
- **November's localiser** ([20261124_learned_location](../../artifacts/experiments/20261124_learned_location/RESULTS.md)): tracking, proposals, verification both ways, commit gates and a trail graph, each with its thresholds, frozen before the world could teach it anything. The user had asked for the present form then.
- **This afternoon's proposal** ([RESEARCH.md](../../artifacts/experiments/20261227_memory_correction/RESEARCH.md)): positions worked out again from links between moments. Dropping it closes no door. Each row keeps the step it sensed, and recognitions can be asked again, so the positions could still be fitted if ghosts ever became a problem.
