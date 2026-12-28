# From Craftax to a camera: Memory Maze, then the rover

**For:** the user and Codex. The principles agreed on 23 December are in
[PROPOSAL.md](../../artifacts/experiments/20261222_shift_audit/PROPOSAL.md); what Craftax gave for free is in
[AUDIT.md](../../artifacts/experiments/20261222_shift_audit/AUDIT.md). This document says how the arm is built.
**Status, 27 December:** the 3D memory was trained in full on the mazes and holds: without it, places unseen for 65 steps or more are redrawn with 249% more error
([RESULTS](../../artifacts/experiments/20261222_maze_3d/RESULTS.md), 24 December). The one way of asking has been tried there on top of it, to two fifths of a training ([RESULTS](../../artifacts/experiments/20261225_grown_together/RESULTS.md)). The rover
has a body that drives, and no mission, senses in Saccade, or data yet. `saccade/` is unchanged by all this; each part moves there only once its test passes.

## The idea

Saccade knows one thing about space: in Craftax, a step shifts the screen by one cell. A camera breaks that. Turning, distance
and occlusion decide where a place appears.

**The change is one idea: each stored cell keeps the 3D point it showed.** To recall, the points of the store are projected into
the present view, and each screen cell's candidates are the points that land in it. The rest of the memory stays: one append-only
store, one writer, one way of asking.

Craftax is the special case where the camera looks straight down. On 7.6 million candidates from real Craftax streams, the 3D
address finds exactly the sightings that today's integer address finds, in the same order (`parity.py`).

## What changes

| Part | Today | In the arm | Lesson from the literature |
|---|---|---|---|
| **A frame's place** | row and column | the camera's matrix and place, each cell's 3D point and distance, the sensed motion (`space.py`) | Mirage and MosaicMem lift each latent cell or patch to 3D with depth |
| **Candidates** | same address | points that project into the cell | Mirage keeps only the nearest point and leaves moving things out. We keep all of them |
| **Choosing among them** | content, age, address match | content, age, and what the two views say of each other: distance now and then, place in the cell, **and the direction it was seen from** (+9.8 points of colour on long returns; `20261223_maze_memory_facts`). All on one scale | WorldMem and Context as Memory choose by how much two views overlap |
| **Using what was chosen** | as it is | each channel scaled by how the chosen views differ from this one, on average, from zero (+1.0 point; kept cheap for that reason) | MosaicMem warps the content |
| **Recent frames** (temporal attention) | bands that carry the location code | a past token sits where its point appears in the present view | RayRoPE, with known depth; MosaicMem's warped RoPE; frequencies down to one patch help (2612.00223) |
| **Image** | 3 channels | 4: colour and log depth, through the same encoder, fovea and glimpse prediction | DayDreamer: every sensor into one encoder |
| **Movement head** | five moves | forward, left and turn, one after the other, each over 64 bins, given the last motion | Navigation World Models' action |
| **What Mamba feels** | reward and ending | also its own last motion, and the colour it is asked for. The picture never shows the instruction: the denoiser and the eye hear of it through the belief, one step later | π0's state token |
| **Distance readout** | none | each cell's distance from its token, so a dreamed frame can enter the memory | Mirage re-estimates depth for each generated chunk |
| **Loader** | positions from Craftax labels | geometry from the corpus | — |

All listed as exact replacements in `edits.py`, beside the hand-written `space.py`. The record, the denoiser's depth and width, the losses, the eye's training and the trainer's loop are untouched.

**The frame being predicted never reveals its own depth.** Its tokens use only their place on the screen. A test destroys the
target's depth and checks that its prediction doesn't move by a single bit, while later frames do.

### Why not just the nearest point

On our mazes the nearest stored point is the right surface in only 65–69% of cells: mazes have corners, and points behind a wall
fall in the same cells. Only 19–34% of all candidates lie on the surface the cell shows. The world must learn occlusion, so each
of its questions is told the depths, and weighs nearness and age in its own way.

### What stored points cover

| Cells with a stored point of their own surface | 9 × 9 | 15 × 15 |
|---|---:|---:|
| after 50–250 steps | 62% | 43% |
| after 250–500 | 88% | 55% |
| after 500–1,000 | 94% | 88% |

Letting a stored cell cover several cells when seen from closer would add 8 points overall (86 → 94%, 73 → 81%). It is left out
for now: it breaks a property the kernel relies on (one source cell feeds at most one asking cell per frame).

## What we give it that the benchmark doesn't

**Exact camera position and depth.** The published agents see only colour. Our maze numbers can't be compared with theirs until
the model estimates both. The order of removal: position first ([PLACE.md](PLACE.md)), then depth (RayRoPE learns it without
labels, for about 4% more training time than PRoPE, another camera encoding).

## Memory Maze

- **Corpus** (`20261223_maze_judge/collect.py`). The official environment, 9 × 9 and 15 × 15 in equal parts, 1,000 steps per maze, step for step (no pixel differs). The picture is clean and the instruction stored apart. The player walks shortest paths to random points, or half the time
  to the requested object, with 0, 5, 10 or 25% random commands. A quarter of the players also start bursts of eight forward commands, so that they meet walls; another quarter now and then turn once round. **480 trial mazes exist, with 48 monitor and 96 DEV. The full corpus (2,880, and 96 FINAL)
  waits for the user.**
- **Cost, measured** with the eye taught and served: 2.2 s per update at 64 steps, 8.95 s at 256. A full AP1 takes about **16 hours**, against about 14 for Craftax; its first checkpoint about an hour and a half. Peak GPU memory 3.9 GB. Reading a checkpoint with the judge takes 38 minutes.
- **No deaths,** so the eye's release drops its death guard, and the continuation head learns a constant.

### How a maze run is judged

By a program that never imports Saccade ([20261223_maze_judge](../../artifacts/experiments/20261223_maze_judge/RESULTS.md), frozen). The simulator writes the questions and their truths; `answers.py` lets a checkpoint answer; `judge.py` grades.

| Question | A pass |
|---|---|
| **Memory:** places out of view for 65 steps or more | its own memory beats average contents *and* another maze's, both sizes |
| **Walls:** a first meeting, on a command not taken | it holds back more than in the open, and more than a network that feels only its own motion |
| **Commands:** the picture after each of the six | nearest to its own command's |
| **Instruction:** reward | expected if, and only if, the object touched is the one asked for |

Read at the first checkpoint (2.56 M frames, about 1.6 hours) and at the end. **The rule the user agreed:** a gain goes on; unclear is read again at the second checkpoint, then holds; anything else holds. Beside it, at the first checkpoint, the object test (`20261223_maze_object_test`): from the stored codes alone, where is the
thing I can't see? Raw patches give 89%, an untrained network's codes 80%: only the hard cases can show learning.

**What to call it:** predictive memory in Memory Maze, *given exact position and depth*. The published benchmark differs in more than
that: 30 M steps per size, one model per size, frozen probes of the walls and objects. That test comes later.

Later, with dreams: walk away and back in imagination, or turn once round, and compare the wall with the one that was there. That's also the demo.

## The rover

**Body** (`artifacts/experiments/20261222_rover_body`). JPL's Open Source Rover, from JPL's frame geometry and parts list: six driven
wheels, four steered, rocker-bogie. In simulation it follows commands within 3%, climbs 30° slopes and 20 cm steps, and
runs about 25 times faster than real time on one core. Codex found five faults in the first version (ground that was never slippery, a camera blind up
close, the wrong wheels, a battery below zero, too much sensing); all are fixed. Weight and battery size are still nominal.

**Fixed once, so that a richer world never needs a new interface:**
- **Senses:** colour and depth from a mast camera at 0.9 m, wheel speeds, motor current, the direction of gravity and turn rates (no
  absolute heading), battery.
- **Commands:** speed, turn rate, lights, take a sample.
- **What grows:** terrain, grip, light, weather, gravity.

| | Needed for the maze | Also needed for the rover |
|---|---|---|
| **3D memory, temporal attention, movement head, depth** | yes | the same code; motion gains height, tilt and roll |
| **Body senses** | no | a few typed tokens, drawn with the picture by the one predictor, through their own small encoder and decoder and **with their own normalised loss:** one battery number would vanish beside the picture's 1,880 (agreed 23 December). Movement stays drawn first |
| **Image** | 63 × 63 | 126 × 126, cells of 14 pixels: the cell size becomes a setting. The coarse view stays as coarse, so the eye finally matters |
| **Own body in view** | no | `covers`: cells that never show the world (already in the arm) |
| **Light** | constant | sun, shadow, headlights: one lighting code per frame may not be enough |
| **Position** | exact | believed, with its doubt ([below](#where-the-rover-is)). With this camera, an error of about 10 cm and 2° keeps 56% of points in their exact cell and 99.6% within one cell (Codex). Footprints then stop being optional |
| **World length** | 1,000 steps | hours: 1.5 million points and about 380 MB per hour at 5 frames a second. Needs a spatial index and a bound; the clock stops telling ages apart after 5,250 frames (17 minutes) |
| **Mission, rewards, tests** | the benchmark's | to design |

**The mission must need memory.** Before any large corpus, simple controllers with no memory must fail at it. The first two tried didn't need it (Codex, `20261222_rover_decision`): once a driver feels the ground for half a second,
remembering the last trip adds nothing to its braking; and choosing the less slippery side from memory was no faster than always taking each map's better side. Memory pays when the choice comes *before* anything can be felt.

**Worlds, bodies and data** (Earth first; then Mars, the Moon and Titan, in an order still open; small changes of the body between them) are in [AGENT.md](AGENT.md#the-rover-the-user-12-16).

### Where the rover is

**Agreed (the user, 27 December):** a position carries its doubt. Saccade keeps a running belief of where it is. Sensed movement carries it along, and Mamba judges it: at every step it asks the shared memory "where have I seen this?", weighs the answers, and says how far off the count is. Each moment is filed under the place
believed in at the time. There is no graph of positions. Holding several guesses, and preferring one visit's memories to another's, have to emerge.
**It is worked out as fine-tunes of the maze agent AP1.6** (the user, 28 December). In the end it has to be learned inside AP1, from recordings that may lack true positions and distances.

**The design: [PLACE.md](PLACE.md).** Its teacher is the movement as it was recorded (agreed 28 December), and a memory is never corrected, its place included. Codex has built it for the maze agent. For the rover it means a good sense of turning: with commands alone, turns are what gets lost. Earlier checks: [20261227_spatial_belief](../../artifacts/experiments/20261227_spatial_belief/RESULTS.md). How brains and robots correct a position: [RESEARCH.md](../../artifacts/experiments/20261227_memory_correction/RESEARCH.md).

## Order (agreed 27 December: one run of each until there is funding)

1. AP1 in Craftax on the shared memory, without a motor (Codex). Finished on 27 December, about level with AP1.5: rewards foreseen 2% better, pictures 2% worse. Its test of eight motors chose the one around the look
   ([AGENT.md](AGENT.md), decision 1).
2. **AP1.6:** the same recipe in the mazes, with three rounds for Mamba, and exact position and depth. Reviewed by Codex, checked on the card, **training since 28 December, 12:15:** [the plan](../../artifacts/experiments/20261227_ap16_mazes/PLAN.md), about 11 h 30.
3. **AW1.6:** the motor around the look in the mazes, on AP1.6, and the game's score. Written and tested on the processor, **waiting for Codex's review:** [the plan](../../artifacts/experiments/20261228_aw16_motor/PLAN.md).
4. **The sense of place,** as fine-tunes of AP1.6 (the user, 28 December): [PLACE.md](PLACE.md), section 6.
5. Dreams with a moving camera: watch 500 steps, imagine the next 500. Nothing to train, so it can be read as soon as AP1.6 is done.
6. A small AL1 in the mazes.
7. The rover: senses and mission first, with the simple controllers and a small pilot corpus; then AP1, AW1 and the real AL1.

What passes moves into `saccade/`, Craftax becoming the `w = 1` case.

## The five design questions, after Codex's review

| Question | For this run | Evidence | Later |
|---|---|---|---|
| **Footprints:** may a stored cell fill several cells seen from closer? | No, deferred | Up to 3 cells wide, coverage rises from 79 to 88% of cells for 11% more candidates (`footprint.txt`), but false matches on places never seen rise from 23 to 31% (Codex) | Wider when position is uncertain: the rover needs it |
| **The screen record:** should it follow the world? | No | It holds motion and recent change; the store holds the world | Measure it by turning speed first |
| **The sky:** store it? | Yes, as now | It is 30% of the candidates and the newest one in 11% of long returns. Skipping it would put the right surface first in 69% of them instead of 61%. The reader is given each point's distance, so it can learn to skip it | For the rover, keep it as a direction. In the mazes the two are the same (98.6% of sky cells either way) |
| **Distance readout:** shape the encoder? | No | Depth already reaches the encoder through its input and the other losses | Judge it on drawn frames (not measured yet; needed for dreams) |
| **Order inside one frame:** nearest first? | No | It changes nothing: 60.5% against 60.8% now, and no order can pass 64.3% (`order.txt`) | Closed |

## Sources

[Mirage](https://arxiv.org/abs/2606.09828) · [MosaicMem](https://arxiv.org/abs/2603.17117) · [RayRoPE](https://arxiv.org/abs/2601.15275) ·
[Rotary frequencies](https://arxiv.org/abs/2612.00223) · [LOCI](https://arxiv.org/abs/2609.40222) ·
[Memory Maze](https://arxiv.org/abs/2210.13383) · [DayDreamer](https://arxiv.org/abs/2206.14176) ·
[JPL Open Source Rover](https://github.com/nasa-jpl/open-source-rover)
