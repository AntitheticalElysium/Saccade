# From Craftax to a camera: Memory Maze, then the rover

**For:** the user and Codex. Reviewed by Codex on 22 December; corrected since. **No maze run is scheduled.** A second audit, of what
Craftax gave us for free, found gaps this document doesn't have yet: read `artifacts/experiments/20261222_shift_audit/AUDIT.md` and `PROPOSAL.md`
first. The judge described below is retired: it asked the memory, not the camera, what had been seen.
**Status:** the 3D memory is built and tested in an arm (`artifacts/experiments/20261222_maze_3d`). It hasn't been trained. The
rover has a body that drives. `saccade/` is unchanged by either; each part moves there only once its test passes.

## The idea

Saccade knows one thing about space: in Craftax, a step shifts the screen by one cell. A camera breaks that. Turning, distance
and occlusion decide where a place appears.

**The change is one idea: each stored cell keeps the 3D point it showed.** To recall, the points of the store are projected into
the present view, and each screen cell's candidates are the points that land in it. The rest of the memory stays: one append-only
store, one writer, the learned reader, its clock, and Mamba's own read.

Craftax is the special case where the camera looks straight down. On 7.6 million candidates from real Craftax streams, the 3D
address finds exactly the sightings that today's integer address finds, in the same order (`parity.py`).

## What changes

| Part | Today | In the arm | Lesson from the literature |
|---|---|---|---|
| **A frame's place** | row and column | the camera's matrix, each cell's 3D point and distance, the sensed motion (`space.py`) | Mirage and MosaicMem lift each latent cell or patch to 3D with depth |
| **Candidates** | same address | points that project into the cell | Mirage keeps only the nearest point and leaves moving things out. We keep all of them |
| **Choosing among them** | content, age, address match | content, age, and what the two views say of each other: depth now, how much closer or farther than then, distance from the cell's centre | MosaicMem lets attention decide |
| **Recent frames** (temporal attention) | bands that carry the location code | a past token sits where its point appears in the present view | RayRoPE, with known depth; MosaicMem's warped RoPE; frequencies down to one patch help (2612.00223) |
| **Image** | 3 channels | 4: colour and log depth, through the same encoder, fovea and glimpse prediction | DayDreamer: every sensor into one encoder |
| **Movement head** | five moves | forward, left and turn, one after the other, each over 64 bins | Navigation World Models' action |
| **Distance readout** | none | each cell's distance from its token, so a dreamed frame can enter the memory | Mirage re-estimates depth for each generated chunk |
| **Loader** | positions from Craftax labels | geometry from the corpus | — |

About 320 lines, 63 of them the new `space.py`, all listed as exact replacements in `edits.py`. Mamba, the record, the denoiser's depth and width, the losses,
the eye's training and the trainer's loop are untouched.

**The frame being predicted never reveals its own depth.** Its tokens use only their place on the screen. A test destroys the
target's depth and checks that its prediction doesn't move by a single bit, while later frames do.

### Why not just the nearest point

On our mazes the nearest stored point is the right surface in only 65–69% of cells: mazes have corners, and points behind a wall
fall in the same cells. Only 19–34% of all candidates lie on the surface the cell shows. The reader must learn occlusion, so it
gets the depth and both kinds of head: softmax heads can prefer the nearest, stick-breaking heads the newest.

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
the model estimates both. The order of removal: position first (from the movement head), then depth (RayRoPE learns it without
labels, for about 4% more training time than PRoPE, another camera encoding).

## Memory Maze

- **Corpus.** The official environment, 9 × 9 and 15 × 15 in equal parts, 1,000 steps per maze, as its offline benchmark. The player walks shortest
  paths to random points, or half the time to the requested object, with 0, 5, 10 or 25% random actions. 130 batches of 24
  mazes: 2,880 for training, 48 monitor, 96 DEV, 96 FINAL. Complete around 18:30 on 22 December.
- **Exact.** Our faster stepping gives the official poses and rewards step for step. Images come from a software renderer:
  0.2 of 255 from the GPU's on average.
- **Cost, measured** with the eye taught and served: 2.16 s per update at 64 steps, 8.3 s at 256. A full AP1 takes about **15.5
  hours**, against about 14 for Craftax. Peak GPU memory 3.9 GB.
- **No deaths,** so the eye's release drops its death guard, and the continuation head learns a constant.

### How the maze run is judged

`recall.py`, on the 96 held-out mazes, at the first checkpoint (2.56 M frames, about 1.6 hours in) and at the end. The same frame is
predicted four times, with the same noise, record and belief:

| Memory | What beating it shows |
|---|---|
| **its own** | — |
| **none** | The memory helps |
| **its own places and ages, another maze's contents** | It helps by *what* it remembers |
| **another maze's, whole** | This maze matters. Not decisive alone: in 21% of long returns that memory has no point in the cell at all |

**The cells that count** were last seen 65 or more steps ago, over *every* earlier frame: 17,866 cells, in all 96 mazes. The first
version of this test skipped the last eight frames instead of counting them. 71% of its "long returns" had been seen within
those eight frames, most of them one step before (Codex's review, `20261222_launch_review`).

**Decision,** fixed before any training. Both sizes pooled, resampling the 48 pairs of mazes that lend each other their memory:
- **gain:** its own beats none *and* the swapped contents, both intervals above zero, in both sizes. The run goes on.
- **harm,** or a broken reading: the run holds until one of us releases it.
- **unclear:** the run goes on to the second checkpoint and is read again. Anything but a gain then holds it. The first reading comes at a
  tenth of training, before the denoiser's shortcut training starts, so "not yet" is a real possibility.

Reported beside it, never deciding: prediction from pure noise; cells inside the coloured border, and above the floor; places never
seen and just seen; the movement head against each command's own distribution, by likelihood and by medians; distance read from
drawn frames. The looks are uniform: this tests the memory, not the eye. Every cell's error is saved, so Codex's grader
can check the result independently.

**Before the run starts,** the queue requires all 130 batches whole, in the right splits and sizes, then rehearses the training loop, an exact resume
and the judge. Any failure holds.

**What to call it:** predictive memory in Memory Maze, *given exact position and depth*. The published benchmark differs in more than
that: 30 M steps per size, one model per size, frozen probes of the walls and objects. That test comes later.

Later, with dreams: walk away and back in imagination, and compare the wall with the one that was there. That's also the demo.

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
| **Body senses** | no | a small input beside reward and termination, to Mamba and to the forecasts |
| **Image** | 63 × 63 | 126 × 126, cells of 14 pixels: the cell size becomes a setting. The coarse view stays as coarse, so the eye finally matters |
| **Own body in view** | no | `covers`: cells that never show the world (already in the arm) |
| **Light** | constant | sun, shadow, headlights: one lighting code per frame may not be enough |
| **Position** | exact | exact first, then estimated. With this camera, an error of about 10 cm and 2° keeps 56% of points in their exact cell and 99.6% within one cell (Codex). Footprints then stop being optional |
| **World length** | 1,000 steps | hours: 1.5 million points and about 380 MB per hour at 5 frames a second. Needs a spatial index and a bound; the clock stops telling ages apart after 5,250 frames (17 minutes) |
| **Mission, rewards, tests** | the benchmark's | to design |

**The mission must need memory.** Before any large corpus, simple controllers with no memory must fail at it.

## Order

1. AP1.5 on Craftax (running).
2. The arm's open choices settled with the user, tested on the GPU, then a short maze pilot. Then AP1 on the mazes, with the check
   above at its first checkpoint.
3. What passed moves into `saccade/`, Craftax becoming the `w = 1` case.
4. The rover's senses and mission, with a small pilot corpus. The simple controllers first.
5. AP1 on the rover.

## The five design questions, after Codex's review

| Question | For this run | Evidence | Later |
|---|---|---|---|
| **Footprints:** may a stored cell fill several cells seen from closer? | Under discussion | Up to 3 cells wide, coverage rises from 79 to 88% of cells for 11% more candidates (`footprint.txt`). It needs a new gradient in the kernel, tested on the GPU | Wider when position is uncertain: the rover needs it |
| **The screen record:** should it follow the world? | No | It holds motion and recent change; the store holds the world | Measure it by turning speed first |
| **The sky:** store it? | Yes, as now | It is 30% of the candidates and the newest one in 11% of long returns. Skipping it would put the right surface first in 69% of them instead of 61%. The reader is given each point's distance, so it can learn to skip it | For the rover, keep it as a direction. In the mazes the two are the same (98.6% of sky cells either way) |
| **Distance readout:** shape the encoder? | No | Depth already reaches the encoder through its input and the other losses | Judge it on drawn frames (now in `recall.py`) |
| **Order inside one frame:** nearest first? | No | It changes nothing: 60.5% against 60.8% now, and no order can pass 64.3% (`order.txt`) | Closed |

## Sources

[Mirage](https://arxiv.org/abs/2606.09828) · [MosaicMem](https://arxiv.org/abs/2603.17117) · [RayRoPE](https://arxiv.org/abs/2601.15275) ·
[Rotary frequencies](https://arxiv.org/abs/2612.00223) · [LOCI](https://arxiv.org/abs/2609.40222) ·
[Memory Maze](https://arxiv.org/abs/2210.13383) · [DayDreamer](https://arxiv.org/abs/2206.14176) ·
[JPL Open Source Rover](https://github.com/nasa-jpl/open-source-rover)
