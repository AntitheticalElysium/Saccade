# From Craftax to a camera: Memory Maze, then the rover

**For:** the user and Codex, to review before the maze run starts (about 08:00 on 23 December).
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

`recall.py`, at the first checkpoint (2.56 M frames, about 1.6 hours in) and at the end, on held-out mazes. Each target frame is
predicted three times with the same noise: with its own memory, with none, and with another maze's memory.

| Reading | What it says |
|---|---|
| Own memory beats none on places last seen 65+ steps ago | The memory carries something |
| Own memory beats **another maze's** there | It carries *this* place, not just "what mazes look like" |
| No gain on places never seen | The gain isn't an artefact of having a store |
| The movement head beats each command's average motion | Dreams can move |

The run pauses there for this reading, then goes on by itself; nobody has to be present. **If the second line fails, we should
stop it.** Then look at whether the right points are among the
candidates (they are, by the table above), whether the reader picks them, and whether the values say anything.

Later, with dreams: walk away and back in imagination, and compare the wall with the one that was there. That's also the demo.
Then the benchmark's own offline test: read the maze's layout from the state.

## The rover

**Body** (`artifacts/experiments/20261222_rover_body`). JPL's Open Source Rover, from JPL's geometry: six driven wheels, four
steered, rocker-bogie. In simulation it follows commands within 3%, climbs 30° slopes and 20 cm steps (an upper bound: its frame touches nothing yet), and runs 37
times faster than real time on one core. Weight, motor and battery figures are nominal until a real one is weighed.

**Fixed once, so that a richer world never needs a new interface:**
- **Senses:** colour and depth from a mast camera at 0.9 m, wheel speeds, motor current, tilt and turn, battery.
- **Commands:** speed, turn rate, lights, take a sample.
- **What grows:** terrain, grip, light, weather, gravity.

| | Needed for the maze | Also needed for the rover |
|---|---|---|
| **3D memory, temporal attention, movement head, depth** | yes | the same code; motion gains height, tilt and roll |
| **Body senses** | no | a small input beside reward and termination, to Mamba and to the forecasts |
| **Image** | 63 × 63 | 126 × 126, cells of 14 pixels: the cell size becomes a setting. The coarse view stays as coarse, so the eye finally matters |
| **Own body in view** | no | `covers`: cells that never show the world (already in the arm) |
| **Light** | constant | sun, shadow, headlights: one lighting code per frame may not be enough |
| **Position** | exact | exact first, then estimated. At 0.9 m the memory tolerates about 10 cm and 2° (`20261222_rover_memory_geometry`) |
| **World length** | 1,000 steps | hours. The store grows without limit today; how to bound it is open |
| **Mission, rewards, tests** | the benchmark's | to design |

**The mission must need memory.** Before any large corpus, simple controllers with no memory must fail at it.

## Order

1. AP1.5 on Craftax (running).
2. AP1 on the mazes, with the check above at its first checkpoint.
3. What passed moves into `saccade/`, Craftax becoming the `w = 1` case.
4. The rover's senses and mission, with a small pilot corpus. The simple controllers first.
5. AP1 on the rover.

## Questions for review

1. **Footprints.** Is 8 points of coverage worth a more complex kernel now, or after the first reading?
2. **The record** keeps a history per *screen* cell. When the camera turns, one cell mixes different places. It stays for now, as in
   Craftax, where walking does the same. Should it follow the world's points instead?
3. **The sky** is stored as points 100 m away, about 30% of the candidates. Harmless, or a waste?
4. **The distance readout** learns from tokens without shaping them. If distance turns out poorly kept, it should join the grounding losses.
5. **Order of the stick-breaking heads.** Newest first, as in Craftax. Front to back would be volume rendering's rule.

## Sources

[Mirage](https://arxiv.org/abs/2606.09828) · [MosaicMem](https://arxiv.org/abs/2603.17117) · [RayRoPE](https://arxiv.org/abs/2601.15275) ·
[Rotary frequencies](https://arxiv.org/abs/2612.00223) · [LOCI](https://arxiv.org/abs/2609.40222) ·
[Memory Maze](https://arxiv.org/abs/2210.13383) · [DayDreamer](https://arxiv.org/abs/2206.14176) ·
[JPL Open Source Rover](https://github.com/nasa-jpl/open-source-rover)
