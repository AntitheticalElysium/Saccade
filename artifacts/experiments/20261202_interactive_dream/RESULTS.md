# Interactive dreaming on P1.5: speed, display and what Atari looks like to Saccade (12-02)

**What this is for:** measurements behind the 8 December demo discussion, run on the user's training laptop (RTX 3060
Laptop GPU, 6 GB). No weights are trained.

**Code:**
- `probe.py fps` and `probe.py display` use P1.5 (`20261116_p15/run/ckpt_10.pt`).
- `atari_view.py` runs on the CPU only.

## 1. How fast a self-fed frame is

**The loop** is the controlled dream replay's (`20261130_t3_integrated/dream.py`), without T3:
- the sampler, the context commit, the record, the belief, and a sampled reward and termination;
- a random command per step;
- a fixation drawn between the coarse and fine stages through the sampler's `choose` hook;
- the display decode: TSP's mean on all 81 cells, with the fovea reconstruction over the fixated window, copied to the
  host as uint8.

**The settings:** batch 1, bf16 autocast as in training, eager PyTorch, a 16-frame real start, 50 warm frames then 300
timed.

**Two passes:**
- The end-to-end pass synchronises once per frame.
- The component pass synchronises around every part. It adds the existing chooser head's forward on dummy inputs
  (1.1 ms), to price it.

| Sampler steps K | Full / glimpse-only denoiser passes | Frame, median (p95) | Frames per second |
|---:|---:|---:|---:|
| 1 | 3 / 0 | 51.0 ms (52.5) | **19.6** |
| 2 | 4 / 1 | 70.3 ms (72.1) | **14.2** |
| 4 (trained setting) | 6 / 3 | 108.7 ms (111.8) | **9.2** |
| 8 | 10 / 7 | 184.8 ms (187.7) | **5.4** |

**At K = 4, the parts:**

| Part | Time |
|---|---:|
| Sampler | 82.0 ms |
| Context commit (one full pass) | 11.8 ms |
| Mamba belief step (two tokens) | 12.0 ms |
| Record and percept embedding | 0.9 ms |
| Outcome | 0.7 ms |
| Display decode to the host | 1.0 ms |

**What the parts show:**
- **Per pass:** a full denoiser pass costs about 12-13 ms at batch 1, and a glimpse-only pass about 5 ms.
- **No slow-down over time:** frame time does not grow over 350 frames. The temporal cache holds 4 frames per temporal
  layer, and the record and belief are fixed-size.
- **Memory:** peak CUDA allocation is 0.35 GiB.
- **Launch-bound:** at batch 1 every part is bound by kernel launches. This matches the 11-30 measurement, where the
  native sampler took 76.9 ms at 1 stream and 78.0 ms at 16 (`20261130_t3_writer_noise`).
  - The Mamba-3 step costs as much as a denoiser pass, for two tokens.
  - CUDA graphs and a recurrent Mamba step are the obvious levers. Neither is measured here.

**What K costs in quality:** the 11-20 K sweep (`20261120_switching_dissection`, step-1 hazard of starting mobs)
measured this.

| Mob | K = 1 | K = 2 | K = 4 | K = 8 |
|---|---:|---:|---:|---:|
| Cows | 0.091 | 0.082 | 0.077 | 0.065 |
| Skeletons | 0.349 | 0.164 | 0.109 | 0.102 |

## 2. A full-frame display from the existing pixel heads

**The setup:** 8 DEV episodes × 96 real frames, each frame with a uniform-random fixation. TSP's mean is decoded on all
81 cells from:
- the belief predicted before the frame;
- the frame's periphery tokens;
- lighting.

**The scores:** per-cell mean squared error in [−1, 1] pixel units, against the true pixels.

| Decode | Map rows | HUD rows | Fixated cells | Other cells |
|---|---:|---:|---:|---:|
| TSP on all 81 cells | 0.00021 | 0.00014 | 0.00023 | 0.00019 |
| Plus the fovea reconstruction at the fixation | 0.00019 | 0.00013 | 0.00009 | 0.00019 |
| The periphery's own view (3 × 3 acuity, upsampled) | 0.0172 | 0.175 | 0.0425 | 0.0535 |

**What it shows:**
- **Near-exact:** about 1.8 grey levels RMS, and it is as good away from the fixation as at it.
- **The caveat:** Craftax draws each cell from a small set of textures, so a 16-number token at 3 × 3 acuity names the
  tile and TSP paints it. This does not carry over to a game whose cells are not a small tile set.
- **Renders:**
  - `run/display_{0,2,4}.png`: real | periphery view | TSP | TSP plus fovea, at frames 8, 40 and 80.
  - `run/display_{1,3,5}.png`: 32 self-fed steps at K = 4 from frame 48 with the recorded commands, every fourth frame,
    real above and dream below.
- **The dreams:** they stay crisp and Craftax-like, follow the real scene, then invent plausible terrain when the player
  moves into unseen ground. One branch reproduces the night-to-day change.

## 3. Atari through Saccade's senses

`run/atari_<game>.png`, three mid-game frames each, from the installed ALE 0.12 ROMs and a random policy. The panels,
left to right:
1. the native frame;
2. the 63 × 63 frame;
3. the periphery (each 7 × 7 cell pooled to 3 × 3 and rounded, as `Perception` does);
4. the 21 × 21 full-resolution crop at the centre window.

| Game | In the periphery |
|---|---|
| Ms. Pac-Man | Maze, pellets and sprites are legible at 63 × 63. The pellets disappear, Ms. Pac-Man is close to invisible and the ghosts are faint smudges. A 7 × 7 cell spans about 3 × 2 maze tiles, so it is not one tile. |
| Breakout, Pong | The ball mostly disappears. |
| Space Invaders, Freeway | Invaders, shields, cars and the player survive as blobs. |

## 4. The datasets named in the demo thread

From their own pages:

| Dataset | What it holds |
|---|---|
| Minari `atari/mspacman/expert-v0` | 14,640 steps in 10 episodes. Unprocessed 210 × 160 RGB, Discrete(9). Generated by CleanRL PPO, frame-skip 4, sticky actions 0. |
| DQN Replay (`google-research/batch_rl`) | 50 M steps per game, frame-skip 4, sticky actions 0.25, legacy atari-py ROMs. TorchRL's loader shows observations of shape [84, 84] uint8. |

The installed ALE runs every one of these games locally, with any action mix.

## 5. The same loop with CUDA graphs (12-03, `graphs.py`)

**The setup:**
- **Graphs:** each deterministic stage of the batch-1 loop is captured once (coarse ladder, glimpse cascade, context
  commit, record + embedding + outcome features, belief step, display decode) and replayed on static buffers.
- **Random draws:** they stay outside the graphs, in `probe.step`'s order.
- **Two substitutions:** the temporal position becomes a device tensor, and Mamba-3 uses the fixed one-segment layout
  of `20261123_step_costs`.
- **Parity was a condition for timing (Codex's review):** over 64 frames, every percept, fixation, reward,
  termination, temporal K/V, Mamba carry, belief and record state, plus the generator's final state, had to equal the
  native eager loop's bit for bit.
- **Timing:** all three loops were timed from the same real start, 20 warm and 300 timed frames, each frame ending in a
  synchronisation after its state copies.

| Sampler steps | Native eager | Split eager | CUDA graphs | Graphs, frames per second | Parity, split / graphs |
|---:|---:|---:|---:|---:|---|
| 1 | 51.0 ms | 49.2 ms | **7.13 ms** | **140** | exact / exact |
| 2 | 71.4 ms | 70.0 ms | **9.86 ms** | **101** | exact / exact |
| 4 (trained) | 110.1 ms | 108.7 ms | **15.28 ms** | **65** | exact / exact |
| 8 | 186.3 ms | 185.6 ms | **26.12 ms** | **38** | exact / exact |

**What it shows:**
- **Same computation, 7× faster:** the captured loop computes exactly what the native loop computes (every state and
  the generator, 64 frames, all four step counts) at about one seventh of the time.
- **Stable timing:** p95 is within 0.2% of the median under graphs (native eager: within 3%).
- **Memory:** peak allocation 0.35–0.58 GiB.

**Limits:**
- Batch 1, P1.5, inference only.
- A training capture needs its own check: saved tensors across frames, backward.
- The keyboard and display loop around it is not included.

[Raw results](run/graphs.json) · [Log](run/graphs.log)
