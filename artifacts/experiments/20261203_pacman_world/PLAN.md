# The Pac-Man world for the 8 December demo: plan (12-03, for review; nothing built or trained yet)

**Agreed with the user (12-03):**
- **The game:** arcade Pac-Man, with arcade Ms. Pac-Man as the second world. Both come from Shaun Williams'
  arcade-accurate remake (`masonicGIT/pacman`, GPL-3, JavaScript).
- **Fallback:** ALE Ms. Pac-Man.
- **The periphery:** it stays at 3 × 3 per cell. Pellets and walls are then mostly invisible outside the glimpse: a
  controlled setting that shows off the eye.
- **The HUD:** kept (the user's argument: frequent score changes give coverage).

## 1. The engine and how data is collected (prototyped 12-03, scratch harness)

- **Running it:** headless Chromium, driven through raw DevTools `Runtime.evaluate`. The page is the remake's
  `debug.htm`, which exposes its globals. The game's own global `Map` breaks Playwright's page helper, so the helper
  isn't used.
- **The loop:** each step calls `state.update()`, one arcade update at 60 Hz. The joystick is `pacman.inputDirEnum`,
  and a frame is drawn and read back raw.
- **Seeded:**
  - `Math.random`, the engine's only randomness (frightened ghosts, Ms. Pac-Man's ghosts, fruit), is replaced before
    the game loads by a seeded generator.
  - The same seed gives identical records and frames (checked).
- **Throughput:** 167–173 frames/s per browser with a scripted player and full-frame readback, so about 1,400 frames/s
  on 8 of the 12 cores.
- **Episodes and start levels:** an episode is one game, until game over. A game can start at any level
  (`newGameState.setStartLevel`), which covers all four Ms. Pac-Man mazes and the later speeds without a strong player.

## 2. The frame

- **The screen:** the arcade screen exactly, 224 × 288 with its HUD (score, high score, lives, fruit). The remake's
  own margin and on-screen "MENU" button are cut away; they aren't the game.
- **Square at native resolution:** padded with black to 288 × 288, which is 9 × 9 cells of exactly 32 px. No
  resampling at all. The two padding columns are constant black (18 of the 81 cells).
- **Through the senses** (`sheets/senses_live_288.png`): the 3 × 3 periphery keeps Pac-Man, the ghosts and the
  energizers as coloured blobs. Pellets and score digits vanish, and walls are faint.
  - **Corrected 12-03 evening** (`periphery_info/`): they vanish to the human eye, not from the periphery's input.
    Erasing a pellet shifts the rounded 3 × 3 input by 5–17 levels. The score line's view determines the score in
    nearly every frame (16,700 views, 38 shared). Whether they're lost depends on the learned 16-number code. A glimpse shows a 96 × 96 window
  at full resolution.

## 3. What Saccade needs changed (canonical code, for review)

Today the cell size is fixed at 7 px and the frame at 63 × 63 (model.py, data.py, chooser.py). The proposal:
- **Cell size becomes a config value** (`perception.cell`; 7 stays the default, so P1.5 and AP1 are unchanged; 32 for
  Pac-Man).
  - The frame is 9 × cell, the glimpse crop 3 × cell, and the pixel heads' output per cell is cell² × 3 = 3,072.
- **The fovea encoder for large cells** (a design choice, for review):
  - Today it runs two 3 × 3 convolutions at full resolution, then a cell-sized stride-cell convolution. At 32 px
    that is 21x the pixels and a 4.2 M-parameter per-cell convolution. Its full-resolution activations (about 1.4 GB
    per microbatch) don't fit beside the denoiser on 6 GB.
  - **Proposal:** a stride-4 stem (4 × 4 patches, half a tile, so the 2 × 2 pellets survive), then per-cell pooling to
    the token.
  - **Alternative:** keep the stack and checkpoint it, at about 0.3 s more per update.
- **Unchanged:** the periphery at 3 × 3 per cell (the user), 16 dims, the 81 + 9 + 1 + memory tokens, so the
  denoiser's cost is the same; the record; Mamba.
- **Actions:** 5 (none, up, left, down, right), held for the frame's arcade updates.
- **The place memory is off** for a fixed camera: it would key every frame to the same pose. The config has no
  `memory:` section for this world.

## 4. Frame stride and play speed

- **Real-time speed:** with k arcade updates per frame, the dream plays at real speed at 60 / k frames per second.
- **Proposal: k = 2 at 30 FPS.**
  - Pac-Man moves about 2.5 px per frame, which looks smooth.
  - The interactive loop measured 65 FPS for Craftax-sized tokens (CUDA graphs, K = 4), so 30 FPS leaves room for
    the eye and the display.
- **k = 4 at 15 FPS** halves the frames per game-second but jumps about 5 px (0.6 tile) per frame.
- **What k = 2 asks of the belief:** the energizer's fright (about 6 s) is about 180 frames, far beyond the temporal
  window, so it must be held in Mamba's belief.

## 5. The players (the data's distribution)

The prototype player (search for the nearest dot or frightened ghost, avoiding tiles within 3 of active ghosts, 3%
random holds) is too weak: three games ended in level 1 at 1,750–2,340 points, with no ghost eaten. A third of the
frames were the "READY!" pause or the death animation.

**The mix to build:**
- **Planners:** a better planner (ghost headings, fleeing, energizer timing, chasing frightened ghosts) for level
  clears and ghost eating.
- **Exploration:** junction-random walkers.
- **The remake's own autoplay.**
- **Human-like input:** holding directions, turning early before junctions, pressing into walls, reversing.
- **Per episode:** a random start level and random player parameters.

**Coverage targets, measured before training:** level clears, ghosts eaten, energizers, fruit, deaths, every maze
(Ms. Pac-Man), and both cutscene policies. The proposal is to skip intermission cutscenes; they aren't interactive.

## 6. The HUD, measured (prototype, k = 4)

- **How often the score changes:** in 24–31% of playing frames, almost all +10 (dots) and a few +50 (energizers).
- **Carries:** about 10% of changes carry into a second digit, about 1% into a third. A million frames gives about
  25,000 carries.
- **The digits are invisible to the human eye at the periphery's acuity, but not to its input** (corrected 12-03
  evening, `periphery_info/`): the rounded 3 × 3 view of the score line determines the score in nearly every frame.
- **Fallback:** the demo screen can also show the sum of predicted rewards.
- **One risk to weigh:** the eye fine-tune fixated Craftax's counters (`20261202_eye_finetune`). A score changing every
  few frames may be an even stronger attractor for the information drive. Codex's eye work should check this on Pac-Man
  frames.

## 7. Storage

- **Frames:** 224 × 288 × 3 raw (the padding is added at load), 194 KB each.
- **Compression:** anti-aliased drawing gives about 512 colours, so no palette. Mostly black, so lossless compression
  per episode chunk should take a million frames to roughly 5–10 GB. To measure.
- **Per frame:** the action, reward (the score change), the termination (game over), lives, level, the game state,
  and the seed and player parameters per episode.

## 8. Order of work, if agreed

1. The generator: players, a coverage report, about 1–2 M frames of Pac-Man first. Ms. Pac-Man is the same code with
   mode 1.
2. The cell-size config and the large-cell fovea in `saccade/`, with tests: 7 px bit-equal to today, and a 32 px
   smoke run.
3. Training the Pac-Man world: its recipe and budget, and whether the eye trains from the start, to decide with the
   user and Codex.
4. The interactive app: keyboard to action, CUDA graphs, display decode, eye overlay.
