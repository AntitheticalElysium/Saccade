# The demo display in the remake's own look (12-05)

**The user, 12-05 evening:** the display must look exactly like the remake Saccade learned from, so the audience can't
tell they're playing inside Saccade's imagination. Codex's schematic display is replaced; the state readers it fitted
(`20261205_state_display`) are kept.

## How it works (`saccade/demo_display/`)

- **The world** (`world.py`, Codex's loop): AP1-P v2 warmed on a DEV game's real frames, then every frame dreamed
  from the held key alone.
- **The readers** (`readers.py`): frozen heads on each dreamed 9 × 9 periphery. They give Pac-Man, the four ghosts
  by colour, frightened ghosts, all 244 pellet sites, fruit, heading, phase and lives. Nothing goes back to the world.
- **The scene** (`state.py`): carries over what one frame can't give:
  - facing, the mouth (one step per pixel moved) and the ghosts' legs;
  - the death and level-end clocks;
  - the level and the score (each sampled reward once).
- **The renderer** (`remake.js`, `remake.py`): the corpus's own renderer, Shaun Williams' remake at the pinned
  commit, loaded exactly as the collector loads it.
  - It only draws: the executive is stopped and `state.update()` is never called.
  - One frame takes about 6 ms.

**Coordinates:** a sprite's box centre (the readers' labels) is the remake's actor pixel to within half a pixel. This
was measured on 120 renders per sprite, so positions only lose the 32 px pad.

**Not read, so not shown:**
- ghosts' eyes after they are eaten;
- the points shown when a ghost or fruit is eaten;
- frightened ghosts flashing white.

**The walls are the fixed maze.** The high score is the session's best.

## The display's own error: real frames through it (`factual.py`, `run/factual.json`)

Setup: 16 DEV segments of 150 frames each. Real tokens go through the readers and the remake, and the result is
judged against the real frame with the world test's pixel judge.

- **Pixels:** 98.6% of screen pixels are within 24 levels of the real frame.
- **Pellets:** 95.4% of visible pellet sites agree.
- **Lives:** 99.9% agree. **Phase:** 90.1% against the record.
- **Pac-Man:** shown on 96.1% of the frames where he is on screen; median 1 px off, 95% within 4 px. He is also
  shown on 37% of the 201 frames where the real frame has none.
- **Ghosts:** each is shown on 84–89% of the frames where it is on screen; median 1 px off, 91–97% within 4 px.
  - The misses come in runs, not single frames: only 16–27% are isolated.
  - Miss rate: 13% in the open maze, 68% when two sprites overlap, 5% in the house.
  - So a one-frame hold would not fix them.
- **Frightened ghosts:** the count agrees on only 38% of the frames that have them.
- **With the readers' own decisions instead of Codex's 95%-precision thresholds:** Pac-Man 98.9%, ghosts 85–96%,
  more false appearances, and frightened ghosts worse overall. Not adopted.

## Dreams in the remake's look (`dream.py`; CPU, the game's recorded keys)

- **`run/dream_pacman-11152_96.mp4`** (96 real frames, 300 dreamed):
  - the ghosts thin from 2.7 per frame to under 1 by frame 225;
  - Pac-Man is missing from most of the first 75 frames;
  - after a death the dream stays in the dying phase, and READY! never returns.
- **`run/dream_pacman-10089_1032.mp4`** (mid-game, last life): Pac-Man vanishes from about frame 35 to 90, then
  returns. The game ends at frame 208, after a death with no lives left.
- **When the dream loses Pac-Man, the tracker is certain he is absent:** P(absent) has a median of 1.0. On real
  DEV tokens it is unsure (max < 0.6) on 1.2% of frames. So these losses are in the dream, not in the display.
- **Codex's loop on CPU is not the cause.** From 8 of the world test's archived starts it finds Pac-Man on
  97 / 91 / 67 / 78% of frames per 8-frame block. The archived GPU dreams give 97 / 92 / 95 / 86%. The early blocks
  match; the later ones are within noise on 8 starts.

**Speed:** 125 ms per world step on 6 CPU threads with the persistent-context run on the GPU. Reading and drawing add
about 9 ms, so the CPU plays at roughly 0.75× game speed. The GPU is not measured: it is busy with that run.

## Play

```bash
.venv/bin/python -m saccade.demo_display --episode 4 --prefix 1032 [--device cuda] [--record out.mp4]
```

Arrows / WASD steer, Space pauses, R restarts, Esc quits. `--headless N` dreams N frames with the episode's own keys.
