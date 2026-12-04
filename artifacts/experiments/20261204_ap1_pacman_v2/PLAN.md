# AP1-P v2: plan (12-04; launched 23:22 with uniform looks throughout: the user's option A)

**What it is:** the Pac-Man demo world retrained on corpus v2 (`20261204_pacman_corpus_v2`).

**Why:** the world test (`20261204_ap1p_world_test` RESULTS.md) found AP1-P draws Pac-Man's turns at random. Under a
held key, the key explains 14% of where he ends up after 16 frames. Three other explanations were ruled out:
- resolution, sampling precision and the look's randomness all tested negative;
- training longer on the same data gave +18% from 50% to 100% of the run, far short of the gap.

**The user, 12-04:**
- 6 updates per frame (videos in the world test's `run/frame_skip/`);
- the corpus as scoped;
- the display as a renderer fitted afterwards on the frozen world, outside the recipe;
- hold the run: the eye is likely integrated into it tonight.
- **23:20, option A:** uniform looks for the whole run. The 8-block eye (Codex's `20261204_eye_depth`, the `d8_native`
  path) can't be dropped in: its head was fitted on a frozen Craftax world's tokens, and a Pac-Man world trained
  from scratch has none to teach it on. So the eye is fine-tuned on this run's frozen world tomorrow (taught, then a
  fine-tune with the eye in the loop). Its joint-training schedule (the user's preference: cleaner, closer to
  AGENT.md decision 3's "pretraining: the world and the eye") is worked out for the next overnight run.

## The recipe (`train.py`; `check_recipe` refuses anything else)

AP1-P's recipe (`20261203_ap1_pacman/train.py`, itself checked against P1.5's), with one key changed:

| Key | AP1-P | v2 |
|---|---|---|
| `data.corpus` | `artifacts/pacman_v1` | `artifacts/pacman_v2` |

- **The reward support stays [−0.9, 5,010]:** the game's fruit range. Corpus v2's largest per-frame reward is 3,000, as
  in v1, so the planned change had no basis and was dropped.
- **Everything else is AP1-P's:**
  - the past-glimpse route, the 32 px cells, the fovea's pieces, the microbatch split;
  - no place memory;
  - the seed;
  - the budget: 12.8 M frames.
- **The eye:** AP1-P's uniform looks, a stand-in. See the eye section below.

## The corpus (`20261204_pacman_corpus_v2` PLAN.md "Collection", `run/check.json`)

- 1,500 games, 1.41 M frames (TRAIN 1.06 M), 6 updates per frame, players pressing the next turn early.
- Seed 10005 regenerates byte for byte.
- 26.9% of frames carry a reward, against 9.5% in v1.
- Games are shorter than v1's, about 940 frames against 3,260. Training streams them back to back, so short games are
  not dropped; the belief resets 3.5× as often.
- The key's information about Pac-Man's next move, given his tile and direction: 0.278 bits per transition
  against v1's 0.222 (+25%; per training frame +23%), every game of both corpora, 50× the shuffled floor.

## Smoke test (12-04, 22:13-22:22; scratch output, no checkpoints)

- **4 updates:** a clean run. Update 1's losses match AP1-P's update 1 (same seed): reward 5.56 against 5.59, G1 0.317
  against 0.317.
- **30 updates, the machine otherwise idle:**
  - 3.12 s per update at update 25, against AP1-P's 2.81 (12-03; 2.85 median over updates 25-500), so about +10%;
  - peak memory 2.34 GiB, as AP1-P's.
- **The +10%: gone in the run.** The candidates were tonight's machine and v2's 3.5× more frequent game switches.
  - The control, AP1-P's recipe timed in the same conditions, was blocked: Codex's eye timing took the GPU at 22:22.
  - The run itself, launched after `/tmp`'s 13 GB of RAM-backed leftovers were cleared, gave 2.808 s at update 25,
    AP1-P's 2.81.
  - So host memory pressure fits; v2's data doesn't. Not a controlled test.

## Cost

AP1-P took 10 h 33 min:
- 6,250 updates of 64 frames at about 2.85 s;
- then 1,550 updates of 256 frames at about 11.9 s;
- peak memory 2.34 GiB of the card's 6 GiB in both phases.

| Eye | Estimate | Source |
|---|---|---|
| Uniform looks (as AP1-P) | about 11.5 h | AP1-P's 10.5 h, +10% |
| Codex's early-readout eye | about 12.5 h | +0.275 s per 1,024 frames, about +1 h over 12.8 M frames |
| Codex's exact eye | about 17 h | +1.6 s per 1,024 frames, about +5.6 h |

The eye costs are Codex's Craftax measurements (`20261204_eye_overhead` RESULTS.md: 16 streams × 64 frames, 49
windows).
- Pac-Man has the same 9 × 9 grid and 49 windows, but its cells are 32 px against Craftax's 7 (`model.py:1271`).
- So each sharp crop holds about 21× the pixels, and the cost on Pac-Man is unknown until the ported eye is timed.

## The eye (after this run: option A)

AP1's eye (the look token, trained by its drives from the first update: `saccade/design/AGENT.md` decision 3) replaces the uniform looks
when the user brings the final version. As of 12-04 evening:
- **Where Codex's eye stands:** it lives in experiment code on the Craftax route: `20261204_eye_runtime`
  (DESIGN.md, `runtime.py`) and `20261204_eye_overhead`.
  - It scores 49 windows (a 3 × 3 window on the 9 × 9 screen, the same on Pac-Man) and runs its own step adapter,
    with a CUDA graph and an eager fallback at episode boundaries.
  - Its certification covers the Craftax route without place-memory hooks. AP1-P has no place memory but does have
    the past-glimpse route, whose fine keys and values the eye's commit step writes.
- **What the integration changes here:**
  - `recipe()` gains the eye's keys. AP1-P removed `fixation.chooser`, `heads.gaze_forecast` and loss group G5 for
    the uniform looks.
  - `check_recipe` declares the eye's keys as the second change.
  - **The hook.** `TR.p1` already has a look-chooser slot (`saccade/train.py:414-525`): the controller's `prepare`
    (looks for the chunk), `learn`, `refresh`, `state` (in checkpoints, so restarts resume it) and `close`. P1.5's
    chooser used it. Codex's eye currently plugs into its own pilot trainer instead (`20261204_eye_adaptation/train.py`,
    `live_looks`, as `20261204_eye_runtime/update_bench.py` does). Either the eye enters `TR.p1` through that slot,
    or `train.py` calls the eye's trainer; that is the integration's first choice.
- **Before launch with the eye:**
  - the smoke test again: 4 updates, then 30 for time and memory;
  - its timing goes into the cost table.

## After the run

**The run ended 12-05 09:48:** 12.8 M frames in 10 h 26 min, no restarts.

- **The world test again, at k = 6:** the open loop, held keys against the game rule, and events. Held keys need
  re-scaling: 16 frames at k = 6 is 96 updates, several junctions.
  - **The port (12-05):** the world test's `diagnose.py` with `WORLD=20261204_ap1_pacman_v2`, readings in `run/diagnose/`.
  - **Horizons:** each of AP1-P's horizons is taken at equal game time (×1/3 in frames). The mid-game start is ≥ 200
    frames, the death lead 13 frames with a 67-frame rollout, and the energizer lead 2 frames with frightened ghosts
    sought in frames 2-13.
  - **Rollout lengths:** the open loop's 64 frames and the held keys' 16 stay in frames.
  - **The held keys** are read at 30 game updates (v2 frame 5; AP1-P frame 15, re-read from its own rollouts) and
    at frame 16.
  - **The game rule's speed and direction** come from the last frame (6 updates; AP1-P: 2 frames, 4 updates). The
    rule steps twice per game update, and its floor is re-measured on v2's real stretches at both horizons.
  - **The readers** are fitted on TRAIN games up to AP1-P's 73,707 frames (88 games), and at most 152 open starts are
    taken (AP1-P's count).
  - **At k = 2 the code gives AP1-P's readings back:** its held keys at frame 16 exactly, and the rule's floor at
    6.5 px. Distances now wrap through the tunnel, so two open-loop medians moved: 47 → 45 and 72 → 70.5 px.
- **The display renderer** fitted on the frozen world (decoder.py's procedure). Its form is open; width alone is not
  enough (the world test, section 5).

## Launch (12-04 23:22, the user's go; /tmp's 13 GB of tool leftovers cleared first, with the user's leave)

```bash
systemd-run --user --unit=saccade-ap1p-v2 --same-dir -p MemoryMax=20G -p Restart=on-failure -p RestartSec=120 \
  -p StartLimitBurst=5 -p StartLimitIntervalSec=12h bash artifacts/experiments/20261204_ap1_pacman_v2/run.sh
```
