# AP1-P's world under long rollouts: is it good enough for the demo? (12-04)

**The question (the user, 12-04):** test the Pac-Man world (AP1-P, `20261203_ap1_pacman/run/world/ckpt_10.pt`, 12.8 M
frames) for the demo: a person plays inside its imagination for about a minute. Dissect it on long rollouts.

**The answer, in readings:**
- **It is not demo-ready.** Two separate failures:
  - **The display can't show the moving sprites or the score**, even when fed the real frames.
  - **The world's Pac-Man doesn't follow the keys.** Under identical keys it leaves the true path within about half a
    second, eats a third as much, rarely dies and never clears a level.
- **What holds:** the maze and pellets stay stable for all 2,048 frames (68 s of game time). The world keeps the
  sprites' positions in its tokens to about 1 px, and Pac-Man persists in the dream.

## Setup

**The dream loop:** `dream.py`, the 12-02 probe's loop.
- The sampler at K = 4 with a uniform look drawn between its stages, as AP1-P trained.
- The context commit, the record, the outcome (reward and termination sampled) and the belief.
- The display: TSP's mean on all 81 cells, plus the fovea reconstruction over the look's window.

**The context:** the denoiser's context is the last 16 real frames; the belief and the record cover the whole real past.
All games are DEV (held out).

**The arms** (2,048 frames each):

| Arm | Start | Games | Keys |
|---|---|---|---|
| `open_start` | The game's first 16 frames (the intro, as the demo starts) | 29 | Recorded |
| `open_mid` | A play frame at least 600 frames in | 16 | Recorded |
| `replay` | `open_start`'s games, real frames decoded the same way (teacher-forced: the decoder's floor) | 29 | — |

## The judge (`judge.py`), checked on real frames before use

It reads the game's own rules off the pixels, with geometry and colours from the remake's source (`maps.js`,
`Player.js`, `actors.js`).

On real DEV frames, against the logged truth:
- **Score reading:** 99.3–100%.
- **Lives icons:** 100%.
- **"READY!":** 100% on ready frames, 0% in play.
- **Dots eaten:** exactly the logged count (131 / 131, 191 / 191), 0 false reappearances. A dot counts as present only
  with a clean 2 px ring around it: sprite edges pass for the pellet colour, and energizer disks bleed into
  neighbouring tiles.
- **Pac-Man found:** 93–100% of play frames.

**Every dream reading is paired with the same reading on the teacher-forced decode,** the floor set by the decoder alone.

## 1. The display: the pixel heads can't draw moving sprites

**On real tokens** (`replay` against `real_start`; report.json `decoder`):

| Reading | Teacher-forced decode | Real frames |
|---|---|---|
| Pac-Man drawn within 8 px of the truth, inside the eye's window | 20% | — |
| Pac-Man drawn within 8 px of the truth, outside the window | 16% | — |
| Ghosts within 8 px | 22–44% | — |
| Frightened ghosts drawn | 0% | 15–37% of frames show one |
| Score read correctly | 1.4% (a constant made-up "3390") | 99.9% |
| Lives, "READY!", pellet states agreeing with the real frames | 98.6%, 99.98%, 92% | — |
| Maze-wall pixels off | 0.008 | 0.005 |

**The fovea reconstruction blurs moving sprites too** (`window_crops.png`). It draws Pac-Man sharply only as a closed
disk: on "READY!" and on mouth-closed frames.

**The rank test** (`rank.json`, `rank_cells.png`, `sprite_cells_play.png`): mean squared error in [−1, 1] units on
held-out cells.

| Reconstruction | Pac-Man cells | Ghost cells | Other cells |
|---|---|---|---|
| Best 256-dim linear subspace (PCA) | 0.0074 | 0.0174 | 0.0009 |
| Best 1,024-dim linear subspace | 0.0012 | 0.0028 | 0.0002 |
| The trained head's last layer, best possible hidden vector | 0.0244 | 0.0425 | 0.0029 |

- **The trained head can't draw the sprites whatever its input.** Each pixel head ends in a linear layer from 256
  hidden units to the cell's 3,072 pixels, and the trained layer's best output is 3.3× worse than the best 256-dim
  subspace on Pac-Man cells.
- **The width is not the main limit.** The best 256-dim subspace still draws readable sprites, slightly soft.
- **The head's directions went to the static maze,** which dominates a per-pixel loss.

**The position probe** (`probe.json`, `probe.py`): MLP probes fitted on 7 DEV games and read on 3 others. Each cell gives
median error in px / share within 4 px; chance is about 12 px.

| Sprite | Pooled input | Periphery token | Predicted belief | Glimpse token (in window) |
|---|---|---|---|---|
| Pac-Man | 1.6 / 0.81 | 1.6 / 0.85 | 11.4 / 0.10 | 1.2 / 0.93 |
| Blinky | 0.9 / 0.81 | 0.9 / 0.84 | 12.1 / 0.08 | 0.7 / 0.96 |
| Pinky | 0.8 / 0.83 | 0.7 / 0.89 | 10.9 / 0.11 | 0.4 / 0.98 |
| Inky | 1.0 / 0.84 | 0.8 / 0.89 | 9.9 / 0.14 | 0.5 / 0.99 |
| Clyde | 0.5 / 0.90 | 0.5 / 0.92 | 5.6 / 0.33 | 0.2 / 1.00 |

- **The encoder keeps sprite positions to about 1 px:** the 16-dim periphery token matches its 3×3 pooled input, and
  the glimpse token does better.
- **The predicted belief doesn't localize sprites** (near chance). Their positions live in the tokens, carried by the
  denoiser's 4-frame temporal context.
- **The display failure is the pixel heads'.** The tokens hold what a display needs.

## 2. The world's dynamics, read through what decodes reliably

**Static content holds** (`report.json`):
- **Maze walls:** the share of wall pixels off stays flat at 0.008–0.011 over 2,048 frames, against 0.007–0.008 for
  the decoder floor. Nothing drifts.
- **Pellets:** dots coming back number 51–58 per 1,000 frames in the dream, against 42 for the decoder floor. There is
  no clear resurrection beyond the decoder's own flicker.

**Pac-Man persists** (`yellow_mass.json`). A smudge-tolerant yellow mass shows him in 62–70% of frames late in the
dream, against 43–60% for the decoder floor, so he doesn't vanish.

**Pac-Man doesn't follow the keys** (`path_clean.json`, `smudge_path.json`, `timing_mid_path.json`,
`eaten_maps.png`). Readings are taken before the real game's first death, so a reset can't explain a divergence.

| Frames since start | 128 | 256 | 384 | 512 |
|---|---|---|---|---|
| Dots disagreeing with the real game: dream | 17 | 32 | 45 | 61 |
| Dots disagreeing with the real game: decoder floor | 18 | 15 | 12 | 14 |

- **Pac-Man's own position** (the yellow smudge's centre, 4–5 px from the truth on the decode):

  | Start | Median distance from the real Pac-Man |
  |---|---|
  | Game start | 23 px in the first 32 play frames, 59 px in the next 32, then about 85 px |
  | Mid-game (no intro involved) | 14 px within 16 frames, 40 px by 32, 66 px by 64, 100–130 px later |

- **The eaten-dot maps:** the dream's Pac-Man starts on the true path, then stops following it. Almost no dots are eaten
  in the dream alone, so it isn't taking a different path.
- **Eating:** 27 permanent eats per 1,000 frames in the dream (both arms), against 77 for the decoder floor and
  116–127 for real frames.
- **Level clears:** none in the dream, against 3 (game start) and 15 (mid-game) in the real games.

**Game events and clocks:**

| Reading | Dream | Real |
|---|---|---|
| Lives lost (31-frame median-smoothed icons; game start / mid-game) | 4 / 1 | 51 / 26 (decoder floor: 69 down, 21 up) |
| Share of frames on "READY!" after the intro | 0–4% | 8–21% |
| Play start, game-start arm (frame) | 73–189, median 136 | always 105 |
| Game overs sampled by the outcome head (game start / mid-game) | 2 / 10 | 0 |
| Reward sampled per 1,000 frames (game start / mid-game) | 967 / 796 | 1,445 / 1,750 |

- **The dream rarely dies,** so it never re-enters the "READY!" phase that follows a death.
- **The intro's clock isn't kept:** play starts about a second late on median, with a wide spread.
- **The sampled reward** is 45–67% of the real game's.

## 3. Speed for the demo

`fps.json`: batch 1, the full loop with the display copied to the host, on the RTX 3060 Laptop GPU.

| Sampler steps K | Frame (median) | Frames per second | Game speed (the corpus is 30 frames per second) |
|---|---|---|---|
| 4 (trained) | 109 ms | 9.2 | 0.31× |
| 2 | 69 ms | 14.5 | 0.48× |
| 1 | 51 ms | 19.8 | 0.66× |

These match P1.5's on Craftax (12-02): the loop is launch-bound at batch 1, so the 32 px decode costs little.

## 4. Why Pac-Man leaves the path: read at the token level (`diagnose.py`, `run/diagnose/`)

The user, 12-04: run the counterfactual-key test, and bundle anything else that tells us more. Their hypotheses:
resolution, and data that carries little per transition.

**Readers fitted on TRAIN tokens and checked on DEV real tokens** (`readers.json`):

| Reader | On real DEV tokens |
|---|---|
| Pac-Man's position from the 81 periphery tokens | found in 99.4% of frames; median error 0.75 px; 95.6% within 4 px |
| "Ghosts frightened" | 99.5% accurate; recall 96.9%; false alarms 0.08% |

They read the world's state without the pixel heads.

**Open loop under recorded keys** (152 DEV play states; Pac-Man's error against the real one; `report.json`):

| Frames ahead | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| K = 4, median px | 1.7 | 2.0 | 3.4 | 7.9 | 22 | 45 | 70 |
| K = 1 | 1.5 | 2.2 | 3.1 | 8.3 | 22 | 47 | 76 |
| K = 8 | 1.8 | 2.2 | 3.6 | 9.1 | 23 | 42 | 63 |

(12-05: distances now wrap through the tunnel. Only K = 4 at 32 and 64 frames moved, from 47 and 72 px. Section 5's
ckpt_05 / ckpt_10 table predates the wrap, its two columns alike.)

- **Straight motion is right for 8 frames:** the dream's displacement over 8 frames is 0.96–0.97 of the real one,
  with a direction cosine of 0.96–0.98.
- **Then the turns go wrong:** the cosine falls to 0.70–0.80 at 16 frames and 0.57–0.69 at 32.
- **The sampler's step count doesn't matter** (K = 1, 4 and 8 alike), so this isn't sampling precision.
- **Pac-Man persists:** the reader finds him in 84–97% of dreamed frames.

**One step in Pac-Man's cell** (token norm, 148 states):
- The real token change per frame has median 0.95. The dream's one-step error is 0.81, and its own change 0.92.
- In position the one-step error is 1.5–1.8 px against a 2.5 px move, yet it doesn't accumulate on straight runs.
- **So resolution (motion below the dynamics' precision) does not explain the failure.**

**Held keys** (60 states × 5 keys × 2 samples, 16 frames, K = 4; `held_keys_engine_rule.json`). The reference is a
simulator of the game's rule (Player.steer / step): it matches real constant-key stretches to a median 6.5 px.
- **Distance from where the game would put him:** median 26 px (14% within 8 px), similar for every key.
- **The key's effect:** its RMS on the endpoint is 21 px, against 27 px in the game rule. So the dream responds to the
  key, at about the right size.
- **Sampling spread:** the same state and key give endpoints 52 px apart (RMS). The key explains only 14% of the
  endpoint's variance; in the game it explains all of it.

**The dream's Pac-Man is a random process at decision points.** Straight runs are faithful; turns are drawn with
uncertainty rather than set by the key. This is what the data reading predicts: in Pac-Man the key carries 0.32 bits
per transition, against 1.41 in Craftax.

**Events** (real states just before each event, recorded keys; against control states):

| Reading | Dream | Control | Real |
|---|---|---|---|
| "READY!" returns within 200 frames, starting 40 frames before a real death | 10% | 3% | 100% |
| Ghosts frightened within frames 6–40, starting 6 frames before a real energizer | 53% | 28% | 99% (control 32%) |

- **When the dream does die,** its death sequence takes the right time: "READY!" returns at a median 154 frames,
  against 160 real.
- **Caveat on deaths:** the dream's path departs within about 16 frames, so part of the 40-frame lead may be legitimate
  escape. The energizer test (6 frames ahead) is cleaner: the dream produces the frightened state in about 37% of the
  cases the game does.

**Not separated here:** the look's own randomness. Each stream draws its own uniform looks, and the belief reads the
glimpses. A rerun with the same look sequence across samples would isolate the denoiser's randomness.

## 5. Follow-up checks and the decoder-width test (12-04 afternoon)

**The look's randomness** (`run/diagnose/compare.json`). The held keys were rerun with one look sequence shared by a
start's 10 streams:

| Held keys, 16 frames, final checkpoint | Independent looks | Shared looks |
|---|---|---|
| Distance from the game rule's endpoint (median) | 25.9 px | 28.0 px |
| Same key and state, distance apart (median) | 18.7 px | 22.4 px |
| Share of the endpoint the key explains | 14% | 15% |

The turns' randomness is the world's own, not the look's.

**Training trend** (`ckpt_05`, 50% of frames, against `ckpt_10`; readers refitted on `ckpt_05`'s tokens: 0.64 px on real
DEV):

| | ckpt_05 | ckpt_10 |
|---|---|---|
| Open-loop error at 1 / 4 / 8 / 16 / 32 / 64 frames | 2.1 / 4.3 / 9.7 / 28 / 49 / 77 px | 1.7 / 3.4 / 7.9 / 22 / 47 / 72 px |
| Distance from the game rule's endpoint | 31.5 px | 25.9 px |
| Key's effect (RMS) / share of the endpoint | 35 px / 36% | 21 px / 14% |
| The game's key effect (RMS) | 28 px | 27 px |

- ckpt_05 over-reacted to the key (35 px against the game's 28).
- The second half of training improved short horizons by about 20% and long ones by about 7%. The gap to the game (26
  px against the simulator's 6.5 px floor) is much larger than that gain.

**Decoder width** (`decoder.py`, `run/decoder/read.json`, `heads_sheet.png`):
- The setup: AP1-P's frozen world, teacher-forced. Fresh pixel heads (the recipe's TSP MLP and PixelDecoder mean, the
  recipe's mean loss) are fitted on 25 TRAIN games and read by the judge on 8 DEV games.
- The cells give the share of frames with the sprite drawn within 8 px of the truth.

| Head | Pac-Man | Blinky | Pinky | Inky | Clyde | Frightened | Score read | Pixel MSE |
|---|---|---|---|---|---|---|---|---|
| The run's own (256) | 0.16 | 0.21 | 0.31 | 0.24 | 0.33 | 0.00 | 0.005 | 0.0087 |
| 256, refitted alone | 0.16 | 0.21 | 0.32 | 0.24 | 0.39 | 0.00 | 0.05 | 0.0071 |
| 512 | 0.17 | 0.21 | 0.41 | 0.32 | 0.52 | 0.00 | 0.07 | 0.0058 |
| 1024 | 0.29 | 0.22 | 0.64 | 0.37 | 0.65 | 0.00 | 0.10 | 0.0046 |
| 256, decoding 216 px | 0.16 | 0.21 | 0.35 | 0.23 | 0.39 | 0.00 | 0.01 | — |
| 1024, decoding 216 px | 0.31 | 0.22 | 0.70 | 0.37 | 0.66 | 0.01 | 0.10 | — |
| A perfect 216 px frame (the judge's ceiling at 216) | 0.99 | 0.99 | 0.99 | 0.98 | 1.00 | 0.38 | 1.00 | — |

- **Width helps but doesn't solve it.** At 1024 Pac-Man is detected twice as often, the ghosts up to twice, and pixel
  MSE falls 47%.
- **The sprites become right-coloured blobs in the right place,** not sprites. Frightened ghosts and the score stay
  undrawn.
- **The frame size and the head's width are not tied:** decoding 216 px matches 288 px at both widths. (The pellet
  reading fails on resized frames, so it is left out at 216.)
- **What a per-cell head still can't do** from its own cell's 16-dim token, the belief and the cell's position: draw a
  sprite at any sub-cell position and phase, often straddling cells. The tokens hold the position (section 1), but this
  head's mean loss blurs whatever it can't pin down.
- **A display head is fitted in about 40 s on a frozen world.** So the demo's renderer can be built after the world's
  run, outside the canonical recipe.

## Not concluded

- **Why Pac-Man doesn't follow the keys.** Candidates: a weak or wrong response to the key, accumulated position drift
  in the sampled tokens, or a speed mismatch. A one-step counterfactual (the same real context, each of the 5 keys, his
  position read by the token probe) would separate them. Not run: it needs the user's call.
- **A display head that draws sprites.** The tokens hold their positions, so this is a decoder question, not a
  retraining of the world. Its form is a design call.
- **No closed-loop walker arm.** The walker reads Pac-Man's tile off the display, which can't show him.

**Files:**
- `run/*.json` and the figures listed above.
- `run/media/` holds the side-by-side videos.
- The rollouts (`run/*.npy`, about 15 GB each) are not committed.
