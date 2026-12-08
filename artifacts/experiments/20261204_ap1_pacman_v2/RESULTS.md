# AP1-P v2: readings (12-05)

**What changed against AP1-P:** the corpus only (PLAN.md). It plays at 6 game updates per frame against 2, and its
players press the next turn early. Looks stay uniform (the user's option A).

**The run:** ended 12-05 09:48. 12.8 M frames in 10 h 26 min, no restarts (`run/world/`).
- Speed: 2.85 s per update in the 64-step phase and 11.8 s in the 256-step phase, as AP1-P. Peak memory 2.34 GiB.
- Monitor G1 went 0.0086 → 0.00192, flat over the last three checkpoints (0.00196 / 0.00193 / 0.00192). AP1-P went
  0.0095 → 0.00148 and was still falling 1.7% in its last tenth.
- The two G1 values are not comparable: each is measured on its own corpus's monitor games. Per frame, v2's Pac-Man moves
  2.6× further, and 2.8× as many frames carry a reward.

## The world test at k = 6 (`20261204_ap1p_world_test/diagnose.py`, `WORLD=20261204_ap1_pacman_v2`; `run/diagnose/`)

**The method:** token-level readings, as in the world test's section 4, made with the same code for both worlds. AP1-P's
readings are re-read from its own rollouts (the world test's `run/diagnose/report.json`).
- Every horizon is compared at equal game time: v2 frame n against AP1-P frame 3n.
- At k = 2 the code gives AP1-P's earlier readings back.
- DEV games only; 152 open-loop starts per world.

**The readers on real DEV tokens:**
- **Pac-Man's position:** median error 0.62 px, 97% within 4 px (AP1-P: 0.75 px, 96%).
- **"Ghosts frightened":** 99.5% accurate.

### 1. Open loop under the recorded keys

Each cell is the share of starts with the dream's Pac-Man within 8 px of the real one, a lost Pac-Man counted as a
miss. The two game-rule rows are the remake's Player.steer from the same start: once with the recorded keys, and once
with none (dead reckoning). Sampler K = 4.

| Game updates (AP1-P frame / v2 frame) | 30 (15 / 5) | 48 (24 / 8) | 60 (30 / 10) | 96 (48 / 16) | 126 (63 / 21) |
|---|---|---|---|---|---|
| AP1-P dream | 27% | 13% | 9% | 3% | 4% |
| AP1-P game rule, no key | 25% | 18% | 11% | 3% | 2% |
| AP1-P game rule, recorded keys | 70% | 62% | 59% | 52% | 47% |
| v2 dream | 56% | 43% | 39% | 20% | 16% |
| v2 game rule, no key | 40% | 20% | 19% | 8% | 7% |
| v2 game rule, recorded keys | 67% | 52% | 48% | 33% | 39% |

- **AP1-P's dream does no better than dead reckoning:** 27% against 25% at 30 updates, 9% against 11% at 60.
- **v2's dream recovers part of what the keys add over dead reckoning:** 59% of it at 30 updates, 72% at 48, 71% at 60,
  50% at 96, 29% at 126.
- **v2's real paths are a little easier,** since dead reckoning rises from 25% to 40% at 30 updates. The rows above
  already account for that.
- **Medians agree:** over frames where the reader finds Pac-Man, the dream misses by 10.6 px at 60 updates (AP1-P:
  39.6).
- **Direction:** the direction cosine of the dream's displacement is 1.0 / 1.0 / 0.99 at 18 / 30 / 66 updates. AP1-P's
  is 0.98 / 0.80 / 0.57 at 16 / 32 / 64.
- **Sampler steps don't matter:** K = 1 and 8 read as K = 4, as in AP1-P.
- **Pac-Man found by the reader:** about 80% at 96–126 updates, against 84–89% in AP1-P. v2's dream loses him somewhat
  more often per unit of game time. More deaths per frame is a candidate; it is not separated.
- **One step in his cell:** the dream's token error is 0.95 against a real change of 2.42 (AP1-P: 0.81 against 0.95).

### 2. Held keys (counterfactual: each key held from the same state, 2 samples)

| | AP1-P, 30 updates (frame 15) | v2, 30 updates (frame 5) | v2, frame 16 (96 updates) |
|---|---|---|---|
| The game rule on real one-key stretches: its own error (median) | 6.5 px | 4.0 px | 11.5 px |
| Dream endpoint from the game rule's (median) | 24.6 px | 15.1 px | 31.4 px |
| Within 8 px of the game rule's endpoint | 15% | 37% | 27% |
| Same key and state, the two samples apart (median) | 15.6 px | 8.7 px | 35.9 px |

**Where the key moves the rule's endpoint more than 16 px from no key's** (the turns: 234 / 264 / 306 samples):

| | AP1-P, 30 updates | v2, 30 updates | v2, frame 16 |
|---|---|---|---|
| Dream nearer the keyed endpoint than the no-key one | 50% | 51% | 71% |
| Control: the same start's no-key samples, judged alike | 32% | 22% | 30% |
| Dream within 8 px of the keyed endpoint | 13% | 28% | 20% |

- **v2 responds to the key more than AP1-P:**
  - about 30 points above its control at 30 updates, against AP1-P's 18;
  - within 8 px of where the key should put him twice as often.
- **In absolute terms the response is still weak:**
  - at 30 updates, 72% of turns end more than 8 px from where the key sends him;
  - the rule itself is within 8 px 80% of the time.
- **The variance-based key share** (0.23 / 0.19 / 0.29, from 29 / 39 / 17 complete starts) is dominated by a few
  wild samples. At 30 updates, the median pair of v2's samples is 8.7 px apart while the sampling RMS is 44 px.
  The medians and shares above read more reliably.

### 3. Events (recorded keys, starts before real events, against controls)

| | AP1-P | v2 |
|---|---|---|
| "READY!" returns after a real death (window: 200 frames AP1-P, 67 frames v2) | 10% (control 3%) | 15% (control 2%) |
| Its onset when it does, against real | 154 vs 160 frames | 61 vs 53 frames |
| Ghosts frightened soon after a real energizer (AP1-P frames 6–40, v2 frames 2–13) | 53% (control 28%; real 99%) | 66% (control 27%; real 100%) |

## Competing explanations, not separated here

- **The corpus's two changes act together:** the frame skip (k = 6) and the players pressing early.
  - At equal game time, v2's dream takes a third as many self-fed steps (5 against 15 at 30 updates), and fewer steps
    accumulate less error.
  - The key's information per transition rose only 25% (corpus v2 PLAN.md).
  - Which change carries the gain is unknown.
- **The open loop mixes the key with the history:** the belief can infer where a player is heading. The held keys
  isolate the key, and its effect grew less than the open loop's.
- **The rule's ceiling is looser for v2 at long horizons:** on real one-key stretches it misses by 11.5 px at 96
  updates, against 4.0 px at 30. So the "recorded keys" row understates what a perfect world would reach there.
- **v2's open-loop starts are calmer:** they need 64 frames (384 updates) of uninterrupted play, against AP1-P's 128
  updates.
- **One seed per world.** Differences within about 0.1 are unresolved, e.g. 50% against 51% nearer the keyed endpoint.

**For the demo** (K = 4 at 9.2 frames per second plays v2 at 0.92× arcade speed): 30 updates is 0.5 s and 96 updates
1.6 s. These are readings only. The verdict is for discussion.

**Not run:** dream.py's pixel arms. The display can't draw the sprites (world test, section 1); a renderer fitted on
this frozen world comes first.
