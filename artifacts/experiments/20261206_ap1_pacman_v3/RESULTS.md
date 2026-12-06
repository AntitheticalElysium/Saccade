# AP1-P v3: readings (12-06, for review; no verdict)

**The run:** 00:26–11:23, 12.8 M frames, no restarts (`run/world/`).
- **Monitor G1:** 0.00219 at the end, still falling about 1.8% per tenth of the run (0.00227, 0.00223, 0.00219).
  v2's was 0.00192 and flat.
- **The two monitors are not comparable:**
  - v3's runs under v3's contract: the history and the denoiser's record are the committed noisy draws.
  - v2's denoiser reads the raw record.
- **Training G1:** 0.0024 against v2's 0.0015. v3's task is harder: the noisy record plus the branch data.

**Position reader:** the world test's tracker, refit on v3's real tokens (`run/diagnose/`, ckpt_10). On real DEV tokens:
median 0.59 px, 96.9% within 4 px (v2: 0.62 px, 97%).

## Steering at ckpt_10 (`steering.py`; GPU; each world read by its own tracker; one seed per root)

**The dream loop:** the demo's `WorldSession`, which carries each checkpoint's contract.
- It now warms in 256-frame pieces (the first full pass ran out of GPU memory on long histories).
- The context passes run only for the frames the cache keeps (the last 8, as the world test's warm).
- **Checked against the old contiguous warm-up, 300 frames:**
  - raw record and initial tokens equal;
  - Mamba states differ at the kernel's chunking-noise level: belief output about 1.4% relative. Contiguous, 256-frame
    and 32-frame chunks all differ from 64-frame chunks by 1.2–1.6%.

### Codex's sealed right-angle panel (96 DEV roots; `20261205_pacman_v3_data.score`)

Positions are in `run/sealed_{v2,v3}_ckpt_10.npz`.
- The late arm's first key is the straight arm's, so their first frames are identical (same seed).
- Release presses no key. The engine moves it like straight (Codex: within 4 px).

| First frame (of 96) | v2 turn | v3 turn | v2 straight | v3 straight |
|---|---|---|---|---|
| Right direction | **49** | 31 | **63** | 60 |
| The other arm's direction | 13 | 29 | 12 | 10 |
| Stopped | 9 | 14 | 5 | 11 |
| Off-axis | 22 | 16 | 11 | 14 |
| Pac-Man not found | 3 | 6 | 5 | 1 |
| First-step speed against the engine | 0.81 | 0.63 | 0.74 | 0.63 |

- **Both arms right at the same root:** v2 32 / 96, v3 10 / 96.

**Within 8 px of the engine** (of 96):

| Frame | 1 | 5 | 10 | 16 |
|---|---|---|---|---|
| v2 turn / straight / release / late | 77 / 76 / 71 / 76 | 37 / 51 / 14 / 16 | 22 / 33 / 11 / 11 | 19 / 29 / 8 / 7 |
| v3 turn / straight / release / late | 77 / 82 / 79 / 82 | 35 / 52 / 38 / 39 | 25 / 44 / 30 / 27 | 20 / 35 / 19 / 28 |

**The readings:**
- **At the decision frame, v3 turns less than v2:** 31 against 49. It goes the straight way more (29 against 13), and
  its first step is slower (0.63 against 0.81 of the engine's).
- **Over 5–16 frames, v3 stays nearer the engine on straight, release and late.**
  - At frame 10: 44 / 30 / 27 against 33 / 11 / 11.
  - At frame 16 the late arm (straight first, then the turn) is within 8 px 28 times against 7. So v3 makes the later
    turn of that arm more often than v2.
- **The turn arm is about even after frame 5:** 25 / 20 against 22 / 19.
- **One seed:** differences of a few roots are unresolved.

**Competing explanations, not separated:**
- **The history contract:** a noisier record weakens the momentum and position evidence the first step reads. That
  fits the slower first step.
- **The branch data:** each junction's five continuations share a prefix. Three of them (straight, release, late)
  continue at the decision frame, against two that turn there (turn, early). The mix may tilt the first step toward
  continuing.
- **The two changes are bundled,** so no reading here assigns an effect to either one.

**Pending:**
- the junction test (key against no key) and the held-key reversal panel, both worlds;
- open-loop drift and events through the world test's dream loop (`diagnose.py`, ported to v3's contract, not yet run);
- ckpt_05 of both worlds, for the trend.
