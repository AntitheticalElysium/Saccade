# Results: learned retrieval among views of one place (AP1 world 1, ckpt_10, 12-17)

The plan and the mechanism are in [PLAN.md](PLAN.md); the patch in `readscore.py`. In short: every earlier view of a
place that passes the location null is a candidate, the cell reads their blend, and the weights come from
a · match + b · log(frames since that view), both trained by the world's own G1. No extra target.

## 1. What the world's loss learns (`fit.py`, `run/fit.jsonl`)

Checkpoint 10's training stream continued for 400 updates, every world weight frozen, Adam at 0.05 on (a, b) only.

- G1's gradient at (0, 0) already pointed to newer views (log age +6.7e-6, match −1.0e-8; `run/parity.json`).
- Converged by about update 150: a = +0.84, b = −1.68 (last 100 updates: +0.82 ± 0.05, −1.67 ± 0.09).
- **Graded, not newest:** a view's weight falls as about age^−1.7. A view twice as old weighs about a third; one ten
  times older, about 1/48.

## 2. The world's own loss on the fitting stream (`fit.py heldout`, `run/heldout.json`; not held out, see the correction)

80 microbatches continuing the stream from checkpoint 10, the same noise per read, relative G1 change, 95% bootstrap:

| Read | Against canonical |
|---|---|
| Even blend (0, 0) | −1.08% [−1.40, −0.79] |
| Learned (+0.84, −1.68) | **−1.61% [−1.97, −1.27]** |
| Learned against the even blend | −0.54% [−0.67, −0.43] |

Blending several views of an unchanged place already lowers the error; the learned weighting by age adds to that.

**Correction (12-17, Codex):** these chunks are not held out. `heldout` reloads checkpoint 10's TRAIN stream, as `fit`
does, so it re-reads the first 80 of the 400 chunks the coefficients were fitted on, with new noise. Treat the table
as an in-sample optimisation diagnostic (two parameters, so it can't overfit much, but it isn't independent). The
independent measurement is Codex's replay of all 1,009 DEV games from reset on their recorded eye tapes
(`20261217_active_recollection/independent_g1.json`, 305,907 frames): learned −1.196% [−1.343, −1.051] against the
original read, even blend −0.770%, newest eligible view −0.774%; dropping the match coefficient changes it by about
six parts per million.

## 3. Full S1 against world 1's (`s1_learned.py`, `run/s1/results.json`)

Same checkpoint, eye, seeds and panels as `artifacts/saccade_ap1/p1_world1/s1/results.json`; only the read differs.
Terrain drawn correctly (the S1 reader on the generated frame), with the learned run's 95% interval (per arm):

| Panel | Cells | World 1 | Learned |
|---|---|---|---|
| Archived after a witnessed change (Codex's 310) | 310 | 67.1% | **82.6%** [77.6, 87.3] |
| Archived (out of view > 8 frames) | 4,639 | 94.5% | **96.4%** [95.7, 97.0] |
| Archived, gap > 256 | 488 | 92.2% | 95.3% [93.2, 97.3] |
| Changed since last seen | 449 | 95.1% | 96.0% [94.0, 97.8] |
| Recent (gap 1–8) | 238,310 | 98.22% | 98.24% |
| Never seen | 5,020 | 70.1% | 70.2% |
| All clear cells | 247,969 | 97.58% | 97.64% |

- Changed returns: the store's error against the sensed control fell from 0.119 to 0.053.
- Every other S1 reading is unchanged or moves by less than 0.3% relative, except two small ones: turning while
  blocked 1.24% -> 1.31% of moves, arrows drawn +2.7% relative. Perception, belief probes and glimpse panels don't
  read the store and are unchanged.
- **Cost:** the replay took 3,009 s against 3,317 s for world 1's S1, which ran before 3434edcd's 18–33% faster
  route. Against a run after it, the same stretches take 15–22% longer (181 s / 148 s; 323 s / 281 s).

## 4. Dream panel (`dream.py`, `run/dream.json`)

Codex's 192 full-life starts (the learned run's rebuilt from reset with the learned read), 15 steps following the
recorded displacement, the same seeds and published eye, so only the read differs. Terrain of the dreamed view
against the recorded one; paired by game, 95% bootstrap:

| Cells | Count | Canonical | Learned | Change |
|---|---|---|---|---|
| Archived after a witnessed change | 215 (62 games) | 71.6% | 89.3% | **+17.7 points [+10.4, +24.1]** |
| Archived | 3,364 | 95.0% | 96.4% | +1.4 [+0.7, +2.1] |
| Recent | 165,740 | 93.2% | 93.2% | +0.08 [−0.06, +0.19] |
| Never seen | 3,640 | 57.1% | 57.0% | −0.08 [−0.34, +0.14] |
| Changed since last seen | 239 | 93.3% | 91.6% | −1.7 [−5.4, 0.0] |

- Dreamed views also enter the store, so the newest view of a place can be one the dream drew. That did not hurt the
  changed places, which gained most.
- The one borderline reading, cells changed since last seen, did not repeat in S1 (+0.9 points on 449 cells).

## Readings, for the decision with the user

- The world's own loss, with no extra supervision, learns a graded preference for recent views of the same place.
- It fixes most of the stale changed places in one-step generation (67% -> 83%) and in dreams (72% -> 89%), raises
  every archived place, and leaves recent and unseen places unchanged.
- It costs about a fifth more replay time.
- Not tested: whether the preference transfers when recent views are less reliable (occlusion, darkness at scale);
  with only two inputs it cannot learn to discount a dark view. A rover may need the view's lighting or confidence as
  a third input.

## Where the remaining errors on witnessed changes come from (12-17, exploratory)

- `stale_mass.py` (Claude): for S1's 310 witnessed-change returns, the weight the learned read puts on pre-change
  evidence, approximated with the fitted age term, equal write strengths within a pose and every earlier pose with the
  cell in view. Poses that only saw the old terrain carry 0.17 on average; old frames averaged into poses that also
  saw the new terrain 0.11 (the stores are least squares keyed by pose with no forgetting). The read is wrong on 12%
  of cells below 0.2 total stale weight, 14% at 0.2-0.5, 38% at 0.5 or more. A proxy, not a causal share.
- `run/witnessed_returns.csv` (Codex, reproduced by Claude): against the same S1 draw with the current read replaced
  by the empty store's prior, 122 cells are right either way, the read rescues 134, harms 4, and 50 are wrong either
  way. Of the 54 errors, 29 redraw the previous terrain (19 of them also without the read), 3 an older terrain, 22 a
  terrain never seen clear there. Most remaining errors are failures to rescue, not the read misleading the world.

