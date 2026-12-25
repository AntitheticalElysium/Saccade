# Results: the eye's two training changes, and the release rule replayed (12-16)

Readings only. Whether either change enters the next AP1 run is decided with the user. Raw numbers: `evaluate.json`,
logs in `run/`. Both arms ran checkpoint 6 to 7 cleanly (slow 16:50–18:21, refresh 18:21–20:02); the eye's tests
passed on the GPU (5/5).

## 1. The canonical release, replayed at checkpoints 2–10

`saccade/predictive_eye.release` (served head tested too, committed `33054f64`) run on each checkpoint, with checkpoint
k−1's published head as the served one.

- **Parity:** every candidate-against-uniform mean and lower bound equals the logged one exactly (difference 0.0, all
  nine checkpoints, all five guards).
- **Decisions:**

| Checkpoint | Candidate | Served before | Logged | New rule | Deciding cohort (candidate − served) |
|---|---|---|---|---|---|
| 2 | v1021 | none | served | served | — |
| 3 | v1646 | v1021 | refused | worse than the served head | visual −0.0074 [−0.0100, −0.0051] |
| 4 | v2271 | v1021 | **served** | **worse than the served head** | visual −0.0021 [−0.0040, −0.00029] |
| 5 | v2896 | v2271 | served | served | — |
| 6 | v3521 | v2896 | served | served | — |
| 7 | v4146 | v3521 | refused | worse than the served head | visual −0.0023 [−0.0038, −0.0010] |
| 8 | v4771 | v3521 | refused | worse than the served head | visual −0.0037 [−0.0048, −0.0026] |
| 9 | v5396 | v3521 | refused | worse than the served head | visual −0.0013 [−0.0022, −0.0004] |
| 10 | v6021 | v3521 | refused | worse than the served head | termination −0.038 [−0.057, −0.019] |

Brackets are the one-sided 95% lower and upper bounds (5% and 95% quantiles).

- One decision changes: v2271, by 0.00009 past the visual margin, while it was better than v1021 on termination
  (+0.067 [+0.042, +0.093]) and changed reward (+0.017 [+0.004, +0.031]). The rule asks for non-inferiority on every
  guard, so outcome gains do not offset a visual loss.
- Checkpoints 5–10 compare with the head actually served; under the new rule v1021 would have stayed served at 4, so
  those rows are not the new rule's own history.
- The served head was never credibly worse than uniform; none would have been withdrawn. On the final world v3521's
  visual gain is +0.0001 [−0.0010, +0.0011] (itself inconclusive), its termination gain +0.61 [+0.53, +0.69].
- The candidate's visual gain against uniform falls after checkpoint 2: +0.069 at 2, then −0.0026 to +0.0028, negative
  at 3 and 7–9 (checkpoint 8 credibly: −0.0026 [−0.0038, −0.0014]). The outcome gains do not fall: termination +0.53
  to +0.78 at checkpoints 3 and 5–10 (+0.20 at 4).
- Termination at checkpoint 10 reproduces Codex's monitor comparison (`20261216_ap1_stability/candidate_vs_published.json`:
  −0.03757, lower −0.05699). The −0.081 [−0.151, −0.028] in `20261216_ap1_integration` is his separate DEV panel.

## 2. The arms' checkpoint-7 candidates

All heads scored on the original checkpoint-7 world with the canonical release procedure (same tapes per comparison).

| Candidate | Against uniform: visual | Against v3521: visual | Against v3521: termination | Against v4146: visual | Release status |
|---|---|---|---|---|---|
| v4146 (original) | −0.0008 [−0.0022, +0.0005] | −0.0023 [−0.0038, −0.0010] | +0.006 [−0.007, +0.021] | — | worse than the served head |
| slow | +0.0008 [−0.0003, +0.0019] | −0.0007 [−0.0014, +0.0001] | +0.004 [−0.004, +0.014] | +0.0016 [+0.0004, +0.0030] | inconclusive |
| refresh | +0.0006 [−0.0006, +0.0017] | −0.0009 [−0.0019, +0.0001] | +0.015 [−0.0002, +0.031] | +0.0014 [+0.0002, +0.0028] | inconclusive |

- Every candidate passes the four outcome guards against uniform (termination +0.59 to +0.60, changed reward +0.18).
- Neither arm passes the visual guard against uniform (lower bounds −0.0003 and −0.0006 against −0.0002); neither is
  credibly worse than v3521 at these six draws. Neither would have been served at checkpoint 7.
- **Resolved at 24 draws (Codex, 12-16, `20261216_prospective_choice/eye_results.json`): both arms are credibly worse
  than v3521.** Codex reproduced these six draws to 5e-7 and added 18 predeclared fresh ones (same seeding formula):
  visual against v3521, slow −0.0016 [−0.0022, −0.0010], refresh −0.0013 [−0.0020, −0.0006]; against uniform −0.0006
  and −0.0002, both short. Checked 12-17: the first three reciprocal pairs differ from the other nine by z = 1.97 for
  slow and under 1 for the other contrasts, and slow is worse than v3521 in 11 of 12 pairs; the draws behave as
  exchangeable, so the six-draw readings were the favourable end of the spread. Keep v3521, adopt neither change.
- Both arms are credibly better than v4146 on visual, by similar amounts. Rerun noise is not measured (no control
  rerun, the user's call), so this difference includes it.
- The other paired differences whose bounds exclude zero are small: slow against v3521, continued +0.0002
  [+0.0001, +0.0004] and ending visual +0.0025 [+0.0002, +0.0056]; refresh against v4146, continued −0.0003
  [−0.0005, −0.0001].

## 3. The fixed panel (1,024 DEV moments, uniform look history, original checkpoint-7 world)

| | Drift per 25 versions | Total variation from v3521 | From v4146 | Zombie coverage |
|---|---|---|---|---|
| uniform | — | — | — | 15.8% |
| v3521 | — | 0 | 0.753 | 75.3% |
| v4146 (original) | not available | 0.753 | 0 | 77.9% |
| slow | 0.112 (last half 0.113) | 0.458 | 0.592 | 81.7% |
| refresh | 0.261 (last half 0.255) | 0.621 | 0.640 | 86.8% |

Zombie coverage: the look probability on windows showing a zombie, over the 349 moments with one.

- Slow moves least from v3521 over the interval, as a quarter learning rate must; refresh moves less than the original.
  Across the three, distance from v3521 and visual loss against it go together (0.46, 0.62, 0.75 with −0.0007,
  −0.0009, −0.0023), three points.
- Zombie coverage rises in both arms; refresh is highest.

## 4. Teaching loss over the interval (`predictive_gaze.jsonl`)

The logged fit loss mixes the fresh and anchor halves. Slow and the original share the anchor and are comparable:
mean 19.50 against 19.22, last quarter 16.12 against 16.60. Refresh's anchor carries 9.2x (outcome) and 4.1x
(visual) the original credit spread under the kept normalization, so its loss (45.3) is not comparable.

## Limits

- One interval, one seed per arm, no rerun control.
- The visual guard is underpowered at its margin (Codex: SE about 0.00065, mostly within-game sampling).
- The refreshed bank is Codex's reconstruction of the 608 sites (`20261216_ap1_stability/run/dense6_*`).
