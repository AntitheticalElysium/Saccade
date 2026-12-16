# The eye's two training changes, tested in a real fine-tune of AP1 world 1

The user (12-16) asked whether the two eye changes from Codex's audit (`20261216_ap1_stability/EYE.md`) can be tested
here before the next AP1 run. Codex's pilots ran on frozen world snapshots, with a compressed teaching replay of 640
updates per arm. This arm runs the real training instead:
- the world keeps learning;
- the real teaching packets are scored by the evolving world, about 625 eye updates per interval;
- the optimizer moments come from checkpoint 6.

## Arms

All arms start from checkpoint 6 (60%, v3521 just released) and run one interval to checkpoint 7.

| Arm | Change |
|---|---|
| control | the original run's checkpoint-7 candidate v4146 (no rerun, the user 12-16) |
| slow | eye learning rate after its first release a quarter: 2e-4 to 5e-5 |
| refresh | the 608-site rehearsal anchor re-scored by the checkpoint-6 world (features and labels, all 49 windows); normalization kept |

During 6 to 7 every arm serves v3521 and the candidate never acts. The world's data are therefore the same in all arms;
only the candidate's training differs.

**Resume is not bitwise deterministic** (`run/determinism.log`).
- After 25 updates the data are identical but G1 differs by 0.13% and the eye's packet losses differ more.

**The control is the original run's checkpoint 7 (v4146), the user's call (12-16): "don't bother with control".**
- The control rerun was stopped after about 50 updates.
- Rerun noise is therefore not measured. An arm's difference from v4146 includes it.
- The within-interval drift of the control is unavailable; only its endpoint is.

## Readings (evaluate.py)

All heads are scored on one common world, the original checkpoint 7. The heads are:
- v3521 (the incumbent);
- the original candidate v4146;
- the three arms' final candidates.

1. **Release readings against uniform:** the five guards and the logged ending visual, with the canonical release
   procedure (incumbent and challenger on the same world).
2. **Paired differences:** each candidate against the incumbent, and each arm against the control.
3. **Drift:**
   - mean total variation between consecutive 25-version snapshots on a fixed panel of look features (1,024 DEV
     moments, one world);
   - total variation from v3521 to each final candidate.
4. **Zombie coverage** of each final candidate on the same panel.
5. **Fresh-site teaching loss** over the interval (`predictive_gaze.jsonl`), against the control.

## What each outcome rules out

- **slow:**
  - Lower drift with non-inferior gains (against the incumbent and the control) supports including it.
  - Lower drift with lower gains is an inert eye (Codex's warning: a frozen eye is also stable); that rules it out.
- **refresh:**
  - Better termination or non-zero-reward gains than the control, with visual not worse, supports a canonical refresh
    (with its cost measured).
  - No difference beyond rerun noise leaves it for the next AP1 run, or drops it.
- **Either:** if the arm's difference from the control is within original-against-control, this test cannot tell, and
  the change waits for a from-scratch run.

## Limits

- One interval, one seed per arm.
- The visual guard is underpowered (Codex: SE about 0.00065 against a 0.0002 margin).
- The refreshed bank is Codex's reconstruction of the 608 sites, not the canonical credit pipeline re-run in
  training.
