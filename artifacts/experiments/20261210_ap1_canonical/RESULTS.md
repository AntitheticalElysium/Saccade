# AP1 made canonical: checks before review (12-10)

The user asked for AP1 in `saccade/`. Design: AGENT.md decision 3 item 7. This folder checks the two new things that
can't be checked by unit tests: the release test on a trained world, and the whole trainer from initialisation.

## The release test on a trained world (`qualify_check.py`)

- **World:** the frozen Craftax P1.5 past-glimpse world.
- **Heads:**
  - its 5,000-update look head (v1213);
  - a null: an untrained head, which samples uniformly, against the independent uniform tape.
- **Panel:** 397 monitor episodes → 362 interior and 358 ending windows.
- **Readings:** candidate minus uniform, with one-sided 95% episode-clustered lower bounds.
- **Guards:** −0.01005 for outcomes, −0.0002 for visual.

| Cohort | v1213, 2 draws | null, 2 draws | v1213, 6 draws | null, 6 draws | null, 6 fresh draws |
|---|---|---|---|---|---|
| Visual (per RGB value) | +0.0028 (+0.0008) | +0.0011 (−0.0004) | +0.0026 (+0.0013) | −0.0002 (−0.0011) | +0.0008 (−0.0001) |
| Ordinary reward | −0.0003 (−0.0022) | 0.0000 (−0.0017) | −0.0006 (−0.0019) | −0.0001 (−0.0010) | +0.0003 (−0.0007) |
| Changed reward | +0.0008 (−0.0094) | −0.0089 (**−0.0177**) | +0.0101 (+0.0016) | −0.0059 (**−0.0116**) | +0.0046 (−0.0006) |
| Continued play | −0.0001 (−0.0003) | 0.0000 (−0.0002) | −0.0003 (−0.0005) | −0.0001 (−0.0002) | 0.0000 (−0.0001) |
| Termination | +0.0322 (+0.0096) | +0.0073 (**−0.0115**) | +0.0292 (+0.0125) | +0.0005 (−0.0082) | +0.0015 (−0.0059) |
| Seconds | 68 | 55 | 173 | 166 | — |

Means, with the lower bound in brackets. The 6-draw runs reuse the first two draws' seeds; "fresh" is release seed
1211.

- **The trained eye** helps visual prediction, changed reward and termination at 100%, and harms nothing beyond the
  guards. Codex's DEV panel had the same direction.
- **At two draws, the changed-reward and termination guards had about the precision of their own margin.** The null
  failed both; the trained eye cleared changed reward by 0.0007.
- **Six draws** (the canonical setting) pass the trained eye on every cohort with room. The null's −0.0059 on changed
  reward flipped to +0.0046 on fresh draws, so it was chance.
- **A neutral eye still passes termination only about half the time at six draws.** Release needs demonstrated
  non-harm on deaths.
- **Cost:** about 170 s per release, about 28 min over a run's ten.

[Readings](run/qualify_check.json) · [two draws](run/qualify_check_draws2.json) · [fresh null](run/qualify_null_seed1211.json)

## The trainer from initialisation (`smoke.py`)

`saccade.train.p1` on the canonical recipe, with the schedule shrunk:

- 98,304 frames: 48 updates at 16 × 64, then 12 at 16 × 256;
- four checkpoints, each with a release;
- teaching from update 1, bootstrap at 64 sites;
- release guards forced open, one draw;
- the monitor reads 200 windows.

Two runs: one process (`full`), and the same split by a stop at update 30 and a new process (`split`).

**Every mechanism ran:**
- **Teaching in shadow continued after the bootstrap.** Labels went 16 → 64 (bootstrap fit, all 49 windows in its
  anchor) → 80 → 384 before the first release.
- **Releases** at all four checkpoints. Each served the current candidate (versions 21, 45, 51, 57); the first
  switched acquisition from uniform to 0.8.
- **Served looks are the eye's:** the most-chosen window took 7.8% of looks, against 2.2% in shadow.
- **The chunk switch passed,** and the split resumed at update 24 from its checkpoint.
- **Speed:**
  - 2.06 s per 64-step update. This smoke teaches every update; production teaches every fourth.
  - 7.7 s per 256-step update.
  - One release draw: 28 s.

  The 12-10 benchmark: 2.02 / 7.97 s.

**Resume restores the state exactly; the trainer isn't bitwise reproducible across executions.**
- After the resume, updates 25-27 match the uninterrupted run bit for bit (losses and gradient norms).
- From update 28 the gradient norm differs by about 4e-6 relative. The split run's first segment never resumed, and
  it already differs from the full run at update 28. (Corrected 12-15 after Codex's review: this file first said
  25-29 matched and the split began at 30; I had checked updates 25-27 and 30 only.)
- A deterministic-algorithms scan of the training update names two sources only: the backward passes of PyTorch's
  FlashAttention and memory-efficient SDPA. Nothing from `saccade/fused.py` or the place memory.
- The native trainer uses the same SDPA backward. Codex's native-vs-native repeats differed by 0.049% in gradients.
- Bitwise runs would need deterministic SDPA backward (`torch.use_deterministic_algorithms`); its cost is unmeasured.

[Comparison](run/smoke_compare.json) · [full run](run/smoke_full/) · [split run](run/smoke_split/)

## After Codex's review (12-15)

Codex's review (`20261211_ap1_review/RESULTS.md`) found four faults, now fixed in `saccade/`:
- **Restarting before the first checkpoint failed.** A fresh run now writes its recovery point before the first
  gaze-trace row. Test: `test_restart_before_the_first_checkpoint_resumes`.
- **Unpinned inputs.** The place memory's location checkpoint and sensor tables now enter the run's provenance.
- **The visual guard pooled terminal frames.** It now reads interior windows only; ending windows are logged as
  ending_visual, with the panel census.
- **The estimator.** It now uses reciprocal pairs: three pairs of tapes, each scored in both assignments.

The same trained world, reciprocal pairs (`run/qualify_check.json`):

| Cohort | v1213 | null |
|---|---|---|
| Visual, interior windows | +0.00564 (+0.00429) | 0 (0) |
| Ending visual, logged | −0.00162 (−0.00467) | 0 (0) |
| Ordinary reward | −0.00028 (−0.00163) | 0 (0) |
| Changed reward | +0.01191 (+0.00321) | 0 (0) |
| Continued play | −0.00016 (−0.00033) | 0 (0) |
| Termination | +0.03012 (+0.01456) | 0 (0) |
| Seconds | 207 | 199 |

These are Codex's numbers to the fifth decimal. The null cancels exactly. Census: 397 episodes, 28 too short, 735
roots, 720 kept. The six independent draws above are kept in `run/qualify_check_independent6.json`.
