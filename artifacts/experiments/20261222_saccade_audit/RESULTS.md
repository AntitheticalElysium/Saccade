# Audit of saccade/ (22 December 2026)

Everything in `saccade/` was read and the suspicious parts run. World 1 is AP1 world 1 (`artifacts/saccade_ap1/p1_world1`), read
with its own code (commit 2f5c69b1).

## Mistakes found and fixed (5b21df03, and this commit)

| What | Effect |
|---|---|
| Eight modules drew their first weights from fixed seeds: the glimpse fusion, the belief's and the denoiser's record reads, both memory readers, the step-size embeddings, the reward forecasts and the movement head | Two world seeds shared those starting weights, so they weren't independent. Now every weight follows the world's seed |
| A resumed run wrote the interrupted updates' log rows again | Duplicate rows in `log.jsonl`. Now cut back to the checkpoint, and tested |
| The forecast network ran twice per update on the same inputs | Wasted time. Now once: same losses, the gradient within 1e-6 |
| Settings nothing read, settings written twice, eye settings written in the code | A changed value could do nothing. Now a test fails on any setting the code doesn't read |
| The training split's size was stated with the monitor's episodes in it | Real numbers: 7,672 episodes, 2,432,119 transitions, about 10.5 passes |
| The release test's description said it read memory; it doesn't | Text corrected |

Removed: the change map, the old chooser, the evaluator's paths for earlier recipes, the options for earlier models, the
LightGBM classifier test, and twelve superseded design documents. What is still true in them is in `WORLD.md` and `TEST_SPEC.md`.

**Nothing else changed.** From the same starting weights, in strict deterministic mode, the cleaned code gave the same logs, looks,
release readings and weights as before, bit for bit, over a short run at both chunk lengths with the eye live (monitor within 8e-6, from its new
256-frame pieces). The single forecast pass came after it and was checked apart (above). S1's old and new evaluators agree on the
same weights.

## The eye's credit scale: suspected, tested, not a problem

**The suspicion.** The scale that normalises the eye's two credits is set once, at its first fit (0.94 M frames), and that fit's 600
sites stay as half of every later fit. By 23 M frames the credits are 5.5 times larger, the fit's loss is 5-10 times its first value
and the gradient clip is always active. This could hold the eye back, and could explain why no candidate passed after 15 M frames.

**The competing explanation.** Something other than the scale limits the head, such as noise in each credit draw, so no scale would help.

**The test** (`credit_bank.py`, `credit_scale.py`): world 1 at 23.04 M frames, frozen; 5,120 fresh sites from 1,010 episodes, each
labelled at 12 windows. The run's candidate continues for 2,000 steps under each scale, with and without the first cohort. The control
is a new head trained on three times the labels per site. All are read on episodes none of them trained on (1,009 sites).

| Head | Variance explained: outcome, visual | Value over uniform looks (nats): outcome, visual | Windows it spreads over |
|---|---|---|---|
| Served by the run | 4.2%, 0.5% | 0.102, 0.0014 | 11 |
| The run's candidate | 5.5%, 1.8% | 0.118, 0.0000 | 9 |
| Continued: first scale and cohort | 4.7%, 1.8% | 0.111, 0.0011 | 6 |
| Continued: current scale, no cohort | 4.3%, 1.9% | 0.086, 0.0009 | 27 |
| New head, 12 labels per site | 3.4%, 7.2% | 0.083, 0.0025 | 23 |

- **The equal weight held.** The credits grew together: 5.54-fold for the outcome, 5.60-fold for the visual.
- **Rescaling gains nothing.** Current scale without the cohort, minus the run's own form: −0.09 [−0.20, +0.01], both credits summed
  in units of their size.
- **The scale isn't what limits the eye.** The control, free of the old scale and cohort and with more labels, isn't better either:
  −0.03 [−0.19, +0.16] in total, −0.09 [−0.20, +0.02] on the outcome, +0.06 [−0.05, +0.20] on the visual.
- **What does limit it is open.** The credit is heavy-tailed: 1% of the sites hold more than half of its square, which fits a limit set
  by noise. But every head read the same features, so a limit in what the head can see isn't excluded.

One world and one checkpoint. It doesn't test a scale that had followed the world from the start, nor what the looks do to the world's
learning.

## Suspected and dismissed

- **Mamba-3's packed segments:** equal to separate runs (inputs 5e-5, worst parameter 1.4e-4), and to finite differences.
- **The association's gradient,** with lives and worlds starting inside a chunk: equal to its definition (under 1e-5).
- **The look pass's belief against the training pass's:** 0.8% apart and not growing. It is the kernel's own rounding.
- **Two identical runs differing:** PyTorch's attention gradient uses unordered additions. Rounding only.
- **The pixel-scale loss inside the gradient clip:** 0.4%, 1.5% and 0.6% of the norm.
- **The loss balancer's rate per microbatch:** the same number of frames at both chunk lengths.
- **Also checked:** reward bins, reward distances, episode boundaries, movement targets, shortcut levels and targets, the sampler,
  the store's compaction and capacity, attention masks, site selection, the monitor's causality, S1's replay order.

The event and revisit programs reproduce their saved references exactly (287 and 83 values), and the label program reproduces its
file on six episodes. The pixel probe and the outcome references (`calib`, which needs LightGBM, absent from this environment) weren't rerun.

## Is everything we wanted in AP1 live?

`paths.py`: canonical AP1 on real frames, its zero-started gates opened, each path cut in turn on the same noise. Repeating a run
changes nothing.
- **Every path changes the losses it should:** the denoiser's and Mamba's memory reads, the record's two reads, the place phases
  and the belief's tokens.
- **Earlier glimpses reach the coarse prediction, the current one never does:** changing frame 20's glimpse moves the coarse tokens of
  frames 21 to 28 and no others.
- **A second life in the same world reads the first:** the losses change when four lives share a world.
- **All parameters (16.1 M) get a gradient.**

This shows the paths work, not that training will use them.

## Still open

- **Two parts have no S1 reading:** Mamba's memory read and the movement head.
- **Left out without a recorded decision:** the record at 1/16 noise. **Undecided:** CAER. Both are now in `WORLD.md`, Kept for later.
- **Worlds with several lives.** The loader treats every episode as its own world, the motion labels cover only the present corpus, and
  S1 assumes one life per episode. This comes with the new corpus.
- **Older experiment scripts** import what was removed. They, and older checkpoints, run from their own commits.
