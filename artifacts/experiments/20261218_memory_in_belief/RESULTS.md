# Memory in the belief · results

19 December 2026 · Claude · Plan: [PLAN.md](PLAN.md) (written before the run, amended at the relaunch) ·
Readings: [results.json](results.json), post-hoc read readings [diagnose.json](diagnose.json) · Training log:
`run/log_final.jsonl` (kept out of git)

One run, one seed, no control arm (the user's decision). Evaluated on the 96 fresh worlds 216–311, never trained
on. Intervals are 95% whole-world bootstraps (Phase 2's analyze.py, 10,000 resamples), descriptive.

## Outcome against the plan

| Planned outcome | Reading |
|---|---|
| Read off worsens predictions; cross-life counter improves with the read | **No.** On, off and shuffled agree to within 0.1 point everywhere |
| Forced informative transition helps, learned read does not | **No.** Forcing the source transition into every head changes nothing either |
| Neither helps; the projection's growth tells whether the path opened | **This one.** The path opened (projection norm 0 → 0.54, read adds 1.4% to the stream) and settled into a five-step delay line plus three silent heads |
| Sleep-onset error falls to near the empty read while revision holds | **Partly.** Sleep-onset error fell 27%, revision held, but the error is still 2.6× the empty read's |

## 1. Mamba does not use its read

Beliefs recomputed per world with the trained weights and each switch; the world's predictions use the fine-tuned
world reader for every switch.

| Contrast | Changes | Obstructed | Ordinary terrain | Sleep-onset MSE |
|---|---:|---:|---:|---:|
| On − off | 0.00 [−0.13, +0.13] | 0.00 [0, 0] | −0.004 [−0.03, +0.02] | −0.00006 [−0.0002, +0.0001] |
| On − shuffled (leaky, see note) | +0.04 [−0.13, +0.22] | +0.13 [0, +0.39] | −0.02 [−0.06, +0.02] | +0.00003 [−0.0001, +0.0002] |

*Correction (Codex's [audit](../20261219_belief_audit/RESULTS.md)):* this evaluation's shuffle permutes the whole
world's stored values before the time mask, so a past address could carry future or reset-crossing content. Codex's
causal shuffle (each query's legal entries rotated among themselves) on the 752 cross-life cases: 490 of 3,008 draws
correct against 492 intact; prior lives denied 490; the delay-line head alone 493. The negative result holds.

Points of accuracy except the MSE column. Paired draws (same noise) whose predicted class at the focus cell differs:
0.27% between on and off, 0.40% between on and shuffled, against 4.7% between the fine-tuned and AP1's beliefs.

**Cross-life counter**, Codex's 752 strict cases (48 worlds, none skipped; the decoder reads the true next frame
correctly in 100% of cases):

| Beliefs | Counter correct |
|---|---:|
| Read on | 16.36% |
| Read off | 16.32% |
| Shuffled (leaky; causal shuffle 16.29%, Codex) | 16.26% |
| Source transition forced into the read at the interaction | 16.36% |
| Reads denied from 8 steps before the interaction | 16.36% |
| AP1 world 1 (no read) | 18.38% |

On − off +0.03 points [0, +0.11]; forced − on 0.00 [−0.13, +0.13]. The decoded counter changes in 0.20% of paired
draws between on and off, 10.2% between the fine-tuned and AP1's beliefs. The predicted counter tokens move by
0.4% of their size under any switch (off, shuffled, forced, denied), against 6% between the fine-tuned and AP1's
beliefs.

## 2. What the read learned (post hoc, [diagnose.py](diagnose.py))

Weight per head by the entry's age, normal read, 20,050 queries on worlds 216, 240, 264 and 288 (corrected: the first
version recounted world 216 during the forced replays, 41,265 queries; Codex's audit; 96 worlds, 482,193 steps: delay
line 97.3% at age 5, 2.6% on earlier lives):

| Head | Age 5 | 6–8 | 9–32 | 33–256 | Older, same life | Earlier lives | Empty |
|---|---:|---:|---:|---:|---:|---:|---:|
| Softmax 1 | 0 | 0 | 0 | 0 | 0 | 0.3% | 99.6% |
| Softmax 2 | 0 | 0 | 0 | 0 | 0 | 0 | 99.99% |
| Stick-breaking 1 | 4.6% | 0.6% | 0.8% | 1.1% | 0.4% | 1.0% | 91.5% |
| Stick-breaking 2 | **98.5%** | 0 | 0 | 0 | 0 | 1.4% | 0.1% |

Age 5 is the newest transition the read may use (lag 5). The one active head is a fixed delay line: it returns the
transition from five steps ago, which Mamba took in through its own input five steps earlier. Its earlier-lives
mass is the first five steps of a life, when no same-life entry is readable yet.

**The forced switch reaches every head.** On world 216's 16 cases, each head puts 99.6–100% of its weight on the
forced source transition and the read adds 1.5–3.5% to the stream at that step. The belief at the predicted frame
moves 0.5–2.7% (median 0.9%), and the counter prediction does not change. Unforced, the softmax heads score that
source −20 to −45 against an empty logit of +8 to +25: its weight, and the gradient towards it, is negligible.

**Training trajectory** (`run/log_final.jsonl`):

| Update | 0 | 50 | 100 | 240 | 600 | 1,200 | 1,800 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Projection norm | 0.0006 | 0.14 | 0.26 | 0.41 | 0.51 | 0.53 | 0.54 |
| Residual added, share of the stream | 0 | 2.8% | 2.6% | 3.6% | 2.1% | 1.1% | 1.4% |
| Softmax heads, empty | 15% | 0.5% | 17% | 89% | 99.99% | 99% | 100% |
| Stick-breaking heads, empty | 11% | 0 | 0 | 1% | 47% | 49% | 49% |
| Weight on earlier lives (mean over heads) | 2% | 51% | 33% | 6% | 0.7% | 2% | 0.6% |

For the first ~100 updates every head read, with 35–52% of the weight on earlier lives (updates 10–70). The
softmax heads then closed (89% empty by update 240, 99.99% by 600), the stick-breaking heads split into one closed
head and the delay line (by update 600), and the projection stopped growing. The weight on earlier lives fell below 1%.

## 3. The world's reader trained on every frame

AP1's beliefs; Phase 2's reader against the fine-tuned reader (no stored belief in the key, trained on every frame):

| | Phase 2 reader | Fine-tuned reader | Difference | Empty read |
|---|---:|---:|---:|---:|
| Sleep-onset MSE (381 frames) | 0.0350 | 0.0255 | −0.0095 [−0.0142, −0.0051] | 0.0097 |
| Other sleep frames MSE (925) | 0.0256 | 0.0262 | +0.0006 [+0.0005, +0.0008] | 0.0257 |
| Changes (576) | 77.5% | 77.4% | −0.13 [−1.35, +1.09] | 39.0% |
| Stable (192) | 98.4% | 98.2% | −0.26 [−0.78, +0.26] | 76.7% |
| Obstructed (192) | 98.6% | 98.4% | −0.13 [−0.52, +0.26] | 72.1% |
| Ordinary terrain | 97.04% | 97.16% | +0.11 [−0.01, +0.28] | 95.30% |
| Ordinary-frame MSE | 0.0174 | 0.0176 | +0.0002 [−0.0003, +0.0010] | 0.0224 |

Revision and the guardrails hold. The overwrite at sleep onsets is reduced, not removed: the reader still writes
the awake appearance into sleeping frames, at 2.6× the empty read's error (the newest sighting scores 0.0096, the
four-store blend 0.0091). With the fine-tuned beliefs, the fine-tuned reader stays 24 points above the four-store blend (AP1's beliefs) on
changes.

## 4. What continued training did to Mamba (no read involved)

Since the read is unused, the differences between the fine-tuned and AP1's beliefs come from continuing Mamba's own
training (fine-tuned world reader for both):

| | AP1 beliefs | Fine-tuned beliefs | Difference |
|---|---:|---:|---:|
| Cross-life counter | 18.38% | 16.36% | −2.03 [−3.05, −1.04] |
| … cow cases (320) | 12.7% | 7.5% | |
| … drink cases (384) | 25.3% | 25.7% | |
| Ordinary terrain | 97.16% | 97.40% | +0.24 [+0.08, +0.43] |
| Ordinary-frame MSE | 0.0176 | 0.0187 | +0.0011 [−0.0001, +0.0028] |
| Sleep-onset MSE | 0.0255 | 0.0409 | +0.0153 [+0.0102, +0.0209] |
| Other sleep frames MSE | 0.0262 | 0.0243 | −0.0019 [−0.0034, −0.0009] |
| Changes | 77.4% | 76.9% | −0.48 [−1.30, +0.39] |

With the empty read, sleep-onset error also rises with the fine-tuned beliefs (0.0097 → 0.0175), so that loss is in
the beliefs, not only in the reader. The run cannot say why: the frozen denoiser was trained on AP1's beliefs, the
data are persistent worlds rather than AP1's corpus, and the run used 8 streams instead of 16; there is no control to
separate them (as planned).

## What this does and does not show

- **Shown:** under AP1's own losses, 1,800 updates, the mid-stack read opened but learned no use of stored experience
  that changes a prediction. Three heads closed and the fourth copies the newest readable transition. Even when the
  informative earlier-life transition is placed in every head, the trained read and the upper layers do nothing with it.
- **Not shown:** that the evidence is unusable, that the read cannot learn with a different signal or a longer run,
  or that mid-stack entry is wrong. The forced switch tests the trained read's projection, not what the evidence
  could support.
- **Readings consistent with the trajectory, not tested:** the cross-life opportunities average about 8 per
  world of about 5,000 frames and change 2 of 81 cells, with reward and survival differing only 32–128 steps later (Codex's audit), so AP1's
  losses carry little gradient towards them. The newest transition is the one entry that helps every frame a
  little. The softmax heads' learned empty answer let them close: once it takes 99.6–99.99% of the weight, little
  gradient reaches any entry to reopen them. The early phase (every head reading, half the weight on earlier
  lives) shows the read could reach earlier lives; the losses did not keep it there.

## Limits

*Conditioning (Codex, [CONDITIONING.md](../20261219_phase4/CONDITIONING.md)):* this evaluation and the world
reader's own training task used Phase 2's context code (7/8 signal at step index 2; AP1 uses step 3). The resource
counters re-scored with AP1's code move by 0.6 points or less ([memory demand](../20261219_memory_demand/RESULTS.md));
the panels were not re-run.

One run, one seed, no control. The eye, perception, denoiser and heads were frozen and gaze followed the archived tape.
The world's reader trained only through its own task (forward-only in the chunked pass). 8 streams instead of AP1's
16. The read's age profile and the forced-switch internals are post-hoc readings on 4 and 1 worlds.
