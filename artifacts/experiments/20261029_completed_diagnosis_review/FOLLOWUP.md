# Checkpoint trajectory and revised probes: follow-up review

2026-10-29. Reviewed source and saved outputs at HEAD `ac89f3f9`. No world forward passes, optimizer steps, model,
recipe or design changes. The checks below read the result JSON, input-acuity JSON and checkpoint matrices/state.

## Stronger evidence for accessible cues

The revised drink probe uses awake DO transitions with drink <= 8, not only the DRINK class. It fits and evaluates
on separate physical episodes. The belief/action/fixation reader has AP 0.90070, log loss 0.10848 versus a constant
reference 0.36848 on 13,835 test examples (positive prevalence 0.12078). The full-conditioning reader has AP 0.86028.
These are ranking/probabilistic prediction metrics, not 90% accuracy or the fraction of a rule retained.

At checkpoint 10 the actual belief.memory_out.weight matrix is 1024 x 256, rank 256, singular values 0.50930 to
3.83886, condition number 7.5375. The affine projection therefore has no structural dimensional information loss
in exact arithmetic. This strengthens the claim that useful belief cues are available to the denoiser; it does not
guarantee numerical equivalence through every mixed-precision operation or perfect extraction of the full rule.

The corrected attack readout restricts to adjacent-after-move test rows: 4,454 cases; belief-based attack scores
separate simulator readiness at AUC 0.76976, means 0.44842 versus 0.16734. This supports partial readiness-relevant
information. It is not a complete attack-rule representation or a causal isolation of cooldown alone from all
correlates. The last-frame control includes the historical predicted belief via conditioning_features, so it is
not a history-free image-only arm.

## What the checkpoint trajectory shows

Saved values at sigma 6.67 reproduce the report:

| Class | cp5 | cp8 | cp9 | cp10 |
|---|---:|---:|---:|---:|
| MOVE | .90618 | .91132 | .91304 | .91149 |
| WOOD | .09640 | .24091 | .27500 | .24167 |
| DRINK | .14239 | .18679 | .17880 | .19015 |
| TABLE | .18387 | .27518 | .32221 | .40595 |
| RISKY | .02698 | .02507 | .02920 | .02619 |

The run is not uniformly flat. TABLE and WOOD improve substantially over the second half; WOOD falls at the final
checkpoint. DRINK improves by .04777 in absolute projection, approximately 34% relative to cp5, while remaining far
from its real reference near 1. RISKY remains poor. A categorical statement that single-cell consequences do not
learn would be incorrect; the useful result is heterogeneous learning under this recipe.

The schedule materially changes over the same period. Actual checkpoint state has 12.8M, 20.48M and 25.6M frames at
cp5,8,10; the scheduled LR factors are .579431, .192991 and .100000. Stored maximum optimizer LRs are approximately
5.795e-5, 1.931e-5 and 1.000e-5. The trajectory cannot attribute a plateau to capacity or say what a longer run or a
different LR schedule would do.

Panel qualification: chosen physical rows are fixed, but catalogue.run filters by each encoder's reference
separation >=1. The retained counts are not constant over the entire run: WOOD 719/1000 at cp1-4 versus 985/1000 at
cp5-10; DRINK 707 versus 893; TABLE 927 at cp1, 998 at cp5, 1000 at cp6-10. The early checkpoints are already
excluded by the report's low-noise checks. This does not erase the second-half trends, but a strictly paired
cross-checkpoint estimate requires the intersection of valid rows. Saved summaries alone cannot establish row
identity just from equal counts. The trajectory JSON's frames field is null because checkpoint_trajectory.py reads
ck.get('frames'); the actual value is in ck['state']['frames']. This is report metadata, not a demonstrated metric
error.

Low-sigma reproduction is still model-dependent. In D = c_skip*x + c_out*F, c_out near .05 does not bound the
network term unless F is bounded too. It is a useful consistency check, not an independent instrument certificate.

## What the 2x2 table is evidence for

These are existing supervised pixel-probe results, not a trained 2x2 world or actor comparison. The raw two-seed
means reproduce the map recalls: day skeleton/arrow .91573/.74627, night zombie/cow/skeleton/arrow
.86529/.82680/.52642/.41561. HUD accuracy averages .999729 (the .9996 in the message is the first seed rounded).
At 3x3, near-perfect daytime class/terrain/value readability supports substantial redundancy on those labels.
The label set omits arrow direction (PERCEPTION.md explicitly records this); it is not a proof that all additional
state information exists only at night. The natural/3D extrapolation is a reasonable hypothesis, not measured here.

Lower acuity changes the sensing/control problem. It primarily worsens small-entity detection while keeping HUD
digits highly readable, so it is not a targeted test or demonstrated fix for the wood/drink prediction deficit.
A learned fixation controller might help, but cannot be assumed to recover every threat the periphery misses.

## Appropriate next analysis

Support a bounded accounting of weighted loss and gradient contributions, together with the narrowly relevant
literature. Account for the actual EDM preconditioning and noise distribution, the learned harmonizer, the
periphery/glimpse blocks and auxiliary routes. Event frequency times number of cells is not an exact attribution
of optimization pressure. Even an accurate small loss share would make loss-allocation plausible, not prove it is
the cause; correlated gradients, optimization and capacity remain alternatives.

The remaining external-reader qualification is useful if projected signals are to be translated into physical
event frequencies. Missing planned subtests should stay explicitly marked as missing. Seed 2 is replication of
this training recipe, not an experiment isolating loss weighting. No repair, acuity change or extra training follows
from this review.

Primary method reference for the weighted denoising objective:
https://papers.nips.cc/paper/2022/file/a98846e9d9cc01cfb87eb694d946ce6b-Paper-Conference.pdf (section 5).
