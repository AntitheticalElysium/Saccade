# Independent review: completed beta-TSP run

2026-11-01. This review checks the actual full joint-training run and its completed readings. It does not launch a
new training arm, change the learner, or use the concurrent learned-fixation G job as evidence for this loss comparison.

**Verdict:** the loss replacement changed the recipe measurably, but did not repair the world model. There are real
visual gains, real regressions, and persistent crop dependence. Do not adopt this replacement as the fix. Equally,
do not interpret its failure as disproving a contribution from noisy representations: noise was only partly reduced,
and the intervention changed other training pressures too.

![Independent evidence summary](evidence.png)

Figure notes: panels use different predeclared populations, not an additive causal decomposition. The historical
pre-F reference differs in guidance and both pixel mean teachers. Variance is in each model's normalized token
coordinates. Reward probability in panel C is P(net reward > 0.5), not always an achievement unlock. The death
comparison also changes the continuation head's reward input from recorded to sampled. Panel D has 32 physical
prefixes in 29 episodes, four draws per prefix and view; all tested real-crop digit reads are correct.

## 1. What actually ran, and what was held fixed

The overnight unit and the subsequent `beta-readings` unit both exited successfully. The full run reached
15,625 updates / 25,600,000 frames, with ten checkpoints. The monitor declined at each checkpoint, so the agreed
selection rule chooses checkpoint 10. The run took about 9 h 25 min. The attachment's "no results until the queue
finishes" was stale when reviewed: the readings are saved.

Treatment: `saccade/train.py` changes the TSP **mean teacher** from squared error to
`stopgrad(logistic_scale) * discretized_logistic_NLL`. Reconstruction of the real foveal crop remains faithful
squared error; scale fitting remains NLL on detached means; the periphery diffusion loss G1 is unchanged. Thus
"changing the periphery loss" here means changing a teacher of the periphery encoder, not changing G1's loss.
This is a logistic-scale analogue inspired by beta-NLL, not the paper's Gaussian objective and not restoration
of the old joint NLL recipe.

The independent CPU audit checked checkpoints **1, 5, and 10**:

- Full parsed config identical after removing the one treatment key; same seed, update/frame state, streams,
  Torch CPU/CUDA RNG states, model keys/shapes, and optimizer parameter groups / learning-rate schedule.
- Corpus manifest and change-target hashes identical.
- Source differences confined to the four-line teacher change and YAML comments; saved in `source.diff`.
- Each S1 reader's checkpoint SHA agrees with the actual checkpoint SHA. No cross-checkpoint token reader reuse.
- Sampler comparisons use the same context tuples / episode IDs; production implementation parity checks are zero.

The prelaunch evidence also records exact disabled-path losses, gradients and a nonzero-LR optimizer update,
enabled-path agreement with the proposed BM loss, faithful-launch reproduction through update 25, and resume parity.
I inspected that code and evidence rather than occupying the GPU with repeats while G was running.

This is a valid matched **full-recipe** comparison, not a frozen-encoder surrogate. Its result is conditional on
world seed 1. Evaluation intervals quantify finite contexts / draws, not variation across trained world seeds.

Primary provenance: [audit.json](audit.json), [audit.py](audit.py), [source.diff](source.diff),
[run protocol](../20261101_beta_tsp/PLAN.md), [source result summary](../20261101_beta_tsp/RESULTS.md).

## 2. The noise manipulation worked partially

On the same fixed-world repeated-render panel, night periphery token variance was:

| World | Mean variance |
|---|---:|
| Historical pre-F world | 0.007207 |
| P1-F | 0.048213 |
| Beta TSP | 0.040166 |

Beta / P1-F = **0.8331**, paired panel bootstrap 95% interval **[0.8200, 0.8451]**: about **16.7% less** night
variance. Beta is still **5.57 times** the historical reference. In variance accounting it removes about 19.6% of
the excess over that reference. That is **not** a causal percentage of prediction error explained by noise.
Day variance is zero in both, because these renderer repeats add no day static. Glimpse variance slightly increases.

This is renderer-noise sensitivity in normalized learned coordinates, not a direct measure of uncertainty about
physical outcomes. It does not establish an equivalent percentage improvement in signal-to-noise or semantic accuracy.

The proposed chain "less encoded static -> better physical prediction" did not deliver an overall repair at this
setting. A stronger mediation claim is not identified: most excess variance remains, and the teacher intervention
also changes gradient magnitudes, clipping, representations and shared-decoder training.

For example, median **logged** raw gradient norm rises from 2.955 to 4.647. Ten of 626 logged P1-F update rows have
norm <= 1, versus zero of 626 beta rows; do not claim that every update of both runs was clipped from these logs.
The final grounding harmonizer weight changes from about 2.778 to 2.117. Reconstruction's formula is unchanged,
but its effective training is not held fixed independently of TSP: the two paths share decoder mean parameters
and a grounding-group weight. Checkpoint gradient snapshots are not integrated attribution of the whole run.

## 3. What the evidence representation and pixel decoders retained

HUD digits and icons remain readable on the tested real crops on both paths (1.000). TSP MAE improves for drink
(1.60 -> 0.47), health (1.98 -> 0.86), grass (1.10 -> 0.80), water (2.00 -> 1.06), stone (1.77 -> 1.08), and tree
(2.31 -> 1.46), on the 0–255 pixel scale.

Several rare appearances regress substantially:

| Content | TSP MAE P1-F -> beta | Fovea reconstruction MAE P1-F -> beta |
|---|---:|---:|
| Coal | 3.7 -> 13.8 | 2.6 -> 5.3 |
| Iron | 7.8 -> 22.8 | 4.1 -> 12.6 |
| Skeleton | 13.1 -> 27.0 | 13.8 -> 21.3 |
| Diamond | 27 -> 37 | See full saved table |
| Arrow | 17.6 -> 19.1 | See full saved table |

This is compatible with the risk of uncertainty weighting suppressing difficult examples, but the endpoint MAEs
do not prove that exact gradient mechanism here. Nor does bad rendering prove that entity information vanished
from the encoder. The source summary's mechanism wording is too definite on that point.

S1 entity probes, averaged over both probe seeds (not just the first displayed probe):

| Recall | P1-F | Beta |
|---|---:|---:|
| Day presence, rings 1–2 | 0.99996 | 0.99996 |
| Night presence, rings 1–2 | 0.96985 | 0.96758 |
| Night arrows, rings 1–2 | 0.87339 | 0.85703 |
| Night presence, rings 1–4 | 0.88148 | 0.87369 |
| Night cows, rings 1–4 | 0.89392 | 0.87421 |
| Night skeletons, rings 1–4 | 0.83018 | 0.81111 |
| Night arrows, rings 1–4 | 0.80430 | 0.78266 |

Thus "perception unchanged" is too broad: overall content remains strongly decodable, while some night probe
point estimates are modestly lower. These means alone are not a paired significance test, and two probe seeds
are not two independent trained worlds. Precision also changes (e.g. night rings 1–4 0.98281 -> 0.98796).

Belief-probe mean achievement AP is essentially similar (0.91625 -> 0.91721). Mean exact HUD readout increases
(0.78450 -> 0.79618), but remains below current-percept controls (0.92341 / 0.93024). Departed-entity probe readings
are broadly similar. These do not establish useful uptake of newly informative foveal evidence into memory.

Full decoder and probe data: [extra_readings.json](extra_readings.json).

## 4. Physical generation is mixed, with large deficits remaining

The primary production sampler remains Euler-3 / churn 1; extra samplers are diagnostic, never best-of selection.
On the shared 256-context sampler panel:

| Mean visible count | P1-F | Beta | Own-reader real reference, approximately |
|---|---:|---:|---:|
| Zombie | 0.344 | 0.430 | 0.50 |
| Cow | 0.287 | 0.201 | 0.48–0.50 |
| Skeleton | 0.051 | 0.051 | 0.13–0.14 |
| Arrow | 0.111 | 0.143 | 0.074 |

Zombies improve; cows worsen; skeletons remain missing; arrows are more overproduced. Full S1 gives the same
qualitative pattern on a different population. Euler-8 without churn improves several deficits in **both** worlds
(e.g. cows 0.447 / 0.432, skeletons 0.162 / 0.137). The sampling recipe remains a separate material factor.

The raw movement functional increases (0.865 -> 0.874), but each model is near its own real-token reference
(0.862 / 0.874). The paired difference after subtracting those references is +0.004, interval [-0.0004, 0.0086].
Do not describe 0.874 as 87.4% physical movement success or claim a resolved movement improvement.

Real/generated two-sample classifier accuracy remains very high (0.960 -> 0.973). Both worlds are distinguishable
from real percepts. The small difference is not a reliable ranking of physical utility by itself: representations
and fitted classifiers differ. Lower monitor G1 and lower mismatch in the model's own tokens likewise do not
override physical event readings.

There are genuine consequence gains in M0.5's qualified evaluator:

- Guided generated-glimpse drink increments: **+10.3 percentage points**, interval [7.6, 13.0].
- Guided generated-glimpse table placement: **+10.7 points**, [8.2, 13.2].
- Random-gaze periphery table placement: **+27.7 points**, [24.6, 30.8].
- Some false changes on failed attempts also increase. Random-gaze periphery HUD increments remain near zero.

These are visual outcome readings, not actual actor returns. Their populations differ from achievement-selected
reward diagnostics, so they cannot be subtracted to produce a numerical decomposition of reward error.

## 5. The actor interface separates different failure locations

All rows below compare the same histories/actions within the chosen gaze policy. Reward entries are the mean
probability of net reward > 0.5. Achievement cohorts are selected on a realized achievement: they measure recall
on that cohort, not unconditional stochastic-event calibration. Wake-up has a recorded positive-net-reward rate
of 88%, not 100%, despite an achievement unlocking in every selected row.

| Diagnostic | Head with real successor: P1-F -> beta | Generated pipeline: P1-F -> beta |
|---|---:|---:|
| Table reward, random gaze | **79.4% -> 32.9%** | **67.2% -> 20.4%** |
| Wake-up reward, random gaze | 86.9% -> 85.9% | **78.3% -> 44.8%** |
| Risky death, guided gaze; recorded 12.77% | 12.77% -> 12.77% | **7.90% -> 4.99%** |
| Risky death, random gaze; recorded 12.77% | 12.77% -> 12.77% | 1.22% -> 1.44% |

- **Table:** a large regression is already present on real successor evidence. It is not solely a failure to draw
  the next frame. This comparison includes changes in the encoder, belief and outcome head, so it does not isolate
  which of those learned components changed.
- **Wake-up:** real-input reward recognition is largely retained; the much larger decline appears on generated
  inputs. This localizes a failure of the generation-to-reward pipeline, not a specific generator layer or proof
  of a particular uncertainty mechanism.
- **Death:** the generated pipeline still underpredicts death badly; guided gaze becomes worse by 2.91 points,
  interval [-3.62, -2.20]. The random-gaze +0.22-point difference is unresolved (interval [-0.04, +0.49]).
  **Important contract:** `rec_head` continuation uses the recorded reward; generated continuation uses sampled
  reward. Thus this is not a percept-only intervention on a fixed death head. Failure may involve generated
  percepts, reward sampling, continuation conditioning, or their interaction.

Other substantial guided-gaze declines include zombie rewards (-15.9 points), cow rewards (-13.9), skeleton rewards
(-7.1), and sapling-context rewards (-3.4). Stone under random gaze improves (+3.6). Aggregate random-history
positive-reward frequency becomes closer to recorded (0.044 -> 0.039, recorded 0.034), which is not a complete
calibration guarantee. Full paired intervals and cohorts are in `audit.json` and the source interface files.

The large declines are far larger than the control-reproduction discrepancies (<= 0.0012 on real-input heads,
<= 0.0023 on generated metrics). They are not explained by that evaluation nondeterminism.

## 6. The crop dependence remains

An independent physical counter test changes the query crop while retaining the counter's visibility. All tested
real-crop values are decoded correctly for both crops and models. Generated values are:

| Counter | Rule crop P1-F / beta | Other crop covering the counter P1-F / beta |
|---|---:|---:|
| Wood | 0.98 / 0.97 | 0.14 / 0.14 |
| Drink | 0.84 / 0.94 | 0.14 / 0.08 |

Support-qualified reads count decoder-ambiguous outputs separately. The few unknowns cannot close these gaps.
This small panel consists of **32 physical prefixes, 29 episode clusters**, with four futures per prefix/view;
the source summary's "64 contexts, 16 episodes" is inaccurate. The same prefixes are viewed twice, not new
independent evidence. NOOP false increases decline in this panel; that does not establish globally error-free NOOPs.

The result supports persistent **view dependence**, not specifically position-only lookup: moving a crop changes
its content and local arrangement too. It also shows that faithful fovea reconstruction can remain accurate while
the generated glimpse and outcome pipeline remain strongly query-dependent.

## 7. What can now be concluded

Established for this matched seed and recipe:

1. A TSP teacher change from initialization affects noise sensitivity in the expected direction.
2. Keeping faithful reconstruction while changing TSP does not protect all rare appearances or outcome readouts.
3. This beta setting produces some useful visual gains but is not a sufficient world-model repair. It should not
   replace P1-F as the default on these results.
4. The reward/death failures have multiple locations; crop dependence survives. Better decoded digits alone do not
   imply coherent predictions of when changes, rewards and death happen.

Not established:

- That faithful TSP caused the entire historical P1-F regression versus the pre-F world. That historical comparison
  also changes guidance and the reconstruction teacher.
- That reducing sensory noise cannot help. This intervention is partial and not noise-only.
- That beta-NLL generally fails, that the encoder erased all entities, or that P1-F wins on actual actor returns.
- That a learned fixation policy would or would not repair these failures. No such chooser was trained here.

The full run was worth doing because it resolved the exact recipe choice without relying on frozen proxies.
It does not justify another loss sweep without a new separating question. The learned-fovea proposal deserves
its own contract; see [FOVEA_REVIEW.md](FOVEA_REVIEW.md).

## Reproduction of this review

From the repository root (CPU-only audits; they read existing trained checkpoints / saved evaluations):

```sh
CUDA_VISIBLE_DEVICES= .venv/bin/python -m artifacts.experiments.20261101_beta_results_review.audit
CUDA_VISIBLE_DEVICES= .venv/bin/python -m artifacts.experiments.20261101_beta_results_review.review_g
MPLCONFIGDIR=/tmp/saccade-review-mpl .venv/bin/python -m artifacts.experiments.20261101_beta_results_review.figure
```

No learner changes or new training runs were made by this review. Existing dirty files and ongoing G computation
were left intact. The notebook receives a separately identified review entry.
