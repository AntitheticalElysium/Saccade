# What the spatial head could express

**The head learned useful short-range relationships. By 64 steps its position errors were on the scale of the maze.** These are direct readings of the trained agent. There are no fitted position probes or post-processing corrections.

[Primary measurements](spatial_2500.json) · [Controls](check_2500.json) · [Temporal detail](horizon_2500.json) · [Full protocol](PANELS.md)

## 1. A reference and a belief

The question supplies the learned percept-state code of a particular earlier experience and its age. It does not include the true position or heading. The other argument is the present state of Mamba. That state may already reflect any number of past searches. All applications of the head use its same weights. The two routes are experimentally separable. Silencing Mamba's searches still leaves the supplied reference. Replacing that reference leaves the current belief intact.

The following table uses the fixed primary dates in 96 held-out 1,000-action mazes. The prior is what the agent can say after the previous action and before the new observation. The posterior has the current observation. The physical comparator adds up the impaired movement readings through the current step, rotating into the previous camera's axes. It is computed on the scoring side. The agent sees only individual local steps. Distances are metres, angles are absolute wrapped differences in degrees. The first-frame row is averaged over 125 different ages per maze.

| Reference age | Motion alone | AP1.7 prior | AP1.7 posterior | Posterior with clean motion | Heading error, motion | Heading error, AP1.7 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.026 | 0.043 | 0.042 | 0.041 | 0.22° | 1.72° |
| 4 | 0.072 | 0.116 | 0.121 | 0.120 | 0.45° | 3.70° |
| 16 | 0.220 | 1.483 | 1.417 | 1.416 | 0.93° | 13.92° |
| 64 | 0.583 | 10.910 | 10.949 | 10.950 | 1.88° | 75.48° |
| 256 | 1.330 | 10.576 | 10.633 | 10.634 | 3.86° | 89.17° |
| 512 | 1.875 | 10.485 | 10.523 | 10.523 | 5.29° | 89.21° |
| First frame | 1.742 | 12.052 | 12.076 | 12.077 | 5.25° | 87.85° |

The primary endpoint comprises 8,928 queries. With severe sensor impairment the posterior was 9.30 m worse than the integrated instrument [8.78, 9.85]. With mild impairment the disadvantage was 10.18 m [9.63, 10.76]. The severe-error answer was closer on only 1.28% of dates. Using the earlier camera as a zero-displacement estimate would cost 10.55 m against 10.63 m for the head. They are indistinguishable within this interval. The average true displacement was 10.55 m and the head's mean estimated displacement length was 3.96 m. It had a little bearing information (mean cosine 0.148 [0.128, 0.168]) and almost no information about relative heading (0.010 [−0.009, 0.030]). [Directions and magnitudes](detail_2500.json)

### Reading an old state versus searching the archive

On the denser supplemental clock, supplying another maze's state of the same age worsened the error by 0.87 m at one step, 2.14 m at eight steps, 1.56 m at 16 steps and 0.62 m at 256. This measures usable information in the reference. A foreign state changes both local and maze-wide context.

In contrast, suppressing the three searches in the current belief hardly changed the estimate. On the primary clock at age 256, silencing all three reduced the error by 1.31 cm [0.58, 2.15 cm]. Silencing the third alone gave nearly the whole change. Removing the patch candidates while retaining whole moments saved 2.6 mm. Shifting the old visual bundles across times saved 0.9 mm. Making each round ask what it would have asked had the earlier answers been silent changed the error by +0.09 mm [−0.37, +0.57 mm]. These small changes are far below the scale of the error to be corrected. The interventions operated on real questions and changed the belief. They do not remove visual evidence from the present percept, the temporal record or earlier belief codes. [Matched dates for the two routes](channels.json)

At 16 steps the denser clock gave 1.43 m inside a block and 1.41 m across the boundary. At 32 steps the figures were 5.89 m and 5.78 m. Errors grow rapidly well within the 64-step block. There is no abrupt drop at a boundary in these comparisons. The study does not vary the training horizon, and truncated gradients could still shape what develops.

## 2. What did the searches do?

On the severe-motion replay, the effective number of candidates per question is the inverse concentration of attention after accounting for its null mass. These values are averages over sampled steps after the initial block. A candidate can be a moment or a patch with its associated moment. An effective count is not a number of distinct places.

| Mamba round | Head 1 | Head 2 | Head 3 | Head 4 | Largest mean field shares |
|---|---:|---:|---:|---:|---|
| Before mixer 4 | 40,212 | 37,934 | 4,121 | 13 | Light 16%, outcome 12%, surprise 11% |
| Before mixer 5 | 35,830 | 17,000 | 7,567 | 102 | Previous command 23%, ray 16%, belief 16% |
| Before mixer 6 | 14,885 | 9,170 | 3,936 | 576 | Executed command 24%, estimated place 14% |

There was both broad and selective attention. No reader was assigned these jobs. A patch and its moment share evidence. There are 81 times more patch entries than standalone moments. A large total patch weight is thus especially weak evidence of useful matching.

Every eligible old ray was available to Mamba. On 9,891 of the 9,944 identified long returns, the step before return and the return itself searched the same archive. Within the correct *old frame*, the weight of the exact earlier patch relative to an average patch rose from 0.959 to 0.969. The difference was +0.010 [0.007, 0.014]. Even this small sensitivity needs a consequence. None of the memory interventions produced a useful improvement in localisation. Individual heads could favour particular viewing directions or patches for reasons unrelated to recognition.

When a previously seen surface returned, the estimated transform placed it in the correct retinal cell on 1.24% of trials before seeing it, 1.27% afterwards. The difference is +0.03 percentage points [−0.30, +0.36]. Advancing the previous estimate by the sensed step gave 1.26%. The severe instrument alone gave 17.99% and accurate increments gave 99.95%. These are geometric placement scores with an identified earlier measurement, separate from the denoiser's ability to redraw the surface.

## 3. Did it revise two invisible places?

The scoring program uses two fixed source rays and asks the head about both earlier cameras using the *same* later belief. The relative pose of the camera need not be globally correct to answer this distance question. A common rigid change cannot improve the separation. The [known-answer test](judge_recovery.json) reconstructs the true separation within a millionth of a metre on average.

There were 1,387 distinct pair and disappearance cases. Against the distance between the original two surface samples, mean absolute error fell from 13.53 m at disappearance to 13.03 m later, a gain of 0.50 m [0.30, 0.70]. With the first fully hidden frame as baseline it was 0.47 m. The noisy path alone missed by 0.82 m.

Three checks change the interpretation.

1. **Remove retrieval.** The gain remains 0.51 m with Mamba's searches off and 0.51 m with the patch bindings scrambled. Neither differs clearly from intact retrieval.
2. **Change subsequent evidence.** In 94 mazes, the eight later observations chosen for high overlap re-showed 77.7% familiar surface centres on average, compared with 3.1% for the matched interval. Removing their spatial structure instead of doing the same during the low-overlap interval changed late error by +0.003 m [−0.146, +0.139]. The two histories agree exactly at disappearance. The contrast does not show that those views were the only opportunities to learn.
3. **Change what counts as correct.** This was a follow-up after seeing the gain. Real separation averaged 17.98 m, against estimates of 4.47 m and 5.00 m. Both estimates were too small in 98.6% of cases. On the 1,368 cases with another eligible object pair in the same maze, the gain scored against the actual pair was 0.507 m. Scoring the same predictions against the other pairs gave 0.502 m. The excess specific to the correct pair was 0.006 m [−0.021, +0.032]. [Calculation](pair_audit17.py) · [Intervals](pair_sensitivity.json)

We observed a tendency to increase estimated distance. The experiment provides no evidence that it was the relevant relationship being repaired.

## 4. Uncertainty and the lesson

The agent did learn to express doubt. At lag 256 the predicted 90% position region covered 92.6% of observations. Its 50% region covered 42.4%. The predicted root mean square radius averaged 13.07 m. Heading concentration averaged 0.197, close to the circularly uniform limit of zero. These wide answers cannot place individual memories accurately.

A post hoc [rounding check](precision.json) compared duplicate queries across different matrix shapes under the actual reduced-precision evaluation. In 15 of 61,824 queries the preferred heading shifted by over 45°, all with concentration below one. The different arithmetic changed mean lag-256 translation error by 0.00003 m and mean heading error by −0.026°. The long-range failure is robust. Treat isolated directions at nearly uniform concentration with caution.

Two other descriptive checks constrain explanations. [Output sensitivity](response.json) · [Calculation and derivative check](pressure17.py)

- Holding each walk fixed and changing only the movement stream from accurate to poor shifted the head's mean position answer at lag 256 by 0.10 m on average, while it shifted the integrated path by 1.33 m. The learned answer remained far from the truth even with the clean instrument.
- The declared reference sampling distribution gives about 19.4% of references ages of at least 256, about 6.93 million of 35.80 million draws in expectation. Many dates repeat and they are not independent. On DEV the mean norm of the derivative of the spatial score with respect to the estimated position was 22.8 per metre at age 1 and 0.063 at age 256. Both sharp short-range predictions and broad long-range predictions can reduce a probabilistic loss. This comparison concerns output sensitivity. It neither measures the gradient on a shared weight nor establishes a training cause.

These are tests of a particular readout, objective, archive schedule and joint training budget. They leave open what information a different readout could decode from the recurrent state. They do not establish an intrinsic limit of Mamba.
