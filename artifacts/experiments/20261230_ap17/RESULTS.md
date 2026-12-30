# AP1.7 · Memory Maze pilot

**Stop at the pilot.** The spatial head learned to relate nearby experiences, although simple movement accumulation remained more accurate even at short intervals. It did not give Saccade a reliable long-range position, and the denoiser lost most of the benefit that AP1.6 got from remembering a place. I would keep this as an experimental branch and keep AP1.6 as the working maze reference.

This was one new world trained from scratch to **2,560,000 frames**. No motor, expert targets, fine-tune, extra localisation network or continuation into the remaining 90%. The run stopped at update 2,500. Everything reported after that was a frozen evaluation, apart from fitting the historical colour measurement decoders on the monitor split. No final-test maze was scored.

[Spatial evidence](SPATIAL.md) · [World and eye](PREDICTIONS.md) · [Implementation](METHOD.md) · [Plan](PLAN.md) · [Scoring contract](PANELS.md) · [Reproduction](REPRODUCE.md) · [Per-maze numbers](by_maze.csv)

## Did we test the agreed design?

Yes, with a finite retrieval budget. Every reader could ask by any field. The store retained the raw experience, learned codes, and estimates made at the time. At each refresh Mamba could search **every eligible earlier moment and every individual patch** through three rounds of four learned questions. The eye and denoiser sampled by time and retinal cell, independently of location in the maze. A soft preference for spatial agreement was available to the denoiser. It could still use other evidence. The pilot does not measure exhaustive visual retrieval for every denoiser cell or eye window.

Mamba received the ordinary RGB and range percepts, local motion, actual commands and outcomes through the existing network. The head took a belief and an earlier experience code, with elapsed time, and predicted relative translation, heading and uncertainty. The action state placed the next view before it was seen. The percept state could revise the answer afterwards. The pursuit of visual matches and the reconciliation of observations were left to the agent.

Recorded local movements supplied the teaching targets. Instruments varied from clean to severely impaired. There was no absolute pose, integrated trajectory, supplied inter-image comparison, handpicked landmark or specialised recurrence in the student's estimation path. The scoring and comparison programs can use accurate recordings independently. This experiment assumes a calibrated RGB-D camera and reliable training increments.

## Main findings

The unit of resampling is the maze, with 6,000 paired bootstrap draws. The intervals describe 96 DEV mazes for this one fit. They do not measure variation across training seeds. Many diagnostic contrasts share observations.

| Question | Evidence | Reading |
|---|---|---|
| Where am I relative to 256 steps ago? | Position error **10.63 m** [10.06, 11.23], compared with **1.33 m** [1.25, 1.41] accumulating the same impaired movement. Relative heading error 89.2° versus 3.9°. | Fails. The clean instrument also gave the agent 10.63 m error. |
| Do I recognise a returning surface? | Placed in the correct retinal cell on 1.24% of trials before observation, 1.27% after, versus 17.99% with the impaired instrument and 99.95% with accurate movement. | No reliable correction after sensing. |
| Is there useful information in the earlier experience? | Giving the head a foreign reference of the same age cost 2.14 m at eight steps and 0.62 m at 256. Silencing Mamba's three searches saved 1.3 cm at 256. | The head uses its supplied reference. Searching independently did little for localisation. |
| Did it revise a hidden relationship? | Estimated separation moved from 4.47 m to 5.00 m against 17.98 m in reality. The apparent 0.50 m improvement was reproduced by scoring against the wrong pair in the same maze. | The estimates spread out. No specific correction was demonstrated. |
| Did it know when it was unsure? | Its 90% position region covered 92.6% at 256 steps, but the predicted RMS radius averaged 13.1 m. | It expressed broad uncertainty. This alone cannot guide accurate retrieval. |
| Did it help the world predict? | Hidden-surface RGB error was **80% higher** than AP1.6 at the same age, ordinary error 59% higher. Without its direct read, AP1.6's hidden error rose 83%. AP1.7's changed by under 0.01%. | The visual guard fails. AP1.6 had privileged geometry and a different reader. |
| Did the eye learn? | Versus uniform, next-detail gain +0.00675 nats per value. Its own direct read changed the favourite window 47% of the time. Silencing it slightly improved combined credit. | Useful predictive eye, no case for serving its new route from this test. |
| Did anything else improve? | On first contact, forecast reward probability rose from 89.3% to 92.4% for the requested object and fell from 17.0% to 14.4% for another. Overall reward log loss increased. | A specific forecasting gain. No claim about navigation. |

## How far did the learned relationship extend?

The supplemental clock samples every four steps. The fixed primary score above uses every eighth step. The head was already substantially worse at 32 steps inside the training block, with no performance cliff at its edge.

| Steps since reference | 1 | 4 | 8 | 16 | 24 | 32 | 64 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean error in metres | 0.042 | 0.122 | 0.303 | 1.43 | 3.62 | 5.83 | 10.95 | 10.64 |
| Heading error in degrees | 1.7 | 3.7 | 6.2 | 14.0 | 29.6 | 46.1 | 75.3 | 89.7 |

## Was more training helping?

[Five frozen checkpoints](development.json) measured on precisely the same walks. All numbers below are metres of mean displacement error under severe noise, apart from the last column showing correct retinal placements.

| Updates | 1 step | 4 steps | 16 steps | 64 steps | 256 steps | Surface placed |
|---:|---:|---:|---:|---:|---:|---:|
| 250 | 0.076 | 0.567 | 3.87 | 10.74 | 11.08 | 1.42% |
| 750 | 0.082 | 0.353 | 3.61 | 10.74 | 10.91 | 0.96% |
| 1,250 | 0.043 | 0.156 | 2.44 | 11.05 | 11.31 | 1.53% |
| 1,875 | 0.031 | 0.123 | 1.73 | 10.98 | 10.82 | 1.18% |
| 2,500 | 0.042 | 0.121 | 1.42 | 10.95 | 10.63 | 1.27% |

At 16 steps the final estimate improved by 2.45 m [2.40, 2.51] from update 250. At 256 it improved by 0.45 m [0.35, 0.54], including 0.19 m [0.15, 0.22] in the last interval. Long-range translation was still changing. Heading stayed near 90° and the difference in placement between first and last included zero. The trajectory cannot tell us where a full training would end. It does show why extrapolating the decreasing aggregate loss to a working map is unsafe.

Across the 48 small mazes, 256-step errors were 8.14 m for the learned estimate and 1.06 m for accumulated motion. Across the 48 large ones they were 13.12 m and 1.60 m. The [portable checks](verify_public.py) recompute these from the saved per-maze sums.

## Was the right patch simply missing?

The denoiser's sample included a qualifying older surface measurement for 26.45% of the 9,944 cells where one existed. That limits this implementation. In the [follow-up](offers.json), 5,678 cells received such a measurement on some of four independent draws and missed it on others. Mean squared colour error on the same targets was 0.0236695 with the measurement and 0.0236687 without. The reader made little use of those opportunities. Differing patches in the rest of each draw and the training-time sampling limitation remain possible contributors.

## What to discuss next

I would keep the shared-evidence principle and the question we put to the belief. I would not promote the current reader or expand the number of questions. The evidence shows selective and broad searches coexisting, plus meaningful short-range sensitivity to the reference. Neither produced a useful long-range estimate. This single combined run cannot isolate whether development was limited by the objective, the learned representation, the reading of that representation, or training duration.

My first discussion question is **should a prediction of high uncertainty reduce how strongly the agent learns the mean displacement?** About 19% of the reference draws were at least 256 steps old in expectation. Yet on the fitted head, the log score's mean positional derivative per metre was about 360 times larger at age one than at 256. This is a property of the output score, not a measured ratio of gradients on Mamba's weights. A future matched test could keep this forward path unchanged and separate learning the mean from calibrating its uncertainty, as the [existing pixel prediction](world17.py#L164-L168) already does. That test has not been run. Any future candidate would still have to beat the measured-motion baseline and improve the correct hidden relationships.

## Integrity

[Training receipt](training.json) · [Every update](trajectory.csv) · [Exposure checks](audit.json) · [Causal tests](guards.json) · [Known answers](judge_recovery.json) · [Numerical sensitivity](precision.json)

All 270 common parameter tensors outside the readers (16,079,230 scalar weights) began identically. The endpoint's saved data stream state matches AP1.6 exactly. The pilot used 2,560 world visits, with 16 of them partial. The eye remained in shadow, with 6,928 teaching sites and 55,072 crop scores. There were about 3 h 4 min of recorded updates, excluding checkpoint writes, the interruption and recomputed work. One out-of-range sampled patch stopped training on update 529. An upper bound repaired eight of 76.8 million scheduled draws without changing any valid draw. All 28 updates replayed from the step-500 checkpoint matched their earlier records exactly apart from resource timings. Details and the earlier deterministic replay fix are in the [method](METHOD.md#checks-and-provenance).

Reduced precision occasionally changed the direction of a nearly uniform heading distribution. The change in the mean primary translation error across the two calculation shapes was below a millimetre. Independent camera-coordinate scoring reproduced both primary physical errors. No canonical model file changed.
