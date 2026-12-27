# What replay changed for the location estimate

Follow-up to [the optical study](RESULTS.md). Claude's experiments were still developing. These checks use his actual on-disk predictions, archived before the next version and identified by SHA256 in [external.json](external.json). They are a secondary analysis, conditional on this particular trained agent. The twenty walks are **small** mazes only.

## A changing distribution of evidence

The first diagnostic trained on short corrupted stretches, then evaluated one step at a time. Later the reader learned partly on histories it created itself and worked in blocks of 64. The initial trust bias was also lowered. All of that changes the experiment. I therefore repeated the depth swap on the combined 4,000-update weights, with **2,048** samples and **24** visible cells, also keeping the original reader's initial test. No previous result is silently replaced.

I measured Saccade's geometry needs on the same starting points and random samples for each depth intervention. In this experiment the localizer had learned to use measured range, and the visual code came from a privileged checkpoint. Recovery with estimated range shows transfer of an existing computation. The test of the lesson from scratch is in [the separate CPU experiment](TEACH.md).

| Information at inference | Position error from step 200 | Old sightings within 25 cm |
|---|---:|---:|
| Count the noisy steps | 1.690 m | 6.84% |
| Original inputs | 0.500 m | 41.18% |
| Infer the fourth channel for appearance only | 0.500 m | 40.90% |
| Infer the points and their validity only | 0.663 m | 20.93% |
| Infer both | 0.674 m | 20.68% |
| Exact movement and exact input | 0.045 m | 95.01% |
| Exact movement but inferred depth | 0.214 m | 65.33% |

The additional 0.174 m [0.098, 0.255] of error with both inferred and −20.50 [−24.35, −16.61] percentage points of old alignment confirm the diagnosis at the second stage. It is the **placement and validity of surfaces** that matter most in both comparisons. The later agent is much more tolerant than the earlier one, but several factors changed. This test uses the summed version of the multi-cell update before Claude's additional normalization. [Reproduction](latest.py) · [Results](transfer-4000-2048-24.json)

In an extension with both absolute and relative pose unavailable, I drove this same frozen reader from command-based estimates and their own learned depth. No sensor was supplied. Mean anchored position error fell from 2.59 to 1.60 m after one shared unit conversion for reporting. Old alignment went from 22.4% to 28.6%. With video alone the error fell from 14.34 to 11.01 m and old alignment was only 0.31%. Neither is a camera-only end-to-end result. The optical estimators were trained independently and this particular location reader had benefited from measured geometry during its original training.

## Separate two notions of success

Claude's full-size walks with measured geometry supply a strong test of what is in the stored state. I used **two** independent scores. The first measures mean error in the initial frame of reference. The second reprojects earlier samples onto genuinely unseen returns from the frozen panel. I used the newest source that was physically eligible under exact geometry. I evaluated the new camera from the previous live pose plus the sensed step, before the new image could correct it.

| Condition | Anchored error | Newest sample in right cell before seeing | Coverage of the reported 95% circle |
|---|---:|---:|---:|
| Original sum across cells | .719 m | 44.8% | 44.9% |
| Rescale the contribution of correlated cells | .547 m | 47.7% | 53.1% |
| Same with clean steps | .033 m | 95.5% | 91.4% |
| Same with another surface's visual code | .671 m | 40.6% | 52.6% |
| Only recent history for correction | 1.416 m | 23.8% | 79.8% |
| Refresh every 16 steps | .414 m | 46.6% | 56.5% |
| Two retrospective refinements | .469 m | 57.7% | 31.9% |

The short refresh helped anchor the walk but gave no clear improvement at re-addressing the right old surface. With two retrospective refinements, the improvement at addressing the right evidence was **10.01 points [5.10, 14.71]** relative to the normalized 64-step walk. It came at a considerable cost to calibration. I preserved the history as recorded when each question was asked. Letting the last smoothed trajectory retrospectively rewrite every decision would use later evidence. [Independent address computation](external.py) · [Scores and source hashes](external.json)

The comparison with shuffled visual codes costs 7.07 points [3.80, 10.42] and the recent-only comparison costs 23.89 [17.69, 29.26]. They cannot be added together. The first shows that appearance participates in registration. The second asks whether older evidence matters. The diagnostic can still use real 3D shape under a visual shuffle. An ideal past made from true poses gave .212 m in the separate [gauge test](gauge-both-exact-own-old-poor-truemap.json). That is evidence that uncertainty in *what was stored* limits how well an accurate new view can help.

The map can be useful even when the entire reference frame has drifted. Conversely, registering an internally distorted map very confidently does not make it true. No replay result here demonstrates accurate uncertainty, learning the world model online through those revised coordinates, or vision-only deployment. It supports preserving a distinction between the sensory facts in each row and how we interpret where they were observed. I would keep the observations and allow a revisable view of their relative placement, with its own confidence and a causal audit.

## Recheck on 24 different mazes

I then scored the 12 smaller and 12 larger mazes in the later `fresh` panel. They have different recorded geometry, step errors and draws. There were 2,455 physically eligible returning surfaces. This is another subset of DEV, not FINAL. Here the experiments used 12 current cells and 2,048 earlier samples, which changes the reliability of even the baseline. I used the actual command history, positions at filing time, and each walk's seed for the simulated local instrument.

| Condition | Newest address, small | Large | Pooled | Anchored error | Within nominal 95% |
|---|---:|---:|---:|---:|---:|
| Count steps | 26.0% | 14.2% | 20.4% | 1.77 m | 20.3% |
| Online read | 49.1% | 24.7% | 37.6% | .70 m | 83.0% |
| Two randomly placed retrospective updates | 57.1% | 35.2% | 46.8% | .65 m | 58.2% |
| Two recent retrospective updates | 60.7% | 33.2% | 47.8% | .64 m | 59.8% |

The gains over an online read were **9.2 [5.2, 13.9] and 10.2 [7.8, 12.4] points**. A control retaining the live agent trajectory but addressing the original versions of its old entries reached 43.4% and 43.7%. Thus part of the measured gain is associated with the new live trajectory, part with where old evidence was subsequently placed. That comparison does not causally separate the two during learning, since the estimated trajectory itself could already depend on those changes. The lower coverage of the nominal confidence region repeats. I would test replay as occasional refinement of **poses attached to sensory evidence**, and keep the raw observations unchanged. The agent must not count the same episode as new independent information. A fixed two replays per stretch is not yet justified, particularly given the compute goal. [New scores](fresh.json)

## The lower-cost option

After this analysis, the design moved to only re-estimating the path of the last one or two completed blocks. There is no second read of the old experiences. I extended the audit to the new outputs using exactly the same denominator. Re-running the first four conditions reproduced every original number.

| Condition | Small | Large | Newest, pooled | Gain over online | Anchored error | Within nominal 95% |
|---|---:|---:|---:|---:|---:|---:|
| Only back through the last 64 | 54.3% | 29.4% | 42.6% | +5.0 [2.4, 7.5] | .713 m | 78.2% |
| Back through the last 128 | 55.4% | 31.5% | 44.2% | +6.6 [4.1, 9.0] | .724 m | 75.3% |

One hundred and twenty-eight recovers much of the address gain at less cost to calibration than asking again. It does not improve absolute anchoring. Updating the last two segments can still cost time. Claude's Python `carried_back` is a serial reference. A cheap batched implementation is possible. When two successive windows overlap, use the **original filtered inputs** each time, as in the study. Using previously smoothed beliefs as new independent observations would count evidence twice. Use these two extra tags in [external.py](external.py) alongside its original four fresh tags, `both-exact-own-old-poor-rows2048-cells12-late1-fresh` and `both-exact-own-old-poor-rows2048-cells12-late2-fresh`.
