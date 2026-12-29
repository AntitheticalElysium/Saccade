# Do the two visual corrections actually complement each other?

[Mechanism and run recommendation](DESIGN.md) · [Earlier trials](RESULTS.md) · [Four-way comparison](crossed.py) · [24 earlier walks](all_routes.json) · [Other 72](all_routes72.json)

![The two sources of visual evidence tested separately and together](two_updates.png)

An image can answer two different questions. Did I travel as far as the instrument suggests? Where am I relative to things I saw before? The first compares the two most recent views. The second compares current surfaces with older experiences. The extra signed correction is taken just after receiving a real view. Neither response can improve the forecast retroactively.

The learner is the same untrained start fitted for 524,288 observations. It did not have the extra scale or signed adjustment controlling its experience during training. For this replay the scale comes from the world's last completed block of motion forecasts and a fit to independent simulated disturbances in TRAIN. Changes to the [motion summary](EVENT.md) let a blocked stream carry forward prior information when it learns little about gain. The [sign](SLOPE.md) comes from a single derivative of the same short optical loss used to learn distances. The range model, the three Mamba reads and all camera and prediction weights remain fixed. The camera and map are **live** in each arm, so a change can accumulate. The eye uses a common uniform tape.

## Drift, 72 further walks

| Given to the location calculation | Newest usable sighting | At least one usable sighting | Average drift |
|---|---:|---:|---:|
| Just the movement instrument | 16.77% | 34.72% | 1.962 m |
| Also correct travel from the image pair | 20.32% | 40.39% | 1.630 m |
| Instead correct the estimate against earlier places | 20.16% | 43.33% | 1.428 m |
| Both corrections | **25.05%** | **50.63%** | **1.170 m** |
| Both, old colors displaced one cell | 24.70% | 49.61% | 1.223 m |
| Both, other maze's location evidence | 17.55% | 33.37% | 2.333 m |

The question is whether an old 3D sample lands in the correct cell of the arriving image, using the predicted camera that was available before seeing it. The judge identifies eligible samples independently. It asks only about genuine returns after at least 65 steps out of sight. In the second group there are 7,489 such returns with usable old samples. Drift averages steps 200–1,000 after aligning only the initial frame. The [source selection](../20261228_sensed_place/RESULTS.md#4-what-that-means-for-shared-memory) accounts for cases where even perfect geometry lacked a useful old cell center.

- Against counting steps, both gave **+8.28 points [7.04, 9.59]** on the newest eligible sighting and **+15.92 [13.60, 18.36]** when any eligible observation counted. They reduced mean position error in 69 of 72 walks. Against correcting only travel they gained 4.73 points, and against only the map, 4.89. There is a case for keeping both signals in an evaluation, even though a three-dimensional memory still misses many opportunities.
- The gain carried over to the world's answer. The noise-weighted denoising error at the returning cells fell **2.03% [1.47, 2.58]** and ordinary G1 fell 0.72% [0.65, 0.81] relative to the same learner counting steps. This is latent prediction, not screen accuracy or a trained navigation result. On the first 24, the placement effect was +7.70 [5.53, 9.86] and the returning error fell 2.03% [0.98, 3.14].
- Exchanging the map *only for the location question* removes 7.50 [5.76, 9.26] points of the newest-source result. Moving the old color codes while leaving surface geometry in place removes only 0.35 [−0.16, 0.85]. This second manipulation leaves structure and neighboring colors in the signal. It hurts the pose and G1 slightly but is weak evidence for discriminating individual landmarks by appearance. The ordinary denoiser still sees its own memory in both interventions.
- With accurate movement the reference hit 69.65% and both corrections reached 67.65%. The 2.00 point difference [1.47, 2.56] is an actual **cost** within the original five-point tolerance. The average clean movement error rose to 14.35 cm. There was no detectable clean G1 advantage. The largest clean error at any step was 0.68 m here and 0.94 m on the original panel. The impaired instrument still allowed errors above six metres on this second panel, and above seven on the first. The operational [95% ellipse](pilotprotectedslope72_paired.json) was too small under drift.

The uncertainty intervals resample whole mazes. These are linked investigations, with many comparisons on DEV and a single trained world. The 72 provide different walks from the first 24, but these walks were used in earlier diagnostics. No claim depends on treating them as an untouched final examination. See [when to activate](DURING.md) before considering any change to training.

## Biological interpretation

The experimenters in rats manipulated the apparent motion of visual patterns without fixing a specific location. They measured a change in the spatial scale that partially persisted after the moving patterns were gone. That result separates the influence of optic flow from recognizing a landmark. [Madhav et al., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11563580/) A later simultaneous recording found closely matched recalibration of place and head-direction signals during locomotion, with a different result for head scanning during immobility. [Current Biology, 2026](https://pubmed.ncbi.nlm.nih.gov/41850282/) This gives a reason to distinguish evidence about how the body moves from evidence about where it is, and to consider which motions are informative.

The motion-weighted test was motivated by the failure near a wall. The biology is an independent analogy. No claim is made that neurons compute our derivative or update cadence. In particular, a correct **one-step** adjustment in our experiment does not demonstrate persistence after removal of the visual evidence. The stored global pose can change because an earlier step changed. To show enduring recalibration would require a matched path after removing the visual cue and a change in *subsequent inferred steps*.

## How difficult are the bigger mazes?

The same 72 include two equal-sized groups, checked against the independent panel's recorded maze widths. These are descriptive breakdowns of the same measurement.

| Width | Eligible returns | Count | With both | Effect in points | Returning-cell loss |
|---|---:|---:|---:|---:|---:|
| 9 | 4,171 | 20.45% | 29.99% | +9.54 [7.97, 11.23] | −2.33% |
| 15 | 3,318 | 12.15% | 18.84% | +6.69 [4.77, 8.73] | −1.63% |

Improvement was positive in all four bins of elapsed steps since the newest usable observation. The 464 samples separated by over 512 steps rose from 5.82% to 20.04%. These are different surfaces at different intervals, so higher percentage gains at a particular delay do not imply that the same memory improves with age. The large-maze result puts the absolute capability in perspective. Even among samples that could be projected under perfect geometry, the latest old view still usually misses the cell. [Size and delay](size.json) · [Script](size.py)
