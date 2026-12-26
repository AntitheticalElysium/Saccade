# What does the maze's “long return” mean for an object?

The frozen judge defines fewer than 30 degrees of viewing difference versus another angle. Each long-return cell has a shared sighting of at least five of its nine sampled surface points some 65 or more steps ago, with none of those points visible in the intervening 64 steps. Seeing a different part of the same object could still reveal identity. Of the 11,349 long-return cells, 364 have at least five of the nine rays hitting an object. I have seen aggregate errors for the new checkpoint. Neither the earlier model’s matched scores nor any split by object has been inspected.

Use only recorded DEV segmentations for this extra diagnosis. For each current object pick the most frequent identity on its 7 by 7 image patch and verify using the ray-cast points. Count any sight of that object in the preceding 64 frames. Check both designs at both ages on this cohort, the comparable walls and floors, the angle groups and lower-depth-discrepancy cells. Include continued visibility as a countercheck. Compare pure-noise predictions separately. The new view is another real observation. With partially visible current signals and hidden targets here, success at drawing the object is different from a controller finding one out of view.

## Label check

All 230,345 scored cells match the frozen panel by recorded world, observation and cohort, including all 11,349 long returns in 96 mazes. The stored last complete sighting ranges from 65 to 922 steps ago (median 162). A different direction means the best covered earlier view was at least 30° away in the judge’s multi-ray measure.

Ground-truth geometry calls 364 of those returns majority-object patches. Independent 7×7 raster inspection finds object pixels in all 364. On the corresponding nine sample points the exact count matches in 358 and the majority criterion in 363. The small disagreement is consistent with image boundary rasterization. There are 288 cells from 83 mazes for which the identity really had no image pixels during the previous 64 observations. In 76 cells from 37 mazes a different part of that object was recently visible. The judge is still measuring surface recall correctly. It does not use object identity as its criterion. Among the remaining returns, 10,217 cells have zero object points and the rest are mixed. Pixel reconstruction of a large object can dominate average squared error even when those cells are few. Report results by cohort.

[Code](objects.py) · [Coverage](surface_coverage.json) · [Frozen definition](../20261223_maze_judge/panel.py#L101)

## 5,000 updates

| Long-unseen surface | Cells | New error / old error | Same ratio with direct place read off | Ratio from pure noise |
|---|---:|---:|---:|---:|
| Everything | 11,349 | **0.902 [0.880, 0.921]** | 0.975 | 0.892 |
| Other angle | 3,184 | **0.914 [0.876, 0.952]** | 0.957 | 0.909 |
| Floor with zero object samples | 4,517 | **0.812 [0.776, 0.850]** | 0.967 | 0.802 |
| Wall with zero object samples | 5,700 | **0.874 [0.838, 0.906]** | 0.945 | 0.852 |
| At least one object sample | 1,132 | 0.957 [0.927, 0.986] | 1.020 | 0.970 |
| Majority object | 364 | 0.986 [0.933, 1.037] | 1.018 | 1.009 |
| Majority object, no recent pixels of that identity | 288 | 0.991 [0.944, 1.038] | 1.014 | 1.016 |
| Majority object, requested by the recorded instruction | 215 | 0.991 [0.915, 1.072] | 1.037 | 1.010 |

The shaded information in a camera cell can be mixed. “At least one object” and “majority object” are overlapping cohorts. Among all 11,349 cells, the absolute reduction in total squared error attributable to floor and wall cohorts together is 81.66% (20.62% floor, 61.04% wall). The calculation sums count times mean error reduction before dividing by the overall reduction. The other 18.34% comes from cells with an object sample, including mixed edges. On the 288 strict majority-object cells, disabling the spatial route multiplies errors by 2.70 in the pilot and 2.64 in the earlier world. Objects do use this memory even though there is little difference in quality on these examples. [All split scores](object_2.json)

The relevant next question for navigation is whether an instruction can cause the motor to use the remembered position *while the object is absent*. A predictor drawing it correctly upon return performs a different job.
