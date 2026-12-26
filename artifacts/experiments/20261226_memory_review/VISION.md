# Is the improvement in the camera or in the read?

The original tests compare reconstructed colors in a shared space. That is a much better cross-model measure than comparing latent distances on independently learned codes. It still combines perception, representation, prediction, retrieval and the separate decoding probe. A result on a body predicting the next picture under real observation history is not a long self-fed rollout.

There are three useful comparisons, each answering a different question.

* **Relative error on returns.** For the same cells, how well does the system as trained do? This is the original decision rule.
* **Relative to recent cells.** Is the improvement on returns larger than the improvement on things that are already in view? I independently reproduced the comparison Claude added to the draft, using only worlds contributing to the particular cohort. Current cells also use memory. The two cohorts can have different mixtures of color, occlusion and difficulty. Subtracting their trends assumes that a change in the non-memory system would affect both proportionally.
* **Relative to disabling the spatial read.** Keep the evaluated cells and compare how much the two systems depend on the route. Comparing *changes* across arms avoids treating gain on the same input without direct retrieval as evidence for a better reader. Disabling a read is an artificial intervention, and the new Mamba can still carry information supplied by the same store. None of the three identifies what training a second, otherwise equivalent agent would have achieved.

## Why these sometimes appear to disagree

For each cohort the “raw” ratio is new error divided by older error. Every other column divides that ratio by the corresponding ratio for the control. Values below one favor the pilot on that comparison. The final column uses both controls. It compares the memory interaction on returns with the memory interaction on recent cells. It is an additional descriptive check, outside the plan.

| 5,000 updates | Raw | Relative to recent | Relative to read off | Both controls |
|---|---:|---:|---:|---:|
| Craftax unchanged, same life | 0.875 | 0.953 | 0.977 | 0.927 |
| Craftax revised, all lives | 0.892 | 0.971 | 0.842 | 0.800 |
| Craftax revised within a life | **0.757** | **0.824** | **0.712** | **0.676** |
| Craftax unchanged, earlier life | 1.083 | 1.176 | 1.178 | 1.108 |
| Maze long returns, all | 0.902 | 1.038 | 0.925 | 0.938 |
| Maze same direction | 0.896 | 1.031 | 0.914 | 0.927 |
| Maze different direction | 0.914 | 1.052 | 0.955 | 0.969 |

In mazes the pilot improves 13.1% on recent cells and 9.8% on long returns. The recent-cell comparison therefore puts returns 3.8% behind. When the spatial route is removed, however, almost all the advantage on recent cells remains, whereas the 9.8% on long returns falls to 2.5%. The relative interaction for all returns is **0.925 [0.902, 0.946]**. Even after comparison with the same interaction on recent cells it is **0.938 [0.913, 0.961]**. The old route multiplies return error by 2.28 when removed and the new one by 2.47. Together these results support a real, useful spatial route in a stronger overall visual system at this checkpoint. There is no need to attribute the whole improvement to better memory. [Walls, floors and targets](OBJECTS.md)

On Craftax at 2,500 updates the raw error is **26.0% higher** on unchanged, same-life returns. With the spatial route off the difference is −0.6%. Measuring relative to recently seen cells alone gives +4.4%. Since that group is also worse in the early pilot, normalizing by it conceals an early change in how much the old-place signal helps. At 5,000 updates both systems benefit by a factor of about 30 from the spatial input on these cells. Most of the pilot’s advantage here is present with direct access denied.

The cleanest positive case is revising a place after seeing it change within a life. At 5,000, even starting from pure noise gives a raw ratio of 0.786 [0.669, 0.925]. Pooling in changed places from an earlier life gives 1.018 [0.910, 1.129] from pure noise, so the scope of the claim matters. There are only 79 cases in the rarest-evidence subset with fewer than 5% new sightings. The remaining cross-life issue has a highly specific [interaction with illumination and resetting](LIGHT.md).

[All numerical endpoints](COMPARISON.md) · [Additional calculation](adjacent.py) · [Craftax](relative_craftax.json) · [Maze](relative_maze.json)

## Matched earlier camera checkpoint

At 2,500 updates the maze comparison also favors the previous world. On the **same** 11,349 long returns, error is 3.8% higher [1.9, 5.7]. On the 8,165 returns with a similar direction the ratio is 1.037. On the 3,184 at another angle it is 1.039. With direct spatial queries disabled the overall ratio is 1.034, giving a relative interaction of 1.004 [0.985, 1.023]. At this age the pilot has not gained an overall advantage in how much it benefits from this route. The later gain at 5,000 updates is visible even in the pass starting from pure noise. The earlier pure-noise ratio was 1.064 and the later one 0.892.

Together with the two Craftax measurements, this clears the agreed failure rule of over 5% worse at **both** checkpoints on the primary categories. The earlier Craftax loss is important to preserve in the record, and some category intervals remain wide. Passing this rule is a reason to continue investigating the algorithm. It is not a statistical equivalence result or proof of a durable lead.
