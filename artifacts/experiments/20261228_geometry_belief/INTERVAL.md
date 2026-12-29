# Does reliability belong to the recorded interval?

The first mid-walk change exposed an important failure. When poor motion became accurate, old records from before the change could still need correction. Evidence filed after the change should often be left alone. On 1,705 returns whose latest eligible source and target were both later, we lost 10.12 points [6.81, 13.49] with image-estimated distance. The same walk gained 5.07 points [1.61, 8.87] on returns to earlier files. Restoring **all** trust on a single date is the wrong control. Here “after” means the latest eligible source, not necessarily the first time the agent had seen this place.

## Hypothesis before fitting

The relevant quantity is how much error could have accumulated **between** the question's two dates. Test it with a single nonnegative scalar per real step. Sum these increments. A difference between two prefix sums can discount motion that was already unreliable before either record was made. There is no switch detector, boundary label, map or privileged sensor identifier. The variable is learned by the same relative movement prediction loss. It is not assumed to be calibrated variance.

Inputs available to a local learner:

* Body — the reported motion and the preceding movement and command. A learned physical regularity could help on this simulator. It might exploit idiosyncratic determinism.
* View — discrepancy in color and distance when warping the two actual adjacent views under the reported movement. This has a path to generalization. Repetitive textures and lack of parallax limit it.
* Both — the above two streams together. Compare to a recency-only version that uses the mean of recent indicators for every old record. This dissociates what the agent can sense from how it assigns trust over time.

Use a small shared function with a positive output. Teach it by the error in the 12 relative movements already used in the time-indexed experiment. The response at time t can depend only on comparisons through t−1. No auxiliary reliability target. Use six hundred updates per fit if feasible. Single-date frozen temporal answer, original two starts and data order, stationary training conditions only. Select stopping by mean distance on TRAIN shard 20, require >=90% of the original distance gain on drifting cases. Preserve the original and the ten-number reliability read as baselines. Report false gains and costs.

Check all fixed conditions and the half-way switches on 136–137. To avoid selecting by the failure on the first two shards, freeze the choices, then use **138 and 139** with switches at 350 and 650, initial direction assigned independently of instrument and policy. These are recordings from the existing probe corpus. Hold the route, sensor noise seed, grade and size identical across readouts. A better switch result is meaningful only alongside stationary guards, the ability to correct older files after recovery, and tests of the instrument's own assumptions.
