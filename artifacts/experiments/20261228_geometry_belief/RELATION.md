# Learn a relationship between two observations

28 December, exploratory. A frozen agent has accessible past movement without reliable binding of an old object to a direction. Learning a correction as a function of the source time helps. The late-evidence diagnostic posed a harder problem. Once two objects were both gone, later evidence did not reliably improve the inferred distance between them relative to a snapshot at disappearance. Does the problem lie in asking for an offset to the present, in forgetting or in the evidence?

## One change to the question

Call the time code p, the agent's current two-by-24 field F, and two observation stamps s and t. A common adjustment can change both bearings while preserving their separation. The current scheme can change separation, but only the older timestamp names which part of memory should be modified. Instead, if the agent discovers that two past measurements disagree, let both timestamps be involved. Use the projected difference

    answer(s, t) = F (p(s) − p(t)) / √2

for writing and reading. Estimated world-frame points in the active interpretation are filed points plus F p(s) / √2. Subtracting the present camera's corresponding displacement gives the same answer. The archive stays intact. A new observation constrains a relationship. Only other relationships sharing structure should change. With F fixed the answers must reverse on exchange, vanish at identical stamps, and sum to zero around a closed triangle. This is a restriction on a translation field. It cannot enforce 3D consistency or solve rotation, moving objects or unknown correspondence.

This idea is related to [continuous trajectory inference](https://roboticsproceedings.org/rss10/p01.pdf) and [loop closure](https://borglab.github.io/gtsam/pose2slamexample/). Those are distinct methods with different objectives. [Garvert et al.](https://elifesciences.org/articles/17086) separated inferred relations from mere temporal proximity in humans. That is a reason to challenge our proxy. It does not identify chronological time with space or imply this equation was found in the brain.

## Matched comparison

Use exactly the two seeds, underlying visual discrepancies, data, chronology, 600 updates, learning rates, scale, 24-dimensional time codes, placement and hidden-object tests as in the prior temporal fit. Factorial design:

- Single date or difference of dates in the existing matrix.
- Same two questions in a small persistent 48-scalar control with no native input or attenuation. It has the same write and initial scheduling, with identical heads collapsible to one. Refit to give this explanation a fair opportunity.

For the direct contrast keep the first, uncalibrated read. Also fit the same read calibration for each case using only TRAIN and its selection shard. Use the same criterion. Relative-pose questions at different delays are formed with the time the query is actually made, including priors. No information from the future at any step. Verify exact agreement between the eight-step training recurrence and one-step evaluation under this change. If the two-date variant does better, test the early versus late estimate of the distance between two absent items, not only the locations relative to the present body. Require confirmation on the held-out sensor checks before treating any further change as useful. The existing end-to-end world run continues to measure the one-date arm as declared, independently of this result.
