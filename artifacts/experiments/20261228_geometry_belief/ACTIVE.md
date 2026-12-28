# When the original coordinates are completely unavailable

The successful temporal adjustment still reads a filed address and modifies it for the question. The small, controlled direct placement test with two hand-supplied cameras is stricter at query time, but does not yet require finding an overlap during a full journey. Is keeping a long continuous trajectory inside recurrent state technically feasible? Would success on the memory score demonstrate anything beyond that?

## Direct formulation

A camera observation provides egocentric rays. Its timestamp is a cue. Let x(t) be the current position relative to the start, from integrating the sensed motion, and the two components of current heading. No sensor identifier. Store a fast state G, initialized to zero, whose only update is

    G ← G + x(t) b(t)ᵀ

The k-dimensional code b(t) is shared across all walks. A single linear read before seeing the next image estimates an earlier location and facing as

    x̂(s) = x(t) + [G − x(t) sum(b(u), u ≤ t)ᵀ] b(s) .

Incoming motion into t is available. The sum of the dates is deterministic across mazes. This gives the same result for a constant camera and mitigates the unknown future-boundary bias in truncating a series. The date basis must include a constant. Use an orthonormal cosine series and a fitted temporal basis from the 240 unperturbed TRAIN trajectories. For the latter, remove the path mean per channel, scale the unit-heading channels by the previously used typical viewing distance and use the largest directions of the resulting training covariance on date indices. Give each route the same weight. This is a simple learned compression comparator. It cannot teach Mamba a new function by itself.

The two axes of the gauge must transform together and changing the initial north must not affect a query after undoing the change of frame. Check causality by changing the future. In the full-rank control every previous position must be recoverable from G. Keep heading uncertainty visible by measuring error in direction. There is no learner here to select salient landmarks. A success would show that **storage of a path** does not require an address per external encounter, and would not establish an understanding of layout.

## Question and test

Use the 96 DEV walks and the 96 held-out earlier probe and turn-intensive walks. Freeze the design before reading out any answer. Compare K=12, 64, 128, 256 and 512 (48 to 2,048 active trajectory scalars) and full rank with original filing, both under exact and degraded motion. Use 1,001 observations as before and both kinds of range. Keep every physically eligible ray in the agreed test. Ask for original camera centers and headings, placement in the current image, and loss versus supplying the same nominal pose from file.

Next, use **K=256** of each basis regardless of the results above. Test the entire information path. At every observation update obtain positions and directions of potential overlapping exposures from the current G. Choose the same number of older views according to their **recovered** geometry, query only their local ranges, image and time from the archive, compute the original signed comparison, and incorporate it into the separate 48-number active estimate with the previously trained weights and discount. Ask for location using both components of the active state. Use the same ten-coefficient calibration, both original fits, simulation precision, every eight steps, and the same clean and poor motion as the compact control. Do not consult the old ground-truth or odometry positions at any read outside the reference. This implements a static path component and a **learned revisable interpretation**. It does not make the denoiser reconstruct a new movie. Evaluate old-sample placement under the two range conditions. Report success or failure against both unconditional filing and a comparably corrected archive retaining all geometry.

The true source date chosen for the evaluation is supplied to every arm, as it is in the other *eligibility* tests. Choosing which two earlier views to use for **learning about drift** gets no such help. Test candidate identity in the full-rank control against the original. The objective is potential for a small spatial read to express a state's geometry. The active matrices are an isolated capability prototype. No weights in the real AP1.6 take part in the compression. A time basis tied to 1,001 dates is a poor permanent choice for a rover. Count its storage outside the recurrent state. Do not confuse the number of evolving entries with a model-size reduction.

No FINAL or additional GPU run. No position, heading label, map, visibility, class or navigation supervision for the new basis. Only the relative sensed motion on TRAIN. Hold the original file, camera intervention, and cue overlap results as separate controls.
