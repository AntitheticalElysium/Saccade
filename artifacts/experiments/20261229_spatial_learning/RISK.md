# Can a belief recover confidence after a misleading observation?

The first joint continuation has a problem on accurate motion. At *the same inquiry on the same earlier notes*, ordinary filing wins by a wide margin. Position adjustments by themselves cost 3.7% on long returns, whereas the full estimate costs 27%. On average the ten largest increments account for over half the accumulated uncertainty on a clean thousand-step walk. At 256 steps the mean predicted scale is 10.9 cm, and the mean position error is 2.8 cm. These are developmental observations. They motivate the following tests. None replaces the existing pass marks.

## Why this can happen

The current earlier-to-present estimate sums positive uncertainty increments. It correctly cancels shared earlier errors, but once an increment is added, later evidence can never reduce the estimated variance across an interval containing that step. A single ambiguous view is qualitatively different from convincing evidence that a wheel really slipped. Under an independent process-noise model variance adds. With shared errors or a later encounter that constrains an earlier position it need not. Treating the dispersion parameter of a heavy-tailed distribution as if it were a fully specified physical covariance is another assumption.

[Mangelson et al.](https://robots.et.byu.edu/jmangelson/pubs/2020/mangelson2020tro.pdf) analyze correlations in relative pose and composition. [Wagstaff et al.](https://arxiv.org/abs/2203.07207) learn how to discount unreliable observations through their subsequent sensory consequences in a filter. [Heald et al.](https://www.nature.com/articles/s41586-021-04129-3) study inference about latent causes of sensorimotor experience. These are reasons to test the interpretation of accumulated evidence separately from permanently assigning each exposure an amount of variance. They do not prove that a sensor condition is constant or that log pooling is a model of the hippocampus.

One other concern is credit. [Seitzer et al.](https://arxiv.org/abs/2203.09168) and [Stirn et al.](https://proceedings.mlr.press/v206/stirn23a.html) describe interactions between the two parts of a heteroscedastic training objective. The latter's guarantee is for a specific modification of Gaussian training. It does not apply to our t likelihood and external image loss. A possible issue specific to our training is that a positive increment can harm predictions hundreds of steps later, while its gradient stops after the present chunk. Measure first, with actual histories.

## Hold the estimate and the entire fitted world fixed

Reconstruct the joint fit's state on the 24 TRAIN 20 walks with all three instruments. They were never used to update the world in these continuations. Fit a calibration from the **same recorded movements** as the main task. Use slots 0–15 to fit, 16–23 for checking. This is a bounded measurement of headroom. No maze or instrument indicator as input and no threshold by age or regime. No residual label, corrected position or future feature may leak into the actual prediction. Each calibration sees a scalar sequence only, and every query uses data through the preceding frame.

Let n count increments after s and before t. Compare variants of

    log scale² above the fixed floor = log n + offset + exponent × log pooled increments

- The original uses arithmetic pooling and (0, 1).
- First fit just an intercept, equivalent to one common temperature above the floor.
- Then also let the exponent learn. This tests whether weak and strong evidence have a different calibration.
- Then learn the pooling power between geometric and arithmetic. A geometric mean corresponds to averaging log evidence, robust to a few spikes but potentially dangerous across a real sensor failure. No epoch or segment chooser.
- One more comparison lets the log n slope depart from one. A sensor with a persistent gain error and an estimate supplied by a loop can produce opposite departures from simple diffusive scaling.
- Report use of only the elapsed length as an uninformative control.

Use a proper relative-motion t(4) score with the same floor of 0.0001 m². Give each measurement regime, walk and question equal weight, sampling 16 past dates uniformly per question in TRAIN. Report the likelihood, calibration, concentration and discrimination on the eight other walks. For a transfer measurement, keep the simplest variant within 0.01 nat of the best mean on those checks. Require mean improvement over unmodified with no more than 0.10 nat harm under any instrument. These are feasibility criteria. Keep the other original predictions unchanged. Evaluate the selected and reference read on the already used DEV mazes, including ordinary, return, recent, clean and the two additional fault types. Check if it generalizes to the change experiments. Preexisting long returns cannot reserve a fresh FINAL for us. The goal is to see whether too much harm remains to recommend any integrated version and identify why.

If no variant meets the training-domain criterion, keep the failure and still evaluate the best held-out log score as a diagnostic. A better physical uncertainty score can make the learned visual reader worse. The experiment must include both. Do not repeat a search for another transfer calibration on the development results. Use any subsequent proposal to test the indicated mechanism directly.
