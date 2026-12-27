# Does accounting for sensor uncertainty protect accurate movements?

The first cue experiment demonstrated that the recurrent judge can use the command discrepancy and still fail the 5-point movement guard. The next comparison isolates what the *filter* does when its motion prediction is nearly certain. It asks a separable question: should the observed cue change the estimate of uncertainty that acts on visual evidence?

1. Replay the learned, reliable-instrument, inferred-range reader as fitted. Vary the covariance attributed to motion (times 1, 0.1, 0.01 and 0.001), in both the propagation and the post-view increment, and start with the same factor on the initial covariance. Do it across both disrupted and precise motion. This sensitivity test is a diagnostic, not a rule for setting the multiplier from labels. Never alter the visual key, number of reads or smoothing. Check the original factor 1 matches.
2. Train on the original recorded movements, with the original perturbation family and the same schedule, letting the error in observed motion relative to the frozen command expectation enter the forecast of motion variance. This is a cue observable after executing the command but before seeing the image in this instrumented case. Disagreement cannot be supplied on videos where either input is missing. Do not tell the learner how much either instrument is wrong. Use the same score and clean limit as before. Test a wrong expected step. Scores on this panel are exploratory. A large drop under foreign cues alone cannot support adoption.
3. Protect against selecting a single unusually good fit. If a learned intervention meets both requirements, repeat its comparison on another seed or on distinct walks, including intermediate noise. Make the original degraded-reference fit visible whatever the result. No path with access to synthetic noise labels belongs to the learner.

## Result on the original 24

With a constant multiplier the same reader went from 27.7 to 20.9, 18.1 and 17.5% as the variance was divided by 10, 100 and 1,000. Precise movement improved from 61.6 to 69.0, 69.9 and 70.1%. Reducing the variance for everyone would buy safety by losing much of the correction. The nominal uncertainty in impaired cases became implausibly low, covering the position in just 4.97%, 0.45% and 0.06% of cases at those three settings.

I let each reported short step influence the variance **before comparing it with memory**. The [small conditional read](precision.py) sees signed and unsigned command discrepancies and their cumulative mean magnitude so far in the learner's current segment. It starts with the original variance unchanged and receives no label for sensor quality. The loss, examples, priors and training cost are matched to the earlier comparison. The activation of an independent expectation could eventually come from the agent itself. This version uses the frozen, optically trained movement diagnostic.

- With impaired motion the score rose by 8.15 points [5.59, 11.04] to **25.66%**. Anchored position error fell from 1.770 to 0.899 m.
- With accurate motion the cost was 3.38 points [2.24, 4.52] and mean position error was .102 m. The earlier control lost 8.92 points.
- Versus the control there was a trade-off. Clean addressed returns improved by 5.54 points [3.76, 7.56] and impaired returns fell by 2.08 [−4.37, 0.35]. Impaired position error rose by 5.72 cm [1.88, 9.94]. Coverage with drift was only 67.7% for the nominal 95% ring. Do not mistake accuracy for good calibration.
- Replacing predicted movement with a same-size foreign trace collapsed scores to 17.56 and 43.95%. Shifting appearance with the correct command trace left 24.93%. The specificity of appearance in the address score is unresolved on this set. The system still has estimated shape under an appearance shift.

[Scores](matched-variance.json) · [comparison](versus-reliable-variance.json) · [zero-change check and alternatives](versus-reliable-q0-q1-q2-q3.json)

## Confirmation before running it

On a disjoint subset of 72 remaining DEV mazes (36 small and 36 large), evaluate the existing pair and a second pair with seed 922. This is new for this particular test. Earlier optical diagnostics involved the whole DEV panel. Neither use of DEV makes these unseen by the study as a whole. No FINAL data. Use the same sources of movement as before, plus an intermediate impairment with half of all three amplitudes. Keep the original model, no retuning, same 1,000 updates and same 128-step backward extension. Report the result for both fits and maze-paired averages, plus what is lost by moving the appearance one cell with the geometry intact.

For confirmation require a positive improvement on impaired motion against counting and less than 5 points of harm to precise sensing in both fits. Treat a 95% paired interval past a limit or a negative result on the intermediate condition as a concern. Test that the learned variance improves clean movement against its matched control. Do not rescue a miss by selecting from the constants. No permanent rule, curriculum or detector follows from this small-reader test.
