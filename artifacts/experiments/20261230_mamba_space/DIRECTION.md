# Did the learner get the direction right and just miss the size?

An unsuccessful correction can still contain directional information. The inherited and restarted models have reached their first DEV reading. Both have smaller 256-step errors with the recurrent state than after disrupting it, yet both are less accurate than simply using the reported displacement. Before seeing the doubled state or fully new worlds, isolate this question for all fits, keeping those early results in view. This is an observational decomposition. It does not add a learnable scale.

At each of the existing 256-step measurement questions fix the target correction e in meters and take the actual estimated displacement change c. Report the decrease in Euclidean error for the original c, and separately for one quarter and half of c. On nonzero e, the initial rate at which changing the estimated displacement saves error is the scalar product of c and the unit vector along e. Convexity of the norm gives

    ||e|| − ||e − a c|| ≤ a c · (e / ||e||)   for a ≥ 0.

When e is zero the one-sided rate is −||c||. Thus the mean of the positive parts of these projections bounds even the most favorable choice of an individual weight between zero and one for each observation. The mean projection bounds what a *common* shrinkage can do. A positive projection does not guarantee an improvement at any particular nonzero scale. Also report the realized upper bound with a privileged scalar chosen separately on the line segment for each question. These bounds do not limit changing direction, learning nonlinear interactions or emergence at another budget.

Compare the real direction against (1) the same estimate from another walk of the same size and impairment, in matched body axes and time, (2) the estimate for the same trajectory with intact motion, interpreted as an analyst-only control, and (3) taking the neural activation for one percept alone. Older controls only have some of these. Which direction is the history contributing? Is the actual error large because the model has a good idea of the correction but overshoots, or is there almost no directional relationship? Keep movement, correct placement and forecast results primary. Recompute the original native scores from the vectors and verify agreement. Use whole-walk paired intervals with the same 96 worlds. No fitted decoder or checkpoint selection is allowed.

## Short world restarts

Values are centimeters per 256-step question on severe drift. The second column gives the mean size of the proposed change. The third gives its component toward the answer, the upper bound for any common multiplicative reduction up to the original size when that component is positive. The last column allows one weight in [0,1] per question **chosen with the reference answer**. It is not a model output.

| Trained estimate | Change norm | Toward actual error | Actual gain | Perfect individual rescaling |
|---|---:|---:|---:|---:|
| [Earlier direct](direction_study-direct.json) | 14.77 | +0.02 [−0.29,0.32] | −0.77 | 4.32 |
| [Mature, new optimizer](direction_restart-warm.json) | 17.94 | +0.39 [0.07,0.70] | −0.86 | 5.27 |
| [New belief](direction_restart-reset.json) | 11.95 | +0.06 [−0.17,0.29] | −0.47 | 3.55 |
| [Twice the state](direction_restart-large.json) | 16.97 | +0.001 [−0.31,0.30] | −1.01 | 4.91 |
| [Earlier combined](direction_study-joint.json) | 46.48 | +29.06 [26.37,31.82] | +21.05 | 26.69 |
| [Earlier local](direction_study-local.json) | 44.48 | +27.29 | +19.79 | 25.34 |

The direct estimates move by 12–18 cm without much alignment to the error. This remains true on the milder instrument. The mature core with a new optimizer has a small positive directional component on severe drift and a 0.61 [0.33,0.90] cm advantage in that component over an estimate from another walk. That is evidence of a trace of usable information. Even knowing in hindsight how much to scale each proposed direction could not deliver the gain from the original small update. Resetting a state can make a bad estimate worse still. Compare against unaltered measurement before attributing practical value to that contrast.
