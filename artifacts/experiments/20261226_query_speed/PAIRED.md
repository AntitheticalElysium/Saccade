# Does complete retrieval fix the opposing-instruction test?

The complete-ledger study found 46.56% teacher agreement on the 2,337 old-memory moments in its two-window panel, versus 46.94% for the ordinary 5,120-sample approximation. Its full-information reference is the *same* learned motor. The sampling changes could still be concentrated on cases where the instruction must change behavior. Test that possibility on [the earlier legal assignments](../20261226_memory_review/CONSISTENT.md).

Reproduce exactly the archived 386 hidden-goal pairs from ten distinct mazes at update 5,000. Inspect the same full goal histories up to the point their rewards first differ. Require every command in the archived 8,192-draw control to reproduce before interpreting the other arms. Compare 5,120 ordinary offers, complete retrieval with the training calibration, and complete retrieval with the exam calibration. The latter changes only the prior for the empty answer. Report accuracy under both instructions, switching, preference for the right command and paired changes by maze. This follow-up is motivated by the opportunity count. It does not test Claude's ongoing continuation or train a policy.

## Result

| Offer | Both commands right, of 386 | Different commands | Both right difference vs exam in points, interval over mazes |
|---|---:|---:|---:|
| Archived judge, 8,192 | 17 | 62 | 0 |
| Training, 5,120 | 15 | 64 | −0.52 [−1.19, 0.00] |
| Every prior cell, empty choice calibrated to 5,120 | 16 | 65 | −0.26 [−1.81, 1.13] |
| Every prior cell, empty choice calibrated to 8,192 | 15 | 63 | −0.52 [−2.03, 0.59] |

All 772 reference decisions reproduced. Training could still benefit from a different estimator. At fixed weights, serving every cell to this policy does not rescue the missing response to the instruction. The history sample is small and already examined. [Measurements](paired_full.json) · [Reproduction](paired_full.py)
