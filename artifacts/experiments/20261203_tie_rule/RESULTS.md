# Should the aligned read route exact ties with the last 8 frames? Results (12-03)

**What was measured** (PLAN.md):
- **Weights and panel:** the four-store weights in the canonical code, on the evaluator's DEV panel. 2,080 requests
  from 34 episodes (of 48 drawn) scored at signal levels 0, 2, 4 and 6.
- **The two arms:** at each request only the target frame's read differs, strict (ties not routed) against inclusive
  (ties routed). The stores, the writes and the earlier frames' reads are the same in both.
- **The number:** the change in summed per-cell error (ramp-weighted over the levels), inclusive minus strict, with a
  95% episode-bootstrap interval. Negative favours routing ties.
- **Files:** `results.json` and `run/errors.npz`.

| Cells | Cells scored | Routing ties |
|---|---:|---:|
| All tie cells | 107,616 (52 per request) | **−2.0%** [−2.7, −1.4] |
| The matching recent sighting 1–4 frames back | 84,572 | −1.1% [−1.7, −0.6] |
| The matching recent sighting 5–8 frames back | 23,044 | **−4.8%** [−7.1, −2.4] |
| The store holds a glimpse there that no recent frame had | 20,980 | −1.4% [−2.7, −0.3] |
| The other tie cells | 86,636 | −2.2% [−2.8, −1.5] |
| The whole frame (periphery, glimpse, lighting) | | **−0.86%** [−1.3, −0.35] |

**What kind of cells they are:** almost all tie cells (106,178) show a place the previous frame showed. 768 are
recent returns, 670 are new by the simulator's labels, and none are archived.

## Readings against the plan's separating splits

- **Reach:**
  - **The gain from routing ties is about 4x larger** where the matching recent sighting is 5–8 frames back. That
    sighting is reachable only through both temporal layers. The two intervals don't overlap.
  - **This is what the information reading predicts:** the store supplies what the temporal attention holds only
    indirectly.
  - **A preference for the trained mix** would predict the same gain in both groups, which isn't what we see.
- **Fine detail:**
  - Tie cells where the store holds a glimpse the recent frames lacked gain −1.4%. The others gain −2.2%. The
    intervals overlap.
  - So this panel doesn't show the glimpse as what makes routing ties useful. In Classic at 3 × 3 acuity, earlier
    work also found the glimpse adds little. With a learned eye (AP1) this could change.
- **Caveat:** the checkpoint trained with roughly half the ties routed (by rounding), so neither pure rule is its
  training distribution. AP1 from scratch would learn with whichever rule is chosen.

**For the decision:** routing exact ties lowers the error at those cells and over the whole frame, and most where
the recent view is only indirectly in reach. The rule would read "a match at least as good as every sighting of the
last 8 frames". It is the user's call.
