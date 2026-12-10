# Pre-launch correction: preserve target-position and terminal exposure

2026-10-19, before implementation, smoke updates or world training. The initial fixed-suffix design is retired: terminal
endings are 7,501/19,789 of the 64-frame ledger, so always predicting frame 63 at native output position 14 would make that
position's terminal-target rate about 38%. This would amplify the known position cue. It is not an observed model result.

Instead draw FIT row r uniformly and start s uniformly from 0..48. Both arms predict the same native 16-frame window
r[s:s+16], with 15 targets. Short sees that window alone; long additionally sees r[0:s], so it has up to 63 observations at
the final prediction. Older rows reuse time index 0; the common suffix retains exactly the native indices 0..15. Evaluate
the long-trained model on full 63-observation versus reset15 histories as already registered.

For practical microbatching, each of the four B4 microbatches draws one common s and four independent rows. Marginal
row/start exposure is uniform; this within-microbatch start correlation is declared and identical in both arms. Rows,
starts, Gaussian and Gumbel streams are paired exactly within each seed. Effective batch, 15 targets per row, total target
budget, objective, schedule and all other controls are unchanged. Log actual context lengths/terminal exposure. This is a
mixed-length *observed-history* training test, not a fixed-63-only curriculum or extra self-fed training.

The uniform-start terminal rate at the final prediction is about .38/49 rather than .38. The original outcome study's
TRAIN head tape and inverse-sampling weights can now be reused at their original target coordinates; no endpoint-only
probe tape or terminal reweighting is invented. There have been no training results or optimization steps under the
retired fixed-suffix plan.
