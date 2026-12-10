# Frozen 31-observation memory control

2026-10-19. Follow-up selected after both frozen localization diagnostics completed. No world/encoder training in this
control. The existing native window does not determine the measured hunger/thirst phase schedules, and the full belief
probe recovers only modest drink discrimination. Question: does the existing PI backbone expose more predictive resource
information when supplied older real history, or will longer-context training be needed? D is a reference; both plain PI
seeds are primary. No PI_ENTER, simulator modifications or actor training.

Reuse exactly the 5,193 TRAIN draws, episode partitions, targets, sampling weights, current-token/action anchors and CPU
ridge hyperparameters from the completed accessibility test. Extract local HUD belief plus action belief with up to 31
true observations. Choose requested history length uniformly from 16..31 with a fixed CPU generator, truncate only where
the 64-frame cached window has fewer past frames. Save each actual length before model inference. A matched short-history
control receives the same history-length one-hot as a readout input. This guards the known position/length artifact.
Use the uncompressed 512-dimensional belief interface at every stage; the earlier PCA control discarded consequence cues.
FIT-only standardization, inverse-sampling weights and lambda=1e-3*weighted sample mass remain fixed; CAL unused.

The frozen world's learned time table has 16 rows. For this *explicit inference extrapolation*, keep the latest 15
observations and dummy future at their exact native indices 0..15; older observations reuse row 0. No parameter, carry
equation or model file changes. The 15-observation implementation must reproduce the original input embedding and cached
belief exactly. There is no claim that this aliasing is an optimal time representation, or that a negative result rules
out long-context training.

Evaluation reuses the actual 32-frame panel. At each of 16 local forecasts, long history uses all available real frames
from panel index 0 through the current state (16..31 observations), while short uses the matched native 15. Add a
same-length control that replaces older-than-15 observations by the first native observation; fit its own identical CPU
readout on that same control in TRAIN. This controls added computation/time-table exposure, but remains a synthetic
history, so it is not an information-theoretic ceiling. The last 15 observations, outgoing actions and target are identical.
Check H1 future-dummy causality, zero BN, eval mode and unchanged checkpoint/module digests. Short DEV beliefs are reused
from the all-real cache; input parity is checked explicitly on a frozen batch.

Primary: paired episode-bootstrap differences in drink/food decrement AUROC, AP and graded delta MSE, with fixed
length-specific and clock-identifiable strata. Health and inventory gains are guards. Report raw event counts and
readout positive/copy controls. Older-history benefit must exceed both short and same-length synthetic controls and be
carried by the real-context phase-resolvable strata to support the proposed memory mechanism. No tuning on DEV. Pool
AUROC is not within-root action value, and better probe accuracy is not a repaired stochastic world.

If negative, distinguish inference extrapolation and readout limits from a long-context training failure. If positive,
test native generation and matched training separately rather than declaring memory solved from probes. The subsequent
training question, if needed, is matched continuation on the same targets/data/budget with short versus long context and
a same-weights reset-history evaluation. That design will be registered independently before training.
