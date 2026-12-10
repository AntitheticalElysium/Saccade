# Separate history access from representation allocation

The GRU32/one-bit implementation also fails its reference feasibility gate before
any objective comparisons or TEST access. All three outcome-only fits remain near
the action-conditioned prior. Their source and negative fits are preserved. This
rules out treating a negative comparison under either implementation as evidence
against the capability constraint. It does not identify a unique optimizer cause.

The actual separating question is what a learned compressed representation keeps
when historical evidence is available, rather than whether a new recurrent learner
can first discover a long-lived memory from sparse delayed supervision. Stop
varying recurrent learners. Use a fixed history buffer, processed by a conventional
learned attention-pooling encoder: shared frame MLP 12->32 tanh, scalar attention
score per frame, softmax across all supplied frames, weighted 32-vector, Linear32->2
terminal code. No state/cause labels, semantic frame selection, fixed cue attention,
positional cue index or exact inference is supplied. The encoder must learn what
to retrieve. The hard Gumbel one-bit terminal code and two decoder tables are
unchanged. All original arms, data, fitting budgets, matching, proper-score gate,
native training-only reference thresholds and endpoint definitions remain fixed.

This is **a representation experiment with access to a history buffer**, not a
demonstration of learned online recurrent persistence. Test32 tests retrieval under
twice as many distractor frames, not recurrent state extrapolation. It answers the
user's requested small representation proof-of-concept and leaves the separate
Mamba credit-assignment/persistence question unresolved. State this in the report.

There will be no further learner changes in this study. If this reference fails,
report the bounded failure rather than searching for an unregistered success.
Use `study_v3.py`, `runs_v3` and `reference_calibration_v3.json`; no existing source
or checkpoint is changed.
