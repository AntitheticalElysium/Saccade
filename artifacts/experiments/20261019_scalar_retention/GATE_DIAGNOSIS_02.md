# Bounded post-failure diagnosis,2026-10-19

User asks whether the cause is diagnosed, whether proceeding is justified, or
whether to prefer a simpler objective. The previous stopped study remains stopped.
No fitting, new reference family, new simulator roots, model training, actor,
automation, or changes to original source/checkpoints are authorized by this
diagnostic. All new evidence goes in `gate_diagnosis_02`.

Two unresolved explanations can be tested cheaply with the fixed data/models:

1. Does inference reproduction error change the history-gate conclusion? Recompute
   frozen PI features only for the89 CAL roots, both parents and conditions, with
   the recorded BF16/extraction shapes/settings. Apply the already fitted final
   heads to original and refreshed features. Compare both against saved predictions,
   and report the same episode-grouped history-risk interval. No head update,
   qualification change, checkpoint selection or replay is performed. GPU inference
   hard cap120seconds, no automatic extension.
2. Does an aggregate gate hide transferable sparse history skill? Using only FIT
   OOF predictions, rank scalar H4/local, H4/spatial and H1-H4/temporal functions
   by positive full-history improvement over latest-only, divided by fixed V.
   Freeze the highest10percent of these functions (exclude nonpositive gains),
   then report their gain on CAL. One fixed fraction, no search over masks, scales,
   positions or horizons. This is a post hoc diagnostic with already opened CAL,
   not a preregistered confirmation or permission to reverse the original gate.
   Compare every result with the full-bank aggregate. Do not inspect DEV/AUDIT
   for selection or score any native outcome to choose this subset.

Regardless of these results, do not automatically expand the reference or matrix
complexity. A positive subset can diagnose cancellation in the gate but does not
prove useful/native historical information or objective efficacy. Unchanged failed
gates under refreshed inference falsify numerical reproduction as a sufficient
explanation for the failure; they need not identify its exact low-level cause.
