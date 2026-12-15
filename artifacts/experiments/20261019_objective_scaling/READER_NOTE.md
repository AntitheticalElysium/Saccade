# Post hoc frozen localization, after primary TEST analysis

Primary results are complete. Native forecasts fail with63 static distractors,
while controls recover much of average Brier but not event discrimination. This
does not identify information erasure versus a native-readout failure. To avoid
making that inference from native output alone, fit one fixed linear diagnostic
reader to each frozen final state, plus the three untrained random-model states
with static64 inputs. No world/model/encoder optimization or source changes.

Use8192 TRAIN episodes, TEST32768 independent episodes. Standardize GRU features
on the reader FIT episodes only. Three independent logistic outputs predict
current hidden bit, episode regime and next OBSERVED bit.500 full-batch Adam
steps, lr .03, L2=.001, fixed initialization and no TEST/model/regularization
selection. Same procedure/capacity for every model. The labels are privileged
diagnostic supervision, explicitly not part of the original world objective.

Report native versus diagnostic future forecast, regime/state accessibility and
event ranking. Better reader performance establishes recoverable information at
that capacity. A failed linear reader cannot establish destruction or failure of
every nonlinear reader. This exploratory localization does not alter the original
primary endpoints, training protocol, budgets or conclusions about native use.
