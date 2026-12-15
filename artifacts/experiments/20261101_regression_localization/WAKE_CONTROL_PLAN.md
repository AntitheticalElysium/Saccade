# Deterministic wake-up localization, declared before its predictions are inspected

Simulator source `craftax_classic/game_logic.py:1238-1252`: an already sleeping player with energy >=9 wakes and
unlocks WAKE_UP (an earlier mob attack can also wake them and unlock it). In the first 200 dev episodes there are
168 such pre-outcome contexts in 168 episodes, before the achievement was unlocked. Verify their actual labels
and membership of the actor-interface's full achievement pool before using any model prediction.

Restrict D1's already uniformly sampled WAKE_UP cohort to these pre-state conditions. If all input-defined cases
unlock in the recorded data, and all are in the uncapped achievement pool, this is an input-defined cohort with
an outcome-independent random cap, not uncertain-outcome success selection. Record retained/available coverage.
If that verification fails, retain the analysis as descriptive only. No model output is used for selection.

Report native real/generated reward probabilities, exact death marginals and observed net reward >.5. Achievement
unlock and net reward still differ when damage/death offsets reward. Use episode-cluster intervals. Split by both
the prior and next real-frame light >=.7 (no renderer static), versus dark examples. A bright deficit rules out
immediate night static being necessary in those examples, not training-time interference from noisy examples.

Apply the same subset to every declared timeline checkpoint, completed sampler arm, and D2 refit. The same head
changing its probability on generated inputs is not direct evidence that the visual sleep state is correct.
