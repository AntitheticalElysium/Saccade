# Review of the strictly-past fine route

1. Complete the 2-by-2 crop by belief intervention on the trained
   3,000-update checkpoint, using the original 48 DEV episodes,
   source fixations, t+1 first-call target and common noise. Add
   paired output displacement so use can be distinguished from
   mean error reduction. Keep later true frames out of the query.
2. Fit a diagnostic per-cell reader of the next coarse target, with
   true coarse history through t, known action and the blurred
   belief common to both arms. Provide fine vs blurred raw earlier
   crop tokens as the extra input. Train on the same 96 episodes,
   choose by the same 16 validation episodes, and score the
   independent 48 DEV episodes from the predictive-eye bank.
   The tested target excludes all real t+1 inputs. Labels only select
   evaluation strata. This is a lower bound on accessible predictive
   evidence, with no claim about Bayes-optimal accuracy.
3. Compare with the already-measured fast fine-record route and,
   where available, the bounded look-head comparison using native
   outcome and prediction scores. Read the actual fixed-gaze control.
   These tests have different interventions and do not rank the
   architectures at matched training.

After reproducing the original paired branch, also turn the whole
past-glimpse mask off at the trained weights. This checks the
contribution of having the earlier glimpse keys available, which
is separate from their fine-over-blur contribution. This toggle
also changes attention normalization. For the largest sleep-
transition result, check which cells were in the crop, replace
one row at a time with its blur, and rescore with sixteen other
common first-call noise draws.
