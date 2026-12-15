# Native forecast and fine-content test, authorized 2026-11-06

Written before native forecast results. Frozen F2/F3 checkpoint10 and their own
S1 readers, from PINS.json. No training, new candidate search, or F3 readout
modification. F3 evaluation must have completed and the GPU must be free.

## Fixed sources and independent source check

Primary cases are the two F3 source-gate passes, indices20 (skeleton ep17/t821)
and27 (zombie ep29/t197). Compare these SAME sources on both worlds; retain F2's
failed skeleton future-reader qualification. Do not swap in F2's other case.
Controls are ALL four originally selected F3-coarse-clear sources per primary
kind: zombie indices1/6/10/12, skeleton indices0/5/11/17. Selection uses no native
forecast and no new filters. All cases have a fixed one-step reachable-region
mask across both branches'32 simulator futures; assert that invariant.

Render32 NEW paired night-static keys per primary source (seed9110600+index),
independent of the source qualification. Report acquisition with the same
fine/TSP two-template readout and own S1 reader on all32. Native forecasts use
the first four keys unconditionally, not the four that look most favorable.
All qualification failures stay in the output. Controls use the original stored
source frame and exact replayed removed counterpart.

## Full-history native forecast

Real prefix0..t-1, S1's fixed uniform fixation seed, real actions/rewards/done.
The Mamba carry is propagated from reset. Context comprises seven preceding
percepts plus current t, at the checkpoint's inference context noise. Belief
conditioning of each context frame uses its PRE-observation prior. After
reading current evidence and a_t, next memory conditions the future sample.
The next query fixation is fixed[7,1] and never leaks future information.

Both worlds use the SAME16-step Euler/churn cascade recipe, all other settings
unchanged. Common random numbers across matched conditions and across worlds.
Batch16. Primary cases:64 draws per condition per source key. Controls:32 draws
per condition. Keep per-draw outcomes and probability scores, not just means.

Primary conditions, in this exact order:

0. present scene, focused crop, true fine content;
1. removed scene, focused crop, true fine content;
2. present scene, disjoint crop;
3. removed scene, disjoint crop;
4. same as0 but ONLY fine tokens replaced by the removed scene's focused fine;
5. same as1 but ONLY fine tokens replaced by the present scene's focused fine.

Controls use0/1 only. The six-condition comparison changes no weights.0vs4 and
5vs1 are the primary isolated fine-content contrasts.0vs2 and1vs3 describe
natural gaze sensitivity but include gaze/coverage changes. Current coarse
tokens and light are bitwise identical within each isolated fine contrast.
Context noise is common. Physical context K/V must be bitwise identical within
those contrasts; physical tokens cannot directly read the changed fine cache.
Consequently a physical forecast difference there must travel through the
changed belief/memory conditioning, not a direct fine-to-physical cache path.
Record embedding, predicted memory and full-carry differences; nonzero values
prove connectivity only, not semantic use or information sufficiency.

## Readings and interpretation

Event: selected kind anywhere in the fixed visible five-cell reachable region.
Score through each frozen checkpoint-specific S1 reader; show real-world event
and real-successor reader rates beside generated rates. The two instruments
are not assumed equally reliable, and generated OOD reader error is unknown.

Capability reference: mean generated present recall and removed specificity
over the four clear sources per kind, each separately >=.75, following the
earlier capability criterion. Show each source and case-bootstrap intervals;
boundary-exit probabilities remain visible (one skeleton control has true event
rate.71875). Do not discard fine interventions if this criterion fails: positive
effects remain observable, while a null cannot localize the fine pathway.

Fine contrasts: per case and render key, report present0-minus4 and removed
5-minus1 event-frequency differences, paired MC intervals, and underlying reader
probability changes. Pool no different kinds to hide a failure. These are two
selected situations with four source noise draws, not architecture replicates.
Fresh source confirmation is exploratory and no threshold is changed afterward.

If clear-reference forecasts fail, identify that the generator/conditioning
cannot express known evidence under these conditions, without blaming one
layer. If references work and isolated fine-content contrasts improve the
right event, demonstrate native fine use on these cases; this still does not
prove ideal coarse/history lacks the information or actor benefit. If references
work but fine contrasts are null, state the bounded native-use null and numeric
sensitivities; nonzero projections do not locate a unique cause. Never call
two floating-point vectors unequal proof of preserved semantic information.

## Mechanical checks and stop rules

Before full run: lineage checks, exact source replay, one-source GPU smoke,
single-call full-prefix reproducibility, duplicate-fine sham yielding identical memory
and samples, physical-cache equality, no outcome/target supplied to the model.
Any invariant failure stops the run; fix the instrument and preserve the failed
smoke log. No scientific parameter tuning, follow-up repairs or expanded search.
Pin this plan, new scripts, all reused implementation files and source artifacts.

### Mechanical correction after first smoke, before any native forecasts

Comparing128-token and256-token prefix chunks failed the proposed max.03 check:
RMS.0045733, max.0415463. This is a numerical-layout discrepancy, not missing
history. Preserve the failed log, original code, plan and pins in
`smoke_prefix_failure/`. Use S1's single causal full-prefix call instead of
arbitrary rechunking, with exact repeatability of outputs and carry as its
smoke check. No tolerance is loosened. All scientific sources, controls,
forecast draws and interpretation remain unchanged. The earlier CPU TSP
qualification used float32 reference recurrence; production-precision TSP is
re-read on the independent source keys in this stage.
