# Plain PI evaluation — complete

User priority: assess existing **plain PI** for future imagination training, with D as control. PI_ENTER is excluded. No world/encoder/actor training or architecture change. Diagnostic outcome readouts alone are fitted.

Completed: source/data audit; fixed FIT/CAL/AUDIT episode splits inside world TRAIN;40,960 cached contexts across all splits; frozen D/PI1/PI2 belief extraction; real successor and15-frame context encoding;14 joint readers plus6 reward-only controls; TRAIN-only continuation calibration; reader/math checks. Each fit used2,000 updates. All caps/choices were fixed before DEV forecast scoring. Context and reward-control amendments explain the pre-scoring changes.

All3 models completed200/200 roots. `evaluation_complete.json`, `scores.json`, `integrity.json` and `postprocessing_complete.json` all report complete. The earlier exec session24623 stopped at PI1 root130; source-verified stateless resumption preserved completed work. See `RESUME_NOTE.md`. Both transient user services have finished. No further training or evaluation is queued by this assay.

The final score contains D and both PI checkpoints and is marked `complete:true`. All371 unique source/data hashes across51 records pass. World/readout digests, original manuscripts and tracked sources are unchanged. Earlier partial summaries are superseded by this complete score; original raw computation and failed-wrapper evidence remain preserved.

Final assessment: `REPORT.md`, with the inspected scientific figure in the output root. Primary successor-based native outcome adaptation gives poor PI H16 action choices and reverses delayed SLEEP risk. The shared predictive continuation control recovers much of the choice quality and improves probability error, without a measured PI decision advantage over D. Actual actor improvement remains untested. The report proposes one bounded actor pilot with a continuation-interface control; it launches nothing.

Evidence root: `artifacts/eda/pi_outcome_evaluation_v1`. Existing NOTEBOOK/WHITEBOARD and previous experiments remain unchanged. The historical failed wrappers and resource smoke are documented in EXECUTION.md; successful cached features were reused.
