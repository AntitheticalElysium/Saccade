# Reproducing the decision and diagnostic checks

Use the project checkout at e85549e8, the AP1 world-1 checkpoints 6, 7 and 10, both S1 histories, the two stopped-at-checkpoint-7 challenger folders from the eye study, the original support-v2 archive and S0 labels. The world and trained eye stay unchanged on disk. The release comparison loads the two candidates from ~/.cache/saccade_eye_finetune. The previous study's untracked fit and packed prefix files are needed for the motion coordinates and closed interaction. See [AW1 readouts](../20261216_aw1_readouts/REPRODUCE.md) and [distant action memory](../20261216_ap1_stability/REPRODUCE.md). For stale-state checks, use the provided rows in diagnostic_rows.npz if the scratch source has expired. Frontier code imports the stored-data renderer for diagnostics and the earlier CPU Mamba reference for actual interaction. No modifications are required to the renderer, model, or trainer.

Run from the repository root with a fresh experiment scratch folder if rebuilding. Completed files under run/ are intentionally reused. The canonical source and engine state are shared, with isolated outputs. The CPU and GPU jobs were overlapped. The code below is a serial recipe to prevent GPU collisions. GPU peaks for the real-corpus readout stage stayed under 3.6 GiB. CPU timings depend on other jobs.

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE JAX_PLATFORMS=cpu
export MAMBA_DETERMINISTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
study=artifacts.experiments.20261216_prospective_choice
run_prospective_cpu() {
    count="$1"
    module="$2"
    shift 2
    CUDA_VISIBLE_DEVICES="" MKL_NUM_THREADS="$count" OMP_NUM_THREADS="$count" nice -n 10 .venv/bin/python -B -u -m "$study.$module" "$@"
}
run_prospective_gpu() {
    module="$1"
    shift
    MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -B -u -m "$study.$module" "$@"
}
run_prospective_gpu reward_gpu --smoke
run_prospective_gpu reward_gpu
run_prospective_gpu passes
run_prospective_cpu 1 review
run_prospective_cpu 1 panels
run_prospective_cpu 2 engine valid train dev
run_prospective_gpu encode 4 check
run_prospective_gpu encode 4 valid train dev
run_prospective_cpu 3 decide --smoke
run_prospective_cpu 5 decide
run_prospective_cpu 3 passive --valid
run_prospective_cpu 2 judge --lock
run_prospective_cpu 4 judge
run_prospective_cpu 3 passive
run_prospective_cpu 1 robust
run_prospective_cpu 2 attribution
run_prospective_cpu 4 aligned
run_prospective_cpu 2 where
run_prospective_cpu 1 example
run_prospective_cpu 1 example --plot
run_prospective_cpu 2 closed --check
run_prospective_cpu 2 closed
run_prospective_cpu 1 closed --stats
run_prospective_cpu 2 closed --aligned --check
run_prospective_cpu 2 closed --aligned
run_prospective_cpu 1 closed --aligned --stats
run_prospective_gpu eye
run_prospective_cpu 1 eye_stats
run_prospective_gpu danger
run_prospective_gpu longer --check
run_prospective_gpu longer
run_prospective_gpu longer --night --check
run_prospective_gpu longer --night
run_prospective_cpu 1 where --repeat
run_prospective_cpu 1 verify
run_prospective_cpu 1 plot
```

## Methods and input boundaries

- **panels.py / engine.py** choose starts, then replay every actual game from the initial seed and all its real commands. Require the stored location, next position, reward and termination to agree before branching. The game continues on common random keys across proposed plans. Discount by 0.997 and censor after the first death. The eight proposals are fixed by the evaluator. Uniform sampling includes inactive situations. Conditional groups use evaluator information only. The training and calibration games are disjoint subsets of TRAIN.
- **encode.py** replays the entire recorded prefix from reset on the deployment eye tape for DEV and the logged v3521 acquisition tape for TRAIN. A chunked causal solve supplies read-only queries at proposed poses. Audit its present-pose result against the native computation. In a separate counterfactual overwrite the current command and later observations, locations and feedback. Corrected belief, primary sensory features and prior record were unchanged. Maximum recalled feature difference was below 0.00005 in the prospective bank, consistent with GPU rounding. The native present read agreed within 0.00014 in the smoke. The state at the queried time does not see later writes. [Numerical check](encoder_check.json)
- **decide.py / judge.py** learn motion and reward consequences of each plan under matched budgets. Inputs exclude evaluator masks, actual game outcomes and future controls. The motor coordinate extracted by causal replacement in the previous study is reused. Both controls see the entire visible route. The current-store baseline also sees present retrieval. For the memory query treatment the only new inputs are prospective reads and support. The primary two-site scorer and initial attention scorer receive two site-support flags. **aligned.py** independently removes all hand-selected contact sites, lookup flags and indexed route observations. Both arms in that pair use a whole projected current view. The treatment also sees a queried archive field, including a support bit at each cell. Three fits use the same seeds and training order. The last exercise is secondary. The training loss is the mean squared error of centered plan scores plus 0.25 times the absolute-level squared error, 0.5 times per-step reward MSE, and 0.1 times movement Brier score. AdamW at 0.001, step size 128 examples, 22 epochs maximum and patience 5. Checkpoint selection uses the centered MSE on separate calibration games.
- **passive.py** fits its own immediate outcome predictor and sensory translator from real TRAIN history only. The frozen location code supplies alignment. The empirical motion vocabulary enumerates move/stay possibilities. At missing or off-screen sites the visible reference falls back to a learned missing-evidence estimate for reward and 0.5 for movement. The memory branch may recover evidence from the earlier store. Ties are scored by fractional choice. The true replay outcomes exist only in assessment.
- **attribution.py / robust.py** re-evaluate the same saved evidence with controlled substitutions. First-movement sensitivity uses matched follow-through choices. For the secondary combination, fit ridge on action-centered standardized predictions on ordinary calibration starts. Its value on DEV is separate from individual head performance.
- **closed.py** uses the actual renderer, measured body translation, enrolled learned eye, corrected recurrent belief, previous record, and the original four stores. It restores real histories from reset and discards the recorded first action at the cut, verifying a reconstructed pre-command belief. An action only affects later evidence by going through the real engine. Every fifth step the controller scores the offers on its own observations, executes a plan and acquires all five intervening observations. The repeat smoke requires identical action, reward, gaze, movement and termination across two traversals. The first probe used three CPU threads for batches 0–13 and two after an interrupted shell, and resumed from completed batches in two partitions (0/2 and 1/2). This CPU backend may round slightly differently with another thread count.
- **reward_gpu.py** uses the native CUDA kernel in fresh interpreters and explicitly avoids the local CPU Mamba override. **passes.py** captures raw outputs through the original instrumented GPU harness in a separate directory. **review.py** verifies the CPU report's rates and fits the clustered regression. **danger.py** computes marginal probabilities instead of a single sampled occurrence. **eye.py** contains the canonical release evaluation from 33054f64, extended to carry the two extra candidates on identical tapes. **eye_stats.py** computes the retrospective rule separately. It never applies any release.
- **verify.py** recomputes primary returns directly from simulator outcomes including an additional 10,000-sample game bootstrap, checks the live action tapes, reproduces the matched control arithmetic and the eye aggregates, then saves the compact receipts. Ordinal arrays in paired.npz are per seed. Names beginning with choice_ are argmax indices. Packed ties_ masks over the final axis identify equal maxima where fractional tie accounting matters.

## Corrections retained

The first opportunity census queried a history index without the timestamp. A zero-opportunity sanity check caught it before any simulator branching. Adding the timestamp recovered the expected overlap, and all original ordinary rows were verified identical. The first passive report and the initial DEV report each attempted a non-finite oracle statistic for excluded, no-option rows in the restricted slice. The JSON write failed. Explicit handling for those excluded rows fixed the statistic. Predictions and ordinary scores were saved unchanged. The independent arithmetic check initially took only the first tied passive prediction. The protocol averages ties. Its corrected fractional tie computation matches the original passive results. The first repeated-play worker exited with status 143 after 14 of 48 batches and resumed without re-running completed games. No reason for that signal was established.

### Additional native-GPU study after the short live trial

Run `run_prospective_gpu longer --check` then `run_prospective_gpu longer`, then `run_prospective_gpu longer --night --check` and `run_prospective_gpu longer --night`. These use real observations from reset through step 64 or 176, independent fresh post-cut simulator keys, and exactly the fitted readouts above. The GPU version computes the corrected belief from the observation token before asking for an action. The previous commanded post-state is carried through the Mamba recurrence every step. A smoke comparison repeats the store controller under identical keys.


The first night trial completed the first 16 games then exceeded GPU memory on the next group. Views of the final S4D slices retained both original sequences during the next initialization. The corrected script keeps only the final slices and discards completed group references. With an existing first group, add `--verify-first` to require identical results before proceeding. No game, batch size, environment key or model was changed. The original danger comparison repeated only changed rows in the intervention and used the original full batch as the unedited reference. Differences of up to 0.00474 appeared even when looks coincided. The final script reruns both on the identical sub-batch and requires equal forecasts on all identical looks. One matched pass exited with status 143 and was repeated from the start with unchanged inputs.

Two night groups (starting at sorted offsets 192 and 208) failed exact RGB equality between a newly rendered JAX batch and the stored image. The deviations were two and one intensity components respectively, each differing by one out of 255. Every saved S0 state field was checked exactly across both groups, including the map patch, body, inventory, entities, cooldowns and achievements. The original recorded pixels were always fed at the cut. The renderer check now requires at most unit intensity differences on a bounded number of channels, with full S0 characteristic equality on any such batch. No state was dropped. The GPU peak stabilized at 3.68 GiB. The dusk evaluation resumed at the first incomplete batch with identical deterministic keys.

The primary raw table in paired.npz has one row per start with the ordinary or enriched indicator in rows[:,2]. Tapes and choices retain their plan indices. The auxiliary archive diagnostic_rows.npz includes the per-site sampler labels, masked detections, historical inputs for the stale audit, matched CUDA reward forecasts, the exact outcome probabilities and per-episode sums from the eye comparisons. It can be read without loading any training checkpoint. Source-input and archive digests are in [verified.json](verified.json).
