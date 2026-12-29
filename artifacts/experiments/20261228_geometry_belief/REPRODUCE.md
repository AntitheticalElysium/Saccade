# Reproducing the spatial study

The tracked outputs are summary JSONs and analysis code. The larger paired predictions, episode activations and transient inputs live under the ignored `run/` beside them. The commands below are the dependency order for an empty, isolated output tree. Several steps deliberately reuse finished shards. On this working copy run only the required part. Do not mix older caches from different revisions. No launch, modification of AP1.6, evaluation on FINAL, GPU, live agent or internet data are required.

Run from the repo root. The analysis used Python 3.12.12, PyTorch 2.13.0, NumPy 2.1.0, SciPy 1.18.0 and the installed mamba-ssm 2.3.2.post1. The unrounded CPU expression for the last layer is the one already used in AW1.6. It is a reference calculation, not a claim of GPU bit identity. Each of my computational workers ran at niceness 18 or 19 in its own memory-limited scope, with one CPU math thread. The full evaluation takes hours. Use separate scratch space per study.

## Inputs

- Staged [AP1.6 package](../20261227_ap16_mazes/PLAN.md) and [AW1.6 CPU stand-ins](../20261228_aw16_motor/processor.py). The code checks the exact package, source digests of the core files, checkpoint frame count and manifest. The reference is `artifacts/saccade_ap16_maze/p1_world1/ckpt_02.pt`. Its SHA-256 is `825770f424ad60c31cc2af1b319fb705b3885bfbc798bbb02c32baf82474c5f3`. Use numbered closed files only. The later targeted repeat uses checkpoint 5.
- Recorded mazes under `artifacts/maze_v2`. The independent judge's recorder under `~/.cache/saccade_runs/20261223_maze_judge` supplies material assignments and diagnostic geometry. The tested 1,001 observations are 1,000 steps of physical play. The interventions use the same movement and gaze for each pair. TRAIN 10–19 supplies the 240 fitting walks. TRAIN 20 supplies 24 stopping walks. DEV 2–5 supplies 96 evaluation walks. Shards 130–131 turn in place often. Probe shards 140–141, 136–137, 138–139 and 132–133 have distinct prespecified roles. Reusing DEV for exploration limits statistical claims.
- [The prior optical model](../20261228_sensed_place/RESULTS.md) in its original `run/noisy_2401_2400.pt` and the same study's `run/eligible.npz` camera panel. The local RGB range reader checkpoint has SHA-256 `74b3eb57e13d2c43d335da4aee5d48e1b7c5a6c7dc6978ba1e0cc65b89d9b74f`. A comparison with RGB estimates alone in the alignment does not strip the original belief of its range channel.
- The existing isolated Memory Maze simulator environment is used only for visual interventions and ray visibility. The code requires Mesa software rendering. The device index in the example was verified on this host after limiting vendors to Mesa. Confirm the extension identifies a software renderer on other systems. Keep the original and alternative camera images out of the gradients.

```sh
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2
p=.venv/bin/python
d=artifacts/experiments/20261228_geometry_belief
mkdir -p "$d/run"
simulator_cpu() {
    env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 \
        __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
        GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1 MESA_LOADER_DRIVER_OVERRIDE=llvmpipe \
        "$HOME/.cache/sims/memory-maze-venv/bin/python" -u "$@"
}
```

## Existing representation and time alignment

```sh
"$p" "$d/survey.py"
"$p" "$d/opportunity.py"
"$p" "$d/native.py" 2 all
"$p" "$d/decode.py" test
"$p" "$d/decode.py" 2
"$p" "$d/readout.py" 2
"$p" "$d/inside.py" all
"$p" "$d/retina.py"
"$p" "$d/stored.py" cache
"$p" "$d/stored.py" fit
"$p" "$d/further.py" sketch phase both
"$p" "$d/further.py" report
"$p" "$d/trajectory.py" collect
"$p" "$d/trajectory.py" path narrow denied fresh
"$p" "$d/compare.py"
"$p" "$d/panel.py"
simulator_cpu "$d/recolour.py"
"$p" "$d/twins.py"
"$p" "$d/paired_state.py" one sketch belief without input
"$p" "$d/twins_positive.py"
"$p" "$d/paired_state.py"
```

The original branch of the twin evaluation reproduces the saved ordinary classifications before scoring the alternative. The two rows of the intervention are paired by (shard, slot, timestamp, colors). The strict subset has unchanged prompt history and no change to any pixel for at least 65 frames.

```sh
for snapshot in 2 5
do
    "$p" "$d/all_state.py" "$snapshot"
    "$p" "$d/matrix_read.py" "$snapshot"
done
```

## Which computation can preserve a relationship?

```sh
"$p" "$d/cohort.py"
"$p" "$d/alignment.py"
"$p" "$d/evidence.py"
"$p" "$d/deck.py"
"$p" "$d/binding.py" conditional direct common
"$p" "$d/verify.py"
"$p" "$d/assay.py" conditional direct common
"$p" "$d/assay.py" report conditional direct common
"$p" "$d/carrier.py"
"$p" "$d/carrier_eval.py" 120 271
"$p" "$d/carrier_eval.py" report
"$p" "$d/overlap.py"
"$p" "$d/many.py"
```

The stored upper-layer input and the start state of each trial come from the fixed prefix. The next comparison is shown only once. The continuous inference experiments receive neither a second copy of a current state nor an oracle matching pair. The conditional experiment uses the filed position at query. The direct one has only a cue. Both receive a favorable pairing at update time. Evaluate the corresponding continuous experiment before considering deployment.

## Continuous inference and additional panels

```sh
"$p" "$d/walk_data.py"
"$p" "$d/walk.py" verify
"$p" "$d/walk.py"
"$p" "$d/trajectory_data.py"
"$p" "$d/confidence.py"
"$p" "$d/confidence_eval.py" verify
"$p" "$d/confidence_eval.py"
"$p" "$d/attribution.py"
simulator_cpu "$d/transfer_panel.py"
"$p" "$d/transfer.py" prepare
"$p" "$d/transfer.py" probe turns
"$p" "$d/reliability.py" fit dev probe turns
"$p" "$d/trust.py" fit dev probe turns
"$p" "$d/example_cases.py"
simulator_cpu "$d/last_panel.py"
"$p" "$d/instrument_check.py" prepare
"$p" "$d/instrument_check.py" grade
"$p" "$d/hidden_sensory.py"
"$p" "$d/hidden.py"
"$p" "$d/relation.py" train calibrate
"$p" "$d/relation_eval.py" dev probe turns sensor
"$p" "$d/landmarks.py" dev prepare probe turns both
```

`transfer_panel.py` uses the independent long-return criterion of the original judge on the turn-intensive walks as well as the normal probe walks. The previously saved turns-only panel measures recent returns and cannot stand in for this. The fresh camera panel and all products of this command are written under this study's output tree.

## Sensor reliability and what changes after a switch

```sh
"$p" "$d/interval_data.py"
"$p" "$d/interval_fit.py"
"$p" "$d/interval_eval.py" dev sensor probe turns
"$p" "$d/exposure.py" prepare train sensor dev probe turns
simulator_cpu "$d/last_panel.py" confirmation
"$p" "$d/interval_eval.py" prepare extra
"$p" "$d/exposure.py" extra
"$p" "$d/resurvey.py" prepare grade
"$p" "$d/interval_density.py" train auc sensor dev extra
"$p" "$d/faults.py"
simulator_cpu "$d/factor_panel.py"
"$p" "$d/factor_training.py" prepare train sensor extra dev faults prepare_further confirm
```

Percentile intervals use paired resampling of complete walks, preserving the repeated questions in each one. We average the two fits first. These intervals describe variation between walks for this world, conditional on the fitted procedures. They do not give between-world training variance, correct for sequential design changes or guarantee transfer to different sensors.

## Full world and abstention

```sh
g++ -std=c++17 -fPIC -shared -O3 -ffp-contract=off -fopenmp-simd -march=native \
    "$d/segment.cpp" -o "$d/run/segment.so"
"$p" "$d/world.py" colors
"$p" "$d/world.py" proof
"$p" "$d/world_fast.py"
"$p" "$d/segments.py"
"$p" "$d/world_extra.py" check
"$p" "$d/forecast.py" 0
"$p" "$d/forecast.py" 1
"$p" "$d/world_extra.py" -1
"$p" "$d/abstain.py" smoke
"$p" "$d/abstain.py"
"$p" "$d/forecast_score.py" 96
"$p" "$d/world_metrics.py" 10 96
```

Two workers can run the first five conditions on disjoint walks. The supplementary worker and the abstention control have independent destinations. Each completed walk is saved atomically. The main scripts verify the source and the fit identity before reusing their own files. The combined scorer checks that all their common source hashes agree. A changed source or activation cache requires an independent destination.

The TRAIN-only full-size original CPU draw exceeded its isolated 4,200 MiB ceiling after computing the history. The streaming version shares the identical preceding frames across the eight signal levels. A CPU reduction works one camera-cell candidate set at a time. [Checks](world_check.json) · [Prefix reuse](world_speed.json) · [CPU numerical comparison](segments.json) · [Calibrated and separate estimates](extra_check.json). The new mechanism is an inference experiment. This establishes neither trainer cost nor a resumable optimization for a deployed checkpoint.

## Longer sensor test and the spatial origin

```sh
"$p" "$d/reference.py"
simulator_cpu "$d/optical_check.py"
simulator_cpu "$d/long_collect.py"
"$p" "$d/long_read.py"
```

The first command changes only the coordinates of the issue posed to a learned estimate. The new walks use the existing software renderer and physical recording player, with seeds independent of the scored corpus. See [camera calibration](LONG.md) for the failed initial check. The summary for the longer estimate is separate from the world forecast result.

## Which interval does the new evidence constrain?

```sh
"$p" "$d/bridges.py"
"$p" "$d/vector_information.py"
"$p" "$d/spatial_update.py" smoke
"$p" "$d/spatial_update.py"
"$p" "$d/spatial_test.py" verify dev transfer switch
"$p" "$d/spatial_test.py" prepare fresh
```

The first two calculations use known physical alignment, including the motion sensor recovery date, to evaluate available evidence. The latter two programs learn only from relative movement. They have no object loss. Identity assignment of an earlier report for the diagnostic questions uses a separate fixed supervised reader. The two unseen probe shards are 134–135.

## Does the read belong in the answer?

```sh
"$p" "$d/admission_build.py"
"$p" "$d/admission.py" verify
"$p" "$d/admission.py" first
"$p" "$d/admission_score.py" first
```

The diagnostic code specializes the original CPU reduction in memory and writes a separate local library. Neither the earlier forecasts nor the training job loads this library. This program will not run a replication by itself. The [decision rule](ADMISSION.md) specifies when to repeat the last two commands with `other` in place of `first`. Keep the first 24 paired walks separate from the 72 replication walks.

## Denial of filed addresses and the source of a signed comparison

```sh
"$p" "$d/active.py" check dev extra
"$p" "$d/student_vectors.py" train
"$p" "$d/score_vectors.py" dev extra switch
```

[The direct state](ACTIVE.md) learns a shared linear basis from TRAIN displacements and compares it to a fixed basis. Its trajectory diagnostic is separate from training the alignment update. The [exposure test](VECTOR.md) uses unchanged real sensor streams and the same neural architecture, optimizer and input count in its two new fits. Earlier source pairs selected during training were unusually informative. The exposure test uses the pairs the learner actually finds.

The comparison on the later checkpoint uses `ckpt_05.pt` at 12,800,000 frames. Its SHA-256 is `b80403828e2058184f3a42917d1790285308ecfcc974ea2b8bdeadff20f9a798`. The 20% and 50% matrix extraction jobs both use the same uniform fixation tapes and verify the staged source and the data manifest before inference.

The eight fits had already closed when the estimator's first evaluation hit a NumPy indexing error between the walk and time axes. [score_vectors.py](score_vectors.py) corrects just those two reads. The rerun checked every fit against its unchanged source. The correctly trained checkpoints and the independent controls were retained.

```sh
"$p" "$d/which_axis.py" dev extra
"$p" "$d/heading.py" dev extra
"$p" "$d/audit.py" 2 5 long full
```

The first two isolate loss of location from loss of facing. The audit recomputes the paired object decisions, the selected cells in each actual forecast and the unweighted episode counts from the original data, outside the scoring implementation. It checks source, checkpoint and renderer signatures. `screen` in place of `full` validates just the initial 24 after generating that intermediate score file with `world_metrics.py 10 24` when exactly 24 were complete.

## Change a real barrier

```sh
"$p" "$d/opening.py"
simulator_cpu "$d/door_render.py" 10-8 10-18
"$p" "$d/door_belief.py" check
"$p" "$d/door_score.py" trial
simulator_cpu "$d/door_render.py" dev
"$p" "$d/door_score.py" census
"$p" "$d/door_belief.py" dev
"$p" "$d/door_score.py" report
```

The arena alteration stays in each independent software simulator. Only the single opening is changed in the generated layout. `available` instead of `dev` in the belief check scores the already rendered subset, leaving finished games alone. The final census and report require all 96 simulations to be present. See [the protocol](DOOR.md) for the gap and exclusions.

## Identify a weak intervention signal

```sh
"$p" "$d/hint.py"
simulator_cpu "$d/hint_cases.py" make render
"$p" "$d/hint_decoder.py"
"$p" "$d/trace_swap.py" check
"$p" "$d/trace_sanity.py"
"$p" "$d/trace_swap.py" all
"$p" "$d/trace_score.py"
```

Giving the decoder two histories is privileged. [The first test](HINT.md) compares signs by leaving one entire maze out. [The replication](HINT_REPEAT.md) fits on the original 24 DEV histories once, then checks the same decoder without refitting on new color exchanges. The latter test also crosses the three sources of an activation. The two DEV control examples in `trace_sanity.py` are a numerical check using cases in the fit. Their in-sample accuracies must not be reported as generalization. For the 19 questions the new prefix-only replay reproduces the old half-precision state projections to 1.2 × 10⁻¹², and recombining identical input paths reproduces the original block exactly. [Values](trace_sanity.json).

## Fixed prior notes

```sh
"$p" "$d/same_records.py"
"$p" "$d/same_score.py"
```

[These controls](SAME_RECORDS.md) need the original poor-motion predictions, including the 24 initial probability-weighted recordings. Each control checks the byte digest of the entire historical store across readouts. The read-only comparisons do not choose a new fit, change an existing file in the 72-walk test or alter a running agent.

## Address versus archive content

```sh
"$p" "$d/door_geometry.py"
"$p" "$d/barrier_coverage.py"
MPLCONFIGDIR="$d/run/mpl" "$p" "$d/barrier_plot.py"
```

The figure uses the real images of the two held interventions with the largest changed wall footprint in the first returning frame, ordered by changed area. Nothing shown as a sensor image is synthesized by a display reader. The quantitative comparison uses the actual forecasts in their original latent space.

## Execution and integrity

Three low-priority CPU workers received SIGTERM during the investigation. I did not find an out-of-memory report in the relevant journal interval and could not establish the cause. The AP1.6 training service remained active with zero restarts. The same-history worker had nine of 24 complete pairs, the address-only comparison had none, and the additional confidence reader had 18 completed arm files. Completed numerical files are published by rename, so a restart checks and skips them before continuing. Failed temporary output is never a score. I restarted the same-history and address comparison in sequence.

The final optional helper `admission_tail.py` is for sharing the same 72-walk job with an available CPU core. It walks the final 24 from the other end and yields to the forward worker with a three-maze buffer. It calls the same code and writes the same checksummed files. It does not train, change the protocol or choose cases based on results. The ordinary `admission.py other` on its own suffices for reproduction.

```sh
"$p" "$d/check_admission.py" first other
```

This independent reduction checks the selected times, labels and decoder floor and recomputes the relative error on every panel, also giving the median, number of improved walks and leave-one-out ranges.

## Terminal transfer

```sh
"$p" "$d/terminal.py" check
"$p" "$d/terminal_cost.py"
"$p" "$d/terminal_final.py" all
"$p" "$d/terminal_score.py"
```

The preflight uses checkpoint 9, a short TRAIN walk and an untrained motor in a reference loop only. The motor has no influence on the executed commands and is removed for every scored rollout. The third command requires the closed named checkpoint 10. It can instead be divided by instrument with `poor`, `good` and `clean` as separate arguments in independent invocations. Files are validated by method and checkpoint before reuse. This is a stricter forecast than the larger early replay. The preceding observations' attention keys have already been computed in the ordinary loop and are immutable throughout each intervention.

Unlike checkpoint 9, the last file is the resumable save and shares an inode with `latest.pt`. [The final loader](terminal_final.py) checks the exact completed file hash before reading the numbered checkpoint. It requires 15,625 updates, 25,600,000 frames and the resumable format. It retains the model, configuration, data and staged source checks in the original reader. No fitting or optimizer restore occurs. SHA-256 is `cd72c601da43802fda775b09b9d99de08503f623c98c86d6390b060f839e73e5`.

## Relative estimate

```sh
"$p" "$d/local.py"
for sensor in poor good clean
do
    "$p" "$d/relative.py" "$sensor"
done
"$p" "$d/relative_score.py"
```

The first check measures camera displacement itself, including the case of two identical dates. The second is a follow-up on the same final world. For each walk it requires the original terminal file for that instrument to exist and preserves the two control forecasts for an exact comparison. The relative estimate uses the earlier two-date fit without retraining. The score comparison requires all original and follow-up files.

For an independent reduction of both terminal experiments run `"$p" "$d/terminal_audit.py" all` after the two score files are complete. Without `all` it checks only the original terminal results. This selects questions again from the original judgment file, matches outputs and timestamps, verifies the checkpoint and source, and resamples the **same** walks for the difference between motion regimes.

## Decision confirmation

```sh
"$p" "$d/confirmation.py" check
"$p" "$d/causal_check.py"
"$p" "$d/address_training.py"
for group in 2 3 4 5
do
    "$p" "$d/confirmation.py" "$group"
done
"$p" "$d/confirmation_score.py" sensitivity
"$p" "$d/confirmation_score.py"
"$p" "$d/check_final.py"
```

The four group processes read disjoint DEV recordings. This [last fixed test](CONFIRM.md) combines the two forward implementations in a single ordinary life for each sensor and each of 72 other recordings. The [preflight](confirmation_check.json) verifies all seven answers on TRAIN including two 64-step renewals. The additional [causal check](causal_check.py) changes the incoming image, depth and later movement on one TRAIN walk. The sensitivity computation resamples the original 24 walks under severe drift on their own and cannot replace the original decision. The final computation uses 100,000 resamplings of whole held-out walks, with the same rows across instruments and no cutoffs chosen per result.

The last check recomputes means, per-walk wins and the decision from all 216 input files. It compares their recorded digests to the model, model inputs and source files retained in this working copy. The earlier history manifest records the linked reader weights but omitted the digest of its secondary calibration. I preserved [its constants at audit](linked_calibration.json) for a numerical check. A fresh fit or recompilation may change binary digests, so use a different directory for reruns.

A separate recount of the completed exact-camera judge uses `"$p" "$d/reference_audit.py"` and its recorded inputs under `~/.cache/saccade_runs/20261227_ap16_mazes`. It does not run the judge or consume the accelerator.
