# Reproducing the spatial-belief experiments

> **Paused for design discussion.** These commands document completed work. They are not a queue or authorization to resume testing. Read [the input limitation](NATIVE.md) before interpreting any trained spatial result.

These are individual commands for a separate checkout with the original recordings, parent model, Python environment and [29 December artifacts](../20261229_spatial_learning/REPRODUCE.md). Results use the archived AP1.6 implementation identified by the checkpoint. There are **no** edits to the working agent. Every machine result linked from the report is a measurement receipt. The raw trajectory arrays, model weights, solver scratch matrices and logs in both run folders are excluded from version control. Keep the original result files for comparison. A previous activation with a different layout is not an acceptable substitute for an intervention control.

The two GPU entry points check the other experiments and take the same lock. Use only one at a time, with no other model on the card. A Linux machine with a user service manager, CUDA environment and the same kernel package is required to reproduce the GPU arm. The reference proofs and grading can run on the processor. Use a cgroup for host memory on the instrumented jobs. We ran with a single CPU thread for numerical libraries and a maximum of roughly 8 GiB for the largest command.

```sh
m=artifacts/experiments/20261230_mamba_space
l=artifacts/experiments/20261229_spatial_learning
p=.venv/bin/python
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2 SACCADE_SPACE_DEV=isolated
# A GPU command uses the checkout's private launcher. In an ordinary GPU shell
# CUDA_VISIBLE_DEVICES must be unset for that invocation.
run_spatial_gpu() { env -u CUDA_VISIBLE_DEVICES bash "$m/gpu.sh" "$@"; }
run_prior_gpu() { env -u CUDA_VISIBLE_DEVICES bash "$l/gpu.sh" "$@"; }
```

## Existing fixed fits, state and evidence

For public output extraction and the first instrument-switch and suppression tests use the anchored code in the previous folder. Its data, train configuration, field definition and sensor preparation are unchanged. The short names are parent for AP1.6, direct for Mamba's ordinary output, joint for the 48 coefficients influenced by Mamba, and local for the 48 coefficients without that influence.

```sh
for a in parent direct joint local
do
    run_prior_gpu evidence29.py study.json "$a"
    "$p" "$l/decode29.py" "study-$a"
done
for a in direct joint
do
    run_prior_gpu after29.py study.json "$a"
    "$p" "$l/after29.py" score study.json "$a"
done
for a in joint local
do
    run_prior_gpu revision_tape.py study.json "$a" dev_poor,probe_poor,dev_good
    "$p" "$l/reconsider29.py" "study-$a" dev_poor,probe_poor,dev_good
done
"$p" "$m/available30.py"
"$p" "$m/orders30.py" direct joint local parent
"$p" "$m/rule30.py" 1381 2227 report
run_spatial_gpu private30.py test
run_spatial_gpu linear30.py test
"$p" "$m/twodates30.py" test
run_spatial_gpu inspect30.py parent direct joint
run_spatial_gpu decay30.py study parent direct joint
run_spatial_gpu cues30.py check
run_spatial_gpu cues30.py direct dev_poor,probe_poor,dev_good
run_spatial_gpu cues30.py joint dev_poor,probe_poor,dev_good
run_spatial_gpu propagate30.py study direct good,poor
run_spatial_gpu propagate30.py study joint good,poor
"$p" "$m/repair30.py" data
run_spatial_gpu repair30.py study joint direct local
```

The difference between two instrument histories is a privileged diagnostic. Nobody inside Saccade gets both of those histories as input. The two old camera dates in the linear diagnostic can be revisited. The strict visibility requirement belongs to the independent hidden-object test. Prediction and its benefit are separate measurements.

## Six ordinary mixers in isolation

```sh
run_spatial_gpu channel30.py test
run_spatial_gpu channel30.py $("$p" -c 'import json, sys; print(*json.load(open(sys.argv[1]))["arms"])' "$m/channel.json")
"$p" "$m/scan_review.py"
```

The comparison uses exactly one common order, both initialization seeds and all three motion streams. The score script reads one row per walk. The 64-step boundary affects credit during fitting. Running a mixer without its previous state at evaluation is a separate, more invasive intervention. The ensuing comparison of reference frames is conditional on [the original study](AXES.md).

## Distinguishing what changed after both sites disappeared

The old-pair lesson and coordinate experiment are follow-ups to the first observed neural fits. They are not independent replications of the original study.

```sh
run_spatial_gpu later30.py test
run_spatial_gpu later30.py fit
"$p" "$m/late_score30.py"
"$p" "$m/axes30.py" test
run_spatial_gpu axes30.py test
run_spatial_gpu axes30.py fit
"$p" "$m/axis_score30.py"
```

## Learning in the actual model

```sh
"$p" "$m/grade_check.py"
"$p" "$m/experience30.py"
run_spatial_gpu smoke30.py
run_spatial_gpu develop30.py restart.json warm
run_spatial_gpu develop30.py restart.json reset
run_spatial_gpu develop30.py restart.json large
run_spatial_gpu develop30.py development.json young
run_spatial_gpu develop30.py development.json youngjoint
```

The first 120 groups are identical for all five experiments. Each group finishes an entire set of six trajectories. The restart procedure restores the entire model being optimized, all optimizer parameters, the loss state, consumed batches and their numerical records. The draws in the trainer are deterministic by update and exposure. For an interrupted job issue the same command again. The completed model is checked against the requested treatment and source files before it can answer a question. Newly developed visual representations are evaluated within their own coordinates. The common receiver check is needed to compare the contribution of different position estimates to the same visual system.

```sh
# Example for a finished model and a fixed developmental age
run_spatial_gpu assess30.py history restart.json warm
run_spatial_gpu assess30.py read restart.json warm
"$p" "$m/assess30.py" grade restart-warm
"$p" "$m/assess30.py" compare restart-warm study-direct study-joint study-local
run_spatial_gpu assess30.py read development.json young 120
"$p" "$m/assess30.py" grade development-young-120
# After all arms have been graded
"$p" "$m/audit30.py" restart warm,reset,large
"$p" "$m/audit30.py" development young,youngjoint
run_spatial_gpu recipient30.py
```

## Checks of the observations used in the test

```sh
run_spatial_gpu scan_cues30.py pooled_full,pooled_truncated,reference_full,later_full,lateref_full,dated_full,compass_full,common_full dev_poor,probe_poor,dev_good
run_spatial_gpu bridge_check.py
run_spatial_gpu conventions30.py
run_spatial_gpu teaching30.py test
```

The first intervention changes the comparison *before* a neural read. On the structured baseline it also withholds the direct measurement and its gain. Each of the 16 isolated models here reproduced the trajectory up through each relevant held observation. The paired coordinate integration and access interfaces are pinned to the [implementation](interface30.py). [Two access tests](bridge_check.json) and [the matching coordinate test](conventions.json) use nonzero test weights and also verify silence and equality at initialization. The [teaching gradient check](teaching_check.json) deliberately perturbs an untrained head. Its values are a check on switching, not measurements on trained agents.

To reproduce the pressure readings of fitted controls, give the family and names, e.g. `run_spatial_gpu teaching30.py restart warm reset large`. The score scripts enforce source identity and replicate prior array hashes and sample counts, without writing to the training package.

## Controls for what is in the state

```sh
run_spatial_gpu reservoir30.py
run_spatial_gpu component30.py parent direct joint reservoir
"$p" "$m/measured30.py" parent direct joint reservoir
"$p" "$m/measured30.py" parent direct joint reservoir --heads
"$p" "$m/identity30.py" check
"$p" "$m/identity30.py" all
```

The identity test requires the two existing paired material directories and the already tested checkpoints and answers of the [earlier experiment](../20261228_geometry_belief/REPRODUCE.md). Its CPU interpreter cannot be mixed with the live GPU model. A separate script calls the earlier CPU implementation and verifies the exact intended package before any new result. It uses the old commands and looks throughout. The comparison mixes no new assignments into training.

## Restart and the equal-exposure test

```sh
# For each current arm after its GPU read use the matching grade command
"$p" "$m/readset30.py" restart
"$p" "$m/direction30.py" study-direct study-joint study-local
"$p" "$m/dose30.py" test
run_spatial_gpu dose30.py test
run_spatial_gpu dose30.py fit
run_spatial_gpu teaching30.py restart warm reset large
run_spatial_gpu combined_gradient30.py restart warm reset large
run_spatial_gpu both30.py study
"$p" "$m/both30.py" grade
"$p" "$m/study_figure.py"
```

The shared audit tool first checks the complete schedule and all per-walk source digests, then compares all eligible peers, with the same estimates used for the direction check. Only paired errors with the same units enter the comparisons. The figure uses the isolated model's results, and the scripts use no on-device data beyond the saved reports when drawing.

## Storage during this investigation

All four private-state measurements, component readouts, movement controls and two-date scores were completely reduced and checked before releasing temporary copies. The 180 materialized matrices are reproducible transient data, about 9.6 GiB. To re-read those matrices, run the extraction commands above first. Smaller inputs, model identities, checksums, predictions and all learned model snapshots remain. The experiment directory contains the scored outputs, scripts and settings, not the original sensor corpus or large run directory.

While the comparison was running, automatic Git repacks temporarily consumed disk space. I stopped the still-writing pack child of my own automatic maintenance, verified the two unfinished files were closed, unused and classified as garbage by Git, and cleared those temporary files. Repository connectivity checks succeeded before and after. No completed pack, index, object, commit, training data or user working file was removed. The later experiment commits run with automatic maintenance suppressed only on their own command lines.

## Later comparisons in the two developing worlds

Complete the paired readings using `young` and `youngjoint`, at group 120 and the terminal group for each. Training statistics are in separate files. A numerical proof and causal tests use no extra optimization.

```sh
"$p" "$m/readset30.py" development
"$p" "$m/checkpair30.py"
run_spatial_gpu oldpair30.py development youngjoint young
run_spatial_gpu later_world30.py test
run_spatial_gpu later_world30.py geometric development youngjoint
run_spatial_gpu later_world30.py neural development young
run_spatial_gpu later_world30.py neural development youngjoint
run_spatial_gpu repair30.py development youngjoint young
run_spatial_gpu teaching30.py development young youngjoint
run_spatial_gpu decay30.py development young youngjoint
```

The late-pair test uses identical sensor-discrepancy tapes with the bad instrument throughout. The recovery test uses the same archived walks but changes the motion signal after the boundary. Their per-walk questions differ. The only uses of true object identity are measurement and selecting intervention points. The reference data never choose an update in a trained candidate.

The input tests read the learned adapter, with no change to training. The first line is a CPU measure. The second uses the same weights at intermediate ages. The GPU then verifies the measurement as received in the actual residual stream.

```sh
"$p" "$m/input30.py" study-direct study-joint restart-warm restart-reset restart-large development-young development-youngjoint dose_full_1381 dose_full_2227 pooled_full_1381 pooled_full_2227
"$p" "$m/stages30.py" restart-warm restart-reset restart-large development-young development-youngjoint
run_spatial_gpu stages30.py restart-warm restart-reset restart-large development-young development-youngjoint
```

## Two origins for a change to the estimate

```sh
"$p" "$m/revisit30.py" development-youngjoint
"$p" "$m/line30.py" development-youngjoint development-young
run_spatial_gpu line30.py development-youngjoint development-young
run_spatial_gpu propagate30.py development young good,poor
run_spatial_gpu propagate30.py development youngjoint good,poor
run_spatial_gpu private_new30.py development-young development-youngjoint
```

Here the CPU line test verifies the saved values first. The accelerator version then includes the two separate sets of earlier archived walks. The temporary recurrent array extraction for the second pair of new models is verified in a temporary working directory and automatically released after reduction. Its numerical digest accompanies the report. The programs read all required checkpoint data from their own run or from the checked parent and never replace the canonical model.

## The last authorized comparison

The matched set uses the previously graded `restart-reset` cell. The two isolated-gradient cells require the [memory-safe backward](zero30.py). Unlike a new learning rule that treatment has exactly the same ordinary output and motion-only derivatives as the original detach, including whether a parameter received a gradient. A direct detach failed for memory before completing even one group. The failed [garbage collection check](release_graph30.py) is retained for diagnosis only. No process is configured to restart it.

```sh
run_spatial_gpu zero30.py test
run_spatial_gpu zero30.py lesson
run_spatial_gpu develop30.py bridge.json first
run_spatial_gpu zero30.py together
# Each trained cell used this existing evaluation
for arm in lesson first together
do
    run_spatial_gpu assess30.py read bridge.json "$arm"
    "$p" "$m/assess30.py" grade "bridge-$arm"
done
"$p" "$m/readset30.py" bridge
"$p" "$m/bridge_table.py"
```

Remaining design sketches and preflights are on hold. No native-only learning arm, new sensor ordering challenge, timed-input training, reweighted training or integrated alternative coordinate fit followed this comparison. See [discussion boundary](NATIVE.md) for exactly what was computed.

## What is and is not included

The current study has 30 completed single-objective fits in the matched mixer, date, credit, timing and dose series, including their explicit reference variants. There were two starts per condition. The separate rule decomposition trained four operations twice. The main shared-world comparison includes three short starts, two newly developing worlds, and three additional short treatments in the last factorial comparison (the fourth cell reuses the fresh reset). Historical controls and numerical preflights are not additional independent training seeds. The tables report variations over walks under the tested fits. The follow-up comparisons are not corrected for trying several ideas.

The initial scheduling conditions changed when the user paused the study. These historical plans remain for the record only. [Integrated axes](INTEGRATION.md) received numerical checks, [input initialization and objective scaling](WEIGHT.md) received an arithmetic and initial-state check, and [sensory phases](PHASES.md) received a CPU feasibility check. None had an experimental training run. The proposed [sensor transfer check](TRUST.md) was not run. There is no queued follow-up.
