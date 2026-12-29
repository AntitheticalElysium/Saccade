# Reproducing the spatial-belief experiments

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
```

## Existing fixed fits, state and evidence

For public output extraction and the first instrument-switch and suppression tests use the anchored code in the previous folder. Its data, train configuration, field definition and sensor preparation are unchanged. The short names are parent for AP1.6, direct for Mamba's ordinary output, joint for the 48 coefficients influenced by Mamba, and local for the 48 coefficients without that influence.

```sh
"$p" "$m/orders30.py" direct joint local parent
"$p" "$m/rule30.py" 1381 2227 report
run_spatial_gpu private30.py test
run_spatial_gpu linear30.py test
"$p" "$m/twodates30.py" test
run_spatial_gpu inspect30.py parent direct joint
run_spatial_gpu decay30.py study parent direct joint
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

## Learning in the actual model

```sh
"$p" "$m/grade_check.py"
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
