# Reproduction of the AP1.6 spatial study

Use the repository root on the original training workstation. No part of the experiment installs a change into the staged world or checks out a historical branch. The checkout has multiple packages named saccade. Run these as scripts using their own directory. Do not import an arbitrary installed package first. A fit expects a single idle accelerator. Run one process at a time. All measurements, sensor caches and weights are local. No external services or new simulation data are required.

Original inputs are the complete AP1.6 checkpoint at 25,600,000 frames, its side files and the v2 recorded mazes. [The reader](base29.py) validates the checkpoint SHA, frame count, served eye, active sources, data manifest, package and configuration. The old intervention package is [20261228_geometry_belief](../20261228_geometry_belief/REPRODUCE.md). Its ignored run folder retains the prepared RGB and range signals, previous linked-estimate and confidence fits and calibrations, surveyed object appearances, identity diagnostics, C++ reductions and the paired barrier recordings. Additional inputs are [eligible.npz](../20261228_sensed_place/addresses.py) and the independent [maze panel](../20261223_maze_judge/panel.py) under the original user's local cache. Machine-specific release hashes and binary signatures are available in the per-fit recipe and the results. Regeneration in a different environment can change binary hashes.

The commands below are the dependency order. The included results are the receipts, not pending work. Keep an independent copy for reproduction. The training runner verifies its saved source digests and hard-stops on disagreement. Running a finished training command verifies its last group. It does not fit again. Caches should not be mixed across versions. The ordinary calendar and sensor controls preceded the world continuation. The final code sets the phase convention to the selected developmental setting. See the indicated commits to reproduce the original wiring smoke.

## On the CPU

```sh
d=artifacts/experiments/20261229_spatial_learning
p=.venv/bin/python
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1 MALLOC_ARENA_MAX=2
mkdir -p "$d/run"
"$p" "$d/proof29.py"
"$p" "$d/observation29.py" verify
"$p" "$d/observation29.py" good,poor,clean 10 11 12 13 14 15 16 17 18 19 20
"$p" "$d/observation29.py" stats
"$p" "$d/sign29.py" check
"$p" "$d/sign29.py" 0 16
"$p" "$d/direction29.py"
"$p" "$d/positive29.py" all,body,second
"$p" "$d/metric29.py" period,slope
"$p" "$d/metric29.py" equal,period,slope 2227
"$p" "$d/frame29.py"
"$p" "$d/flow29.py" check
"$p" "$d/check_read29.py"
"$p" "$d/training29.py" resume
"$p" "$d/curve29.py" check
"$p" "$d/seeing29.py" check
"$p" "$d/validate_score.py"
"$p" "$d/observation29.py" good,poor,clean,gain,yaw 2 3 4 5
"$p" "$d/earlier29.py" poor 10
"$p" "$d/earlier29.py" poor,good,clean 20 2 3 4 5
"$p" "$d/earlier29.py" gain,yaw 2 3 4 5
"$p" "$d/recovery_data.py"
"$p" "$d/after29.py" list
"$p" "$d/prepare_walls.py" good,clean,poor
```

The files used by the judge to determine surface visibility and object identity stay outside all world and belief fits. Neither the earlier detector nor its labels are part of a trained continuation. The aligned raw sensor inputs are computed without the earlier networks. The earlier learned estimator is run separately on the same resulting paths. [Candidate and trigger](observation29.py), [correction](belief29.py), [expression in a moving frame](frame29.py), [integration](core29.py), [GPU kernel](kernel29.py), [plain reference](spatial29.py). The kernel's derivation is in [build_recall.py](build_recall.py). fast29 verifies that the generated source agrees before use.

## Device rehearsal

[The wrapper](gpu.sh) delegates to the same idle-card check used in AP1.6. An ongoing fit exits on a competing job. It does not change another process, start another task or make a production launch. The longest workers are protected by CPU, memory and device checks where relevant. The GPU runner sets a deterministic cuBLAS workspace. The actual trainer also installs AP1.6's ordered Mamba derivative and asks the framework for deterministic algorithms.

```sh
bash "$d/gpu.sh" proof29.py
bash "$d/gpu.sh" flow29.py check
bash "$d/gpu.sh" check_read29.py
bash "$d/gpu.sh" training29.py resume
bash "$d/gpu.sh" flow29.py 2 64 15 0
```

The two-group timing rehearsal in trial.json used commit 89f84f3d. The additional stop guard and manifest entries in the final experiment give its saved output a different signature. Do not try to resume the rehearsal under study.json. The final fits start directly from AP1.6. Each group is six independent sequences of 960 observations, cut into 15 blocks, one optimization per block. New worlds start with blank real-world state. The only saved state carried between complete groups is the trained parameters, optimizer, data position and measurements. The tape, bootstrap schedule and random draws are generated from the experiment's fixed seeds. Recovery resumes from the last complete saved group. No part of the measurement of predictions is passed back to training.

## Matched study

The commands shown are for reproducing individual named runs. See [the lock](LOCK.md) and [study.json](study.json) for the comparisons. Select the relevant arm in each case. The unmodified parent requires no training. The separate gain-only and yaw-only tests also use the previously trained estimator on the same new measurements. Always keep sourced responses separate from training data. Start at the terminal weights for all comparisons, with no selection by DEV.

```sh
name=joint
bash "$d/gpu.sh" training29.py study.json "$name"
bash "$d/gpu.sh" evaluate29.py study.json "$name" poor,good,clean
"$p" "$d/score29.py" dev "study-$name" poor,good,clean
"$p" "$d/training_audit.py" study.json "$name" "$name"
```

Evaluation stores one input identity and one response file per walk and sensor. It resumes only complete pairs of walks. The main scores use real observations and the same controlled fixation tape throughout the episode. The published-eye test has a separate data path. Receipts for different checkpoint ages, probes, drawings at earlier ages and memory interventions remain separate. These studies evaluate representations and predictions. No learned command is executed.

### Additional measurement controls

The following names specify one invocation at a time. The surface and delayed-gradient trials do not supply initial weights to the world. Retain the original recorded-trajectory fits for their matched reference.

```sh
"$p" "$d/eligible29.py"
"$p" "$d/local_delay.py" 1381 2227
"$p" "$d/delay29.py" config
"$p" "$d/delayed_exact.py"
"$p" "$d/surfaces29.py" test
"$p" "$d/surfaces29.py" 1381 2227
"$p" "$d/surface_audit.py"
"$p" "$d/check_held29.py"
"$p" "$d/crosscheck29.py"
"$p" "$d/attribution29.py" study-joint poor,good,clean
"$p" "$d/cells29.py" study-joint study-scene
bash "$d/gpu.sh" credit_probe.py
bash "$d/gpu.sh" delayed_exact.py
```

Credit across old confidence emissions is isolated by [delay29.py](delay29.py). Its config and two distinct real checks precede the full experiment. The original local and integrated comparison had both used the short derivative. No choice of an interpolation weight is made after observing the earlier measurements.

### Further checks

The final integrated comparisons use the original study plan, with the corresponding label and source hashes for the isolated gradient edits. Traces never cross a whole-walk boundary. Evaluating an unmodified parent needs only the evaluation step.

```sh
"$p" "$d/training_audit.py" study.json all joint,scene,motion,neither,local,direct
"$p" "$d/factor29.py" study
"$p" "$d/cells29.py" study-direct study-local study-motion study-neither
"$p" "$d/board29.py" study-joint,study-local
"$p" "$d/reward29.py" core study-joint study-local study-neither study-motion study-scene study-direct
"$p" "$d/scale29.py" proof
"$p" "$d/scale29.py" 1381 2227
"$p" "$d/check_held29.py"
"$p" "$d/silent29.py" test
"$p" "$d/small29.py" check
"$p" "$d/plain29.py" test
"$p" "$d/pay_pre.py"
"$p" "$d/readout29.py" test
"$p" "$d/evidence29.py" check
"$p" "$d/decode29.py" test
"$p" "$d/boundary_data.py"
"$p" "$d/boundary_pre.py"
"$p" "$d/spans29.py"
"$p" "$d/reconsider29.py" check
bash "$d/gpu.sh" curve29.py check
bash "$d/gpu.sh" seeing29.py check
bash "$d/gpu.sh" boundary_pre.py
bash "$d/gpu.sh" plain29.py test
bash "$d/gpu.sh" pay_pre.py
bash "$d/gpu.sh" readout29.py test
bash "$d/gpu.sh" delay29.py deferred.json
bash "$d/gpu.sh" evaluate29.py deferred.json joint poor,good,clean
"$p" "$d/score29.py" dev deferred-joint poor,good,clean
"$p" "$d/training_audit.py" deferred.json delay joint
"$p" "$d/matched29.py" delay deferred-joint study-joint study-local study-parent
"$p" "$d/attribution29.py" deferred-joint poor,good,clean
"$p" "$d/board29.py" deferred-joint
```

For movement-trained observers the original measurements are [positive29.py](positive29.py) and [metric29.py](metric29.py). The fit of the two observers with longer credit is in [local_delay.py](local_delay.py). The temporal frequency normalization is represented equivalently at the input and the readout. Its verification checks the entire recorded period. Select the version as in [the protection controls](PROTECT.md) and [the small follow-up](SMALL.md).

```sh
bash "$d/gpu.sh" silent29.py integrated poor,good,clean
bash "$d/gpu.sh" silent29.py period1 poor,good,clean
bash "$d/gpu.sh" silent29.py period2 poor,good,clean
"$p" "$d/score29.py" dev silent-integrated poor,good,clean
"$p" "$d/score29.py" dev silent-period1 poor,good,clean
"$p" "$d/score29.py" dev silent-period2 poor,good,clean
"$p" "$d/board29.py" silent-integrated,silent-period1,silent-period2
```

### Independent validation and experience design

The instructions, seeds, splits and decision criteria are in [CONFIRM](CONFIRM.md) and [UNPAIR](UNPAIR.md). The latter is a separate question about changed experience, with all previous starts retained. The verification of the original setup preceded any new model predictions. Use only the old CPU simulation environment already installed, with the original software renderer. The collection's first check uses the existing walk with batch 2 and slot 0. No archived training recording is overwritten.

```sh
software_maze_observation() {
    env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 \
        __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
        GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1 MESA_LOADER_DRIVER_OVERRIDE=llvmpipe \
        "$HOME/.cache/sims/memory-maze-venv/bin/python" -u "$d/new_maze.py" "$@"
}
software_maze_observation one 2 0
"$p" "$d/fresh_prep.py" 2
"$p" "$d/fresh_score.py" check
bash "$d/gpu.sh" fresh_eval.py check
software_maze_observation 202 203 204 205 206 207 208 209
"$p" "$d/unpair29.py" data test 1381 2227
```

The first exposure-cache write retained a NumPy scalar in its diagnostic header and failed the safe weights-only loader, before any fit. The saved version converts that scalar to a plain number. Regeneration reproduced the same raw perturbations. The no-intervention fitting replay matched both original starts exactly. The change affects 240 of 720 noisy-or-clean copies and no target. The two longer-credit models on the original set and their judges can be run as follows.

```sh
bash "$d/gpu.sh" small29.py period1 poor,good,clean,gain,yaw
bash "$d/gpu.sh" small29.py period2 poor,good,clean,gain,yaw
"$p" "$d/score29.py" dev historical-period1 poor,good,clean,gain,yaw
"$p" "$d/score29.py" dev historical-period2 poor,good,clean,gain,yaw
"$p" "$d/board29.py" historical-period1,historical-period2 poor,good,clean,gain,yaw
"$p" "$d/compare_small29.py"
```
