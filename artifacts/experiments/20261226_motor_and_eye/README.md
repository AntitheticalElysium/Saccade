# Motor preparation, looking and correction

The decision under review is whether the same motor activity should be refined by the glimpse, and what, if anything, it should tell the eye. See [results](RESULTS.md), [the seven flows](ARCHITECTURE.md), [prior experiments and their limits](PRIOR.md), [literature](RESEARCH.md) and the [companion cost and retrieval study](../20261226_query_speed/README.md). This directory is independent of the 10,000-update continuation.

The [plan](PLAN.md), [crop experiment](EYE.md), [message comparisons](RANK.md) and [handoff intervention](HANDOFF.md) separate the causal path, its learnability, and the utility of the resulting choices. No trained motion law, eye or policy here is installed. Inputs are the 5,000-update checkpoint of each 25 December agent, their generated package, and the recorded TRAIN, DEV or probe streams identified by the programs. The 26 December review's raw files supply the assignment census and event labels. Generated arrays, temporary simulations and training weights are private working files in `run/`. Small numerical tables, figures, data-selection logic and code are retained.

## Reproduction from the repository root

Set the variables below in Bash. Use the source and artifact checks of the [companion study](../20261226_query_speed/README.md). Run accelerator commands only on an idle device. The entry wrapper checks the other trainer and leaves desktop applications alone. Each environment must run in its own interpreter. Execute the checks separately on a memory-limited machine.

```bash
F=artifacts/experiments/20261226_query_speed
G=artifacts/experiments/20261226_motor_and_eye
M=../20261226_motor_and_eye
P=.venv/bin/python
V=$HOME/.cache/sims/memory-maze-venv/bin/python
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 SPEED_WORLD=maze
mkdir -p "$G/run"
"$P" "$G/history.py"
"$P" "$G/census.py"
"$P" "$G/choose.py"
"$P" "$G/check_scores.py"
for body in maze craftax; do
  bash "$F/run.sh" cpu "$body" "$M/check_stream.py" cpu
  bash "$F/run.sh" cpu "$body" "$M/check_offers.py" cpu
done
"$P" "$G/check_live.py" cpu
"$P" "$G/check_interleave.py" cpu
"$P" "$G/check_rolling.py" cpu
"$P" "$G/eye_trial.py" 0 1
"$P" "$G/eye_scores.py"
"$P" "$G/smoke_labels.py"
"$P" "$G/events.py"
"$V" "$G/reveal.py"
```

The TRAIN archive retains per-object pixel *counts* and omits the segmentation images. The last two commands recover the four requested frames per TRAIN maze for an independent positive control on the frozen eye readout. Recreate the exact camera by replaying the actual commands, verify the trajectory, rewards and pixel counts. All-zero masks follow directly from zero counts. Neither the handoff, primary ranking losses nor learner sees the segmentation as a feature. Only the explicitly marked positive control learns from it. The 120 probe mazes are disjoint and contain their original masks.

- `check_scores.py` constructs known positive and negative examples solely to verify the analysis. Its output is never used for inference about Saccade.
- `check_stream.py` compares the implementation to the packed pilot with the checkpoint's learned weights. It perturbs current fine inputs, tests causality, tests the route from the provisional state and checks parameter counts. `check_offers.py` tests sharing of factual offers under changing motor projections. The CPU implementation uses the same FP32 scatter as the pilot. An earlier reduced-precision indexing derivative failed the test.
- `check_live.py` and `check_interleave.py` compare one-step execution on real tapes. `check_rolling.py` checks caching of immutable actor keys and values. These checks use existing weights to compare programs, never as estimates of how a rewired, untrained motor performs. `routes.py` uses a separate local simulation process in the existing environment. No renderer, game or controller is changed.
- `course.py` trains the fresh policies. `evaluate.py` and `motor_scores.py` evaluate teacher commands. `handoff.py` and `path_scores.py` cross the two stages. `labels.py` and `compare_eyes.py` evaluate candidate gaze inputs. `joint_clock.py` prices the effect of the motor organization with all world costs included. `nav_scores.py` reports agent-controlled visits.

```bash
for body in maze craftax; do
  bash "$F/run.sh" gpu "$body" "$M/check_stream.py" gpu
  bash "$F/run.sh" gpu "$body" "$M/check_offers.py" cuda
done
bash "$F/run.sh" gpu maze "$M/check_live.py" gpu
bash "$F/run.sh" gpu maze "$M/check_interleave.py" cuda
bash "$F/run.sh" gpu maze "$M/check_rolling.py" cuda
bash "$F/run.sh" gpu maze "$M/labels.py" fit 512
bash "$F/run.sh" gpu maze "$M/labels.py" test 120
"$P" "$G/compare_eyes.py"
```
