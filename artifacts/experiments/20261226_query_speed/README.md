# Measuring Saccade's memory queries

**The AP1 price excludes motor learning.** Read [the stage protocol](AP1.md) and [numerical checks](NUMERICS.md) first. The [motor and eye study](../20261226_motor_and_eye/README.md) asks separate AW1 questions.

This directory is an isolated laboratory for the two 25 December learners. All timings that change parameters are disposable replays with private traces. The code does not edit the pilot's files, production package, run state, teacher labels or checkpoint. The user is handling continuation and decision-making separately.

- Read [results](RESULTS.md) for the recommendation, [focus and depth](FOCUS.md) for the behavioral tests, [sampling](SAMPLING.md) for the cost of seeing less evidence, and [block length](WINDOWS.md) for the Mamba timing issue. The [reference notes](RESEARCH.md) separate the biological motivation from implementation choices.
- The study defined an [overall contract](PLAN.md), [timing checks](TIMING.md) and [short learning checks](QUALITY.md). Only [the refresh option](REFRESH.md) changes what Mamba can ask in a long chunk. Its numbers are deliberately separate from like-for-like implementation work. Experimental sampling budgets are also separate.
- [Baseline source digests](base.sha256), [Craftax inputs](inputs_craftax.json), [maze inputs](inputs_maze.json). Source was checked against the actual saved checkpoints and manifests, with an extra digest of the maze imitation file. The pilot is constructed by [the existing builder](../20261225_grown_together/build.py). If those packages are missing, the exact parent sources matter. Rebuilding a running experiment in place is unsafe.

## Reproduction

Use the repository root, the project's own Python environment, and the experiment's `run.sh`. The CUDA guard checks the training service and compute processes before access. The tests assume the original datasets and local judge outputs. Large private arrays and binaries under `run/` are excluded. The small JSON tables and visuals are the portable record. No downloads or installation required on the test machine.

```bash
F=artifacts/experiments/20261226_query_speed
P=.venv/bin/python
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --check --quiet "$F/base.sha256"
"$P" "$F/records.py"
"$P" "$F/focus_belief.py" new 2
"$P" "$F/summarize_focus.py" belief
"$P" "$F/wake.py"
"$P" "$F/first.py" new 2
"$P" "$F/blocks.py" new 2 run
"$P" "$F/focus_motor.py"
"$P" "$F/summarize_focus.py" motor
SPEED_WORLD=maze "$P" "$F/budget_read.py"
"$P" "$F/budget_report.py" maze
"$P" "$F/coverage.py"
for world in craftax maze; do
  bash "$F/run.sh" cpu "$world" verify_sources.py
  bash "$F/run.sh" cpu "$world" check_local.py cpu
  bash "$F/run.sh" cpu "$world" probe_tile.py
  bash "$F/run.sh" cpu "$world" check_panels.py cpu
  bash "$F/run.sh" cpu "$world" cpu_monitor.py
  bash "$F/run.sh" cpu "$world" check_refresh.py cpu
  TRITON_INTERPRET=1 bash "$F/run.sh" cpu "$world" check_form.py cpu
done
TRITON_INTERPRET=1 bash "$F/run.sh" cpu maze emulate.py
TRITON_INTERPRET=1 bash "$F/run.sh" cpu maze dual_test.py cpu
bash "$F/run.sh" cpu maze offline.py geometry recall adjoint best pack fold forming
```

Each process loads exactly one environment package. The CPU recurrence is an independent PyTorch implementation of the native GPU scan. The first-award and admission tests use the algebraically precise diagonal. CPU replays of sampled memories use a different random generator from the original GPU, so each intervention is paired *within* the replay. Direct comparisons to recorded GPU scores are checks, not evidence of bitwise arithmetic equivalence. In the archived readings the independent sampling unit is the world.

## Timing harness

[variants.py](variants.py) installs and removes changes within one Python process. [timing.py](timing.py) wraps the actual trainer with explicit, asserted source substitutions for timing boundaries, safe scratch outputs, recovery state and the selected options. The input is an immutable checkpoint. Every result records the device, code digests, selected mode, timing window, observations, eye status and random tape fingerprints. [prices.py](prices.py) aggregates a run. [quality.py](quality.py) reevaluates the resulting weights through the reference inference implementation. [suite.py](suite.py) runs the original tests under a selected variant. [resume.py](resume.py) compares a process restart with two uninterrupted learners on a shortened schedule spanning the real length switch. The CPU-only interpreter and offline code generation are logic and resource checks. Only execution on the device can price a kernel.

`--profile` collects nested CUDA event intervals and `--compare` captures numerical differences. Neither is a production throughput measurement. In a comparison, the first mode is the unmodified learner. `--steps 256` asks the current weights to process a long update early. `--eye-cost candidate` is an explicit timing-only simulation of learned looks when the saved eye was in shadow. The real controller never sees a different promotion decision. The helper does not start a new world or continue a production run.
