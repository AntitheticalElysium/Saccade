# Reproduce the design checks

The [scope](SCOPE.md) was written before the replay. The final collection adds descriptive cuts motivated by that replay. Specifically these include non-manipulation commands, direct comparisons with the last sighting and with first returns, an earlier contradictory view from the exact returning pose, possible matches under the same action, and the terrain support for obstructions. These were not confirmatory hypotheses. All counts are observational support, with no comparison of trained candidates. No GPU computation is needed.

## Portable checks

Run from the repository root with NumPy. [verify.py](verify.py) checks the 126 reported rate estimates against [counts.npz](counts.npz) and validates aggregate action/terrain and group totals. [summary.py](summary.py) regenerates [results.json](results.json), including intervals and transport scenarios, using the archived [player mix](transition_shares.json) and committed Phase 1 data.

```bash
d=artifacts/experiments/20261217_revision_design
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=. OMP_NUM_THREADS=1
.venv/bin/python -B "$d/verify.py"
.venv/bin/python -B "$d/summary.py"
```

## Replay with the original data

Use the same Classic installation and DEV support as the [corrected simulation](../20261217_memory_design_review/REPRODUCE.md). Its `simulate --origin` and `simulate --yields` steps produce the saved `origin_i_0_1` and `yield_i_1_1` action tapes. The four indices denote ε = .1, .25, .5 and 1. Each has 128 trajectories. The paired start uses the same JAX seed and batch size in each law setting. Saved law parameters are passed unchanged. The project S0 DEV archive supplies real single-life controls. Recreate from an empty experiment run directory because the replay resumes completed files.

```bash
d=artifacts/experiments/20261217_revision_design
mkdir -p "$d/run"
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" PYTHONPATH=.
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/p1research-cache
design_cpu() {
    local script="$1"
    shift
    taskset -c 0,2,4,6,8,10 nice -n 8 .venv/bin/python -B -u "$d/$script" "$@"
}
design_cpu replay.py --smoke
design_cpu replay.py
design_cpu census.py
design_cpu summary.py
design_cpu verify.py --full
design_cpu diagram.py
```

The full replay in [replay.py](replay.py) took 129 s with these CPU limits. It does not run the expert again. It uses the original actions and compares seven logged fields at every transition. The final [census](census.py) took 98 s. The independent full check matched S1 exposure counts on all 1,009 DEV games, then processed five DEV games and sixteen persistent runs in time order using a dictionary per location, separately checking update histories, passive events, stale-view conflicts, selected gradient-window sums and aimed command/obstruction tables against the vectorized implementation. Existing first-pass counts also matched the final scan. The local raw observations are ignored by Git.

## Definitions

Every valid ground location is tracked by the evaluator only. Visibility excludes the body, creatures, projectiles and the map exterior. Repeated observations when the avatar stands still remain part of the history. Body resets are indexed by the preceding death. Persistent rows are the observed pre-action frames, including respawn. Missing terminal images and real-world sensor noise can change effective availability. Counts do not establish that an agent decoded the terrain. Sensor truth, episode boundaries, commands, exact action targets, occupancy and time-matched physical locations are used to score coverage only.

The arrays `dev`, `origin0…3`, and `yield0…3` carry world-level sufficient statistics. `_load` counts previously written viewpoints through t−5. `_actions` holds counts by action and prior terrain of clear changed outcomes, clear unchanged outcomes and visible obstruction onsets following an aimed command. `_passive` holds distinct witnessed non-manipulation changes with a later archived return, temporary obstruction onsets with later return, agreeing observations with later return and all temporary obstruction onsets under non-manipulation commands. `_active` holds direct edits and obstruction onsets after aimed commands with a later archived return, then the subsets with no further clear confirmation before the gap. Matching takes the smaller count within each key. Candidate events can share a return or other observations.

A temporary obstruction is a clear visit followed on the next step by an entity at that location and then a same-life clear sighting of the original state. Require that eventual confirmation, even when allowing a later archived return in a different life. The control does not exclude an unobserved change and reversal. Passive positives require a clear immediate environmental change with no DO or placement in the initiating step. Negative examples with intervening refreshes match only up to a later return in that same run of clear terrain. Origins permit other commands, including movement. Record-level overlaps do not imply equality of the history, command consequences, tools, reward or lighting.

The summary uses 4,000 bootstrap weights per player across entire worlds. Values are in percentage units except the explicitly named per-million rates. Each reference to a gradient boundary means an idealized uniform random alignment of the chunk, using one observation per action. These are opportunities for same-chunk credit. They do not measure the effective gradient in the actual AP1 training code.
