# Review evidence and reproduction

[Past day](DAY.md) · [Spatial belief](RESULTS.md) · [Maze readiness](AP16.md) · [Initial scope](PLAN.md) · [Measures](MEASURES.md) · [Component study](COMPONENTS.md) · [Verification](VERIFY.md)

This record uses local experimental artifacts. Small summaries and scripts are tracked. The trajectory shards, saved weights and derived per-frame files remain local. No archived material is modified by the readers. Each script has its own Python process to prevent importing the wrong copy of the model. The short hardware tests use disposable training states. There is no launch command for the full experiment here.

## Provenance

- Shared maze pilot and earlier maze comparison at revision `c03f0946` and the associated continuation in [the joint pilot folder](../20261225_grown_together/RESULTS.md). Pilot checkpoint 04 alone is the teacher used in the localization tests. Checkpoints 01 and 04 and the older maze agent at 01 and 10 are used for prompt interventions. The original `artifacts/saccade_asking_maze/p1_world1` and `artifacts/saccade_ap1_maze/p1_world1` contain the weights and prior answers.
- [Maze proposal](../20261227_ap16_mazes/PLAN.md) at `99ac427d` with its asserted package and optimizer patches. The hashes of the source files measured are recorded in each measurement JSON. The package can be regenerated from the pinned parent using its build instructions. The local package is already populated.
- [Spatial belief work](../20261227_spatial_belief/RESULTS.md) at `88609a68` provides the earlier fitting walks, diagnostic weights and geometric operations. The frozen panel is in `~/.cache/saccade_runs/20261223_maze_judge`, the earlier reads are in `~/.cache/saccade_runs/20261225_grown_together`, and the indicated geometric data are in `~/.cache/saccade_runs/20261227_spatial_belief`. Geometry for the independent trajectory scores comes from `artifacts/maze_v2`.
- [Completed Craftax AP1](../20261227_ap1_shared/RESULTS.md) and [completed AW1 evidence](../20261227_aw1_refinement/RESULTS.md) as of `c84e835f`. The independent recount uses active records for all 15,625 AP1 updates, forecasts and returning cells from both models, 144 worlds' logits, 1,250 AW1 updates, and live games in 144 batches of 16. It checks the actor parent fingerprints, arm counts and raw action statistics.
- The initial general plan was committed before the device tests. The additional choices were written down in this folder in stages as results became available. They are exploratory. They are not separately time-locked replications. The most extreme geometry examples were investigated after reading the verification results.

## Local commands

Run from repository root with the existing Python environment and data. These commands document independent measurements, **not a proposed queue**. On this machine the guarded wrapper checks for other GPU work. Keep observations and model files fixed and use a fresh local output directory if inputs change, as completed map files are skipped. The hardware entry points need an idle card. CPU summaries use the saved observations.

```bash
E=artifacts/experiments
R=$E/20261227_localization_review
B=$E/20261226_query_speed/run.sh
P=.venv/bin/python
mkdir -p "$R/run"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
"$P" -m pytest -q -c /dev/null --rootdir . -p no:cacheprovider "$E/20261227_ap16_mazes/test_ap16.py"
"$P" "$R/start.py"
"$P" "$R/exposure.py"
"$P" "$R/contacts.py"
"$P" "$R/schedule.py" 0 1
"$P" "$R/schedule.py" report
"$P" "$R/lost.py"
```

The program for the card delegates to Claude's functions and redirects the measurement file into this directory. The restart test spawns its own isolated processes. Use this form for each entry point separately if the staged implementation changes.

```bash
function measure_maze_review() {
  bash "$B" gpu maze "../20261227_localization_review/$1.py" "${@:2}"
}
measure_maze_review card_check agree
measure_maze_review card_check restart
measure_maze_review card_check price
measure_maze_review warm
measure_maze_review rates start
measure_maze_review rates middle
measure_maze_review rates long_uniform
```

The following invocation forms regenerate the archived inference-only outputs. The two 24-maze groups in the geometry study are disjoint. The direction and choice scripts use a fixture at index zero in test mode. The fixture never participates in a score.

```bash
measure_maze_review stretch test
measure_maze_review stretch
measure_maze_review choices test
measure_maze_review choices collect
measure_maze_review components record
measure_maze_review paired_goals pilot 1
measure_maze_review paired_goals pilot 4
```

Once the per-map files exist, summarizing requires no GPU. The paired-goals program also has a provision for a future AP1.6 at its own saved checkpoints. Only the pilot measurement has been executed. Never mix a partial debugging output with the completed panel.

```bash
"$P" "$R/paired_goals.py" report pilot1 pilot4
"$P" "$R/slope_report.py"
"$P" "$R/choices.py" report
"$P" "$R/checks.py"
"$P" "$R/immediate.py"
"$P" "$R/components.py" report
"$P" "$R/prior.py"
"$P" "$R/verify.py"
"$P" "$R/tails.py"
"$P" "$R/ledger.py"
MPLCONFIGDIR=/tmp/saccade_loc_review "$P" "$R/picture.py"
```

## Units and interpretation

- Direction and proposal tests impose known relative shifts between the current trajectory and earlier evidence. The first image of a proposal is already observed. Later physical error is the mean Euclidean discrepancy of the camera over indices 32 through 63, including how a turn changes the path. This isolates the error of one decision under a rigid frame change. It is not a simulation of continuous drift, closed-loop writes, noisy depth or wheel physics. Some starts lack useful earlier views.
- The joint loss uses a single level per sensory group and time with the same random numbers between alternatives, fixed prior latents and belief and no shortcut bootstrap. The old denoiser still reads short-term records. Removing the older evidence preserves that local context. “Empty” here means the displaced portion was denied. It is not a blank brain.
- `checks.py` measures the best chance of a position inside both tolerances using the *union* of both candidates. In `choices.json` the field called `best_possible` instead minimizes a continuous distance, which need not choose a candidate inside both tolerances. The joint success ceilings in the text use the union. The two follow-up selectors and the perfect-foresight comparison use the full transform for each candidate.
- All intervals in the localization study resample entire mazes or paired mazes and keep repeated starts and perturbations together. The analysis describes one frozen world. The small samples, artificial equal weighting of error types, multiple exploratory checks and re-use of DEV do not permit a population-level equivalence claim. The design's admission tests require new data.
