# How to use this experiment

The staging arm is in [20261227_ap16_mazes](../20261227_ap16_mazes/PLAN.md). This folder is an independent integration and test. Do not use the clock programs as production trainers. A full run has no approval in this study.

## Inputs

Use a clean output folder for reproducing results. Programs skip already saved observations, refuse to overwrite trained models, or reuse their own recovery state. The large files stay in the ignored `run` directories. CUDA measurements ran on the same 6 GB laptop, with the environment and kernel pins from the staging arm. The optical archive and command reference are described in the [camera evidence](../20261228_sensed_place/HOW.md). The [timing study](../20261228_maze_clock/RESULTS.md) contains the kernels, controls and reference timing on the parent. The appearance estimator in this folder starts untrained. A saved, optically fitted command model is an input **only** to the discrepancy and local likelihood experiments. Motion from the simulator acts as a measured instrument. The teacher keeps the more accurate recording. Drifts at test are drawn on the whole walk with the setting in the spatial study, including a slowly changing slip. The training disturbance is generated per optimizer chunk. These two distributions are close but not identical.

All grades use real held-out trajectories. Ground truth censors samples for which an ideal camera could not have found a centered source and supplies the score. No goal labels, recommendations, FINAL reads, or policy rollouts are used.

## Reproduction

From the repository root, define this helper for **one** disposable experiment in an idle session. The launcher refuses to join a running job. The additional process guard exits only this price or research process if another GPU user appears. A CUDA run is kept in a single 10 GB host-memory scope.

```bash
CAMERA=artifacts/experiments/20261228_camera_world
LAB=artifacts/experiments/20261226_query_speed
camera_trial() {
    systemd-run --user --scope --quiet -p MemoryMax=10G -p MemorySwapMax=0 \
        bash "$LAB/run.sh" gpu maze ../20261228_maze_clock/local_check.py "$@"
}
```

Choose the relevant row on a clean reproduction. These are invocations, not a job queue. Conduct each check before the fit. For CPU analysis use `.venv/bin/python "$CAMERA/<file>.py" arguments` with CUDA devices hidden.

| Check | Private device invocation after the helper | CPU analysis |
|---|---|---|
| First learner | `camera_trial pilot pilot`, followed by `camera_trial judge pilot` | `judge.py report pilot` |
| First learner recovery | `camera_trial recover` only when continuing from the matching private recovery file | [Allocation notes](RESULTS.md) |
| State-conditional uncertainty | `adaptive run adapt`, `adaptive test adapt`, `adaptive test adaptblind` | `judge.py report adapt` and `judge.py report adaptblind` |
| Command discrepancy | `expected check`, `expected train`, `expected test expected`, `expected test expectedblind` | Corresponding `judge.py report` names |
| Native prediction evidence | `felt collect` | `felt.py report`, `conflict.py` |
| Local scale lesson | `instrument bound`, `instrument check`, `instrument train`, `instrument test trial`, `instrument test blind` | `judge.py report instrument` and `instrumentblind` |
| Earlier movement forecasts | `lagged check`, `lagged train`, `lagged test ordinary`, `lagged test blind` | `judge.py report lagged` and `laggedblind` |
| Temporal intervention | `near check`, `near test` | `near.py compare`, `near.py grade` |
| Confidence intervention | `scale train`, `scale check`, `scale test cue`, `scale test fixed` | `judge.py report pilotscaled`, `paired.py` |
| Occupancy | `end_check inside64_rapid 64 24 8 rapid` or `end_check inside256_rapid 256 12 4 rapid` | Inspect each result's hardware and raw clocks |
| Recovery | `continuity first rapid`, then `continuity resume rapid` in a fresh process | Check groups, fixation records and first two updates |

For the clock, see [GAZE](GAZE.md). To assess calibration, use `contours.py` with the requested labels. `paired.py` compares available replays. Those measurements rely on exact timing of the sample versions. Recomputing an old score from the end-of-walk map would leak information.

## What transfers

The camera already participates in the three Mamba reads and in the existing denoiser in this test. A production learner would need to choose which instruments are actually in the recording and in live use. Keep the full treatment in the released eye's history, the stored memory, the judging program and checkpoint state. The original plan's first-touch, redrawing, action, wall and retention gates still apply. Training and testing the later 4+4 motor belongs to AW1. The December teacher, including its counterfactual advice, is absent here.
