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

## Additional measurements

The isolated launcher accepts these arguments after `camera_trial`. Run each once from the same unmodified dependency versions in its own clean study folder. It is unnecessary to repeat the runs to inspect the reports.

| Question | Device checks | CPU checks |
|---|---|---|
| Sensor privilege | `private gpu` | `private.py cpu` |
| Counterfactual calibration | `scale test cue`, `scale test fixed`, `cross test scaled 72 primary` | `judge.py report pilotscaled`, `cross.py score pilotcue72`, `transport.py pilotcue72`, `address_limits.py pilotcue72 pilotscaled`, `sources.py pilotcue72 pilotscaled` |
| Rate and switches | `latency pilot`, `cross test scaled Mid72 middle`, `cross test scaled Ch72 change` | `paired.py` and `transport.py pilotcueMid72 pilotcueCh72` |
| Single surprise | `event single` | `event.py outcome` and `case_data.py` |
| Signed travel discrepancy | `refine check`, `refine null`, `refine test` | Before these, `gain.py collect`, `gain.py score`, `link.py collect`, `link.py score`. Afterward use `paired.py`. The count-only test with visual updates deliberately differs from plain integration |
| Fit during the first exposure | `online check`, `online train`, `online test cue`, `online test fixed` | `online.py equivalent`, `judge.py report online`, `paired.py` |
| Frozen calibration on the same data | `retune replay pilot`, `retune test pilot`, then the same pair ending in `online` | `paired.py` |
| Delayed activation | `after calibrate`, `after train later`, `after train shadow`, `after test later`, `after test shadow`, `after blind` | `after_stats.py check`, `judge.py report later`, `judge.py report shadow`, `after_stats.py score` |
| Activation fidelity | `scaled_live compare scaled_pool`, `scaled_live agree agree64 64 18 frozen` and the corresponding long case `scaled_live agree agree256 256 5 frozen` | [Agreement](GAZE.md) |
| Clock and restart | `lockstep replay first rapid`, then `lockstep replay resume rapid`, `scale_monitor screen_check`, `scale_monitor monitor_scaled`, `release camera_release` | [Budget](PRICE.md) · [Restart](RESTORE.md) |

The snapshot identity of the delayed-activation test is intentionally narrow. For a fresh replication of the study the parent will be a new object and must be identified as a *new* experiment, without rewriting the original provenance. The optional first-stage adapters were investigated on bfloat16 CUDA with a fixed deterministic Mamba kernel layout. Do a new geometry and restart check on another device.

## Final controls and cost

- **The active observer and reliability.** Reproduce the no-refit information comparison with `event check` and `event weighted`. Then use `support check` and the conditions `support only`, `support only72`, `support slope` and `support slope72`. The paired CPU check is `countercheck.py only only72 slope slope72`. The integrated derivative has its own controls `one_view check`, `one_view test`, `cross test slope 72 primary`, with `increment.py slope` and `increment.py slope72`. The extra four-condition and misleading-memory comparisons are `crossed test first` and `crossed test second`, then `crossed.py score first` and `crossed.py score second` on CPU.
- **Train-time activation.** After the earlier camera and the reference continuations, use `during.py calibrate` on CPU to get the three travel coefficients from that parent. On the device use `neutral_step compare`, `during check`, and then `during train` if both checks pass. The two agents available to `during test` are `complete` and `shadow`, each with the cohort flags `first` and `second`. Check trajectories with `during_stats.py verify`, then score both cohorts with the same two flags on CPU. This test is short, with a uniform look tape.
- **The selected clock.** `phase_price short` and `phase_price wide` exercise the complete phase distribution. `margin short` and `margin long` run the same streams with the additional optimizations. Run `economy first`, leave the recovery object in place, then `economy resume` in a separate process. Evaluate `budget.py` before `margin_budget.py`. Both consume actual checks from this folder plus the earlier timing study. `calculator.py` builds the local worksheet from their saved reports. `node verify_clock.mjs` exercises its arithmetic. The [price discussion](PRICE.md) specifies which activities are covered.

## Reading the final comparison

- [Four interventions on location](READOUT.md) use the same checkpoint and 24/72 cohorts. The widths come directly from the independent judge. Use `size.py` for those counts.
- For [the three rounds](ROUNDS.md), run `rounds test first neutral parallel silence other empty` and then, on CPU, `rounds.py score first parallel silence other empty`. No first-arm effect reached the chosen trigger for the second cohort.
- The native sensor and delay tests use `latency pilot`, followed by `countercheck.py late` on CPU. For the transitions in sensing quality, run `cross test scaled Mid72 middle`, `cross test scaled Ch72 change`, then `transport.py pilotcueMid72 pilotcueCh72` and `switching.py` on CPU.
- [Relative teacher](../20261228_relative_teacher/RESULTS.md) replaces even the private instrument during development. [The 4+4 contract](../20261228_aw1_camera_contract/RESULTS.md) checks how a later actor could consume the result without reading revised future locations.
- [The candidate](../20261228_ap16_candidate/RESULTS.md) is the place to start for owner review. Its implementation binds the complete controller, independent panels, replayable optimizer, per-world store, and the ordinary AP1 schedule. The historical camera motion simulation in this research folder is intentionally retained with its original seeding. The owner candidate uses an intervention-safe sensor generation order.
