# v3 branch data interface

Load `artifacts/experiments/20261205_pacman_v3_data/run/train_store` with `D.load_split` and `monitor_fraction=0` for the additional store. Keep the native split and the native monitor unchanged. The store uses the normal v2 compressed RGB schema, six game updates per transition, and distinct branch IDs. It includes `source_episode`, `source_first_fork_frame`, `branch`, `prefix_observations=48`, and `decision_observation` for audit. An episode has 64 observations and 63 transitions. There are 48 factual prefix observations and 16 alternate successor observations. The action at transition index 47 goes from the last factual observation to the first alternate observation. The turn and straight arms intentionally share the first alternate approach action. Their paths first separate at the timed pivot.

Use the weights and exact counts in `run/verified.json` for the mixture. `D.Streams` permutes whole games and emits all their observations. The short branches therefore contribute a smaller fraction of frames than of list entries. For roughly 1,000 roots, repeating the native list five times and the branch list three times gives about 15% of processed observations from branch episodes. At that mix, alternate suffixes alone are about 3.8% of processed observations. Record both shares in the recipe. Include the added store manifest hash in the trainer's resume provenance.

## Sealed right-angle evaluator

The evaluation contract is `run/sealed_dev_panel.json`. All source `key`s remain in native DEV and each source appears once. `source_index` is native DEV index, and `frame` is the first generated observation in the taped branch. Warm on `[0, frame)` and apply the first arm key to the transition from `frame - 1` to `frame`. Run `branches[arm].keys` for each arm with the same seeded noise and gaze at a root. Exact state columns are listed in the panel. Native and candidate tracks each use their own frozen factual player reader. The release branch has its actual replay outcome.

For each checkpoint, export an NPZ with `sites` shaped `[roots, 2]` containing `(key, frame)` in panel order and position arrays `turn` and `straight` shaped `[roots, 16, 2]`. Optional arrays use arm names `release` and `late`. Missing tracks are NaN. The scorer reports first-frame direction counts, speed, pair success, and the 8-pixel results across horizons. Copying the previous position is included as a control.

```bash
.venv/bin/python -m artifacts.experiments.20261205_pacman_v3_data.score --smoke
.venv/bin/python -m artifacts.experiments.20261205_pacman_v3_data.score --positions /path/to/positions.npz
```

The readout complements the existing reversal panel. Keep the held-out truth out of training and model inputs.
