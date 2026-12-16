# AP1 integration audit

Run from the repo root with the original AP1 world 1 and sibling experiment inputs. The code snapshot used here was 7a476f09. No edits to saccade. In particular the batched ridge gather in this copy is the tested numerical equivalent of the training implementation. The stored S1 gaze sequence is used exactly as collected. See [verified inputs](verified.json) for hashes of the trained weights, trace, S1 samples and prior engine replay. The older prototype checkpoint comes from 20261125_place_memory. No GPU is needed.

The commands below execute the analysis stages in dependency order. Use a fresh experiment scratch directory for a new run whenever weights, CPU settings or labels differ. Some stages resume from complete per-batch files under the ignored run directory. The training replay check uses the deterministic seed-one stream and batch schedule. CUDA execution is not assumed to be bit equivalent to CPU. CPU Mamba is the existing reference from the increment localization experiment. Set the thread count to match on reruns. The two common tapes in the supplemental release test estimate the mean of both pairing orders, clustering by game.

```sh
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
experiment=artifacts.experiments.20261216_ap1_integration
run_ap1_diagnostic() {
    threads="$1"
    shift
    stage="$1"
    shift
    OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" nice -n 14 .venv/bin/python -B -m "$experiment.$stage" "$@"
}
run_ap1_diagnostic 1 trace
run_ap1_diagnostic 1 teaching
run_ap1_diagnostic 1 attention
run_ap1_diagnostic 1 sight
run_ap1_diagnostic 1 plot
run_ap1_diagnostic 1 scenes
run_ap1_diagnostic 2 adapt
run_ap1_diagnostic 1 scout
run_ap1_diagnostic 1 engine
run_ap1_diagnostic 2 decision
run_ap1_diagnostic 1 decision_stats
run_ap1_diagnostic 2 history
run_ap1_diagnostic 1 outcomes
run_ap1_diagnostic 2 visual
run_ap1_diagnostic 1 qualification visual
run_ap1_diagnostic 1 attribution
run_ap1_diagnostic 1 release
run_ap1_diagnostic 1 qualification
run_ap1_diagnostic 1 risk
run_ap1_diagnostic 2 dream
run_ap1_diagnostic 1 path_stats
run_ap1_diagnostic 1 where
run_ap1_diagnostic 2 approach
run_ap1_diagnostic 1 approach_stats
run_ap1_diagnostic 2 selective
run_ap1_diagnostic 1 specificity
run_ap1_diagnostic 1 verify
```

- [Paired arrays](paired.npz) use prefixes engine, history, look, grade, approach, specific and dream. No checkpoint, RGB data or model weights are included. Engine rewards have axes game, simulator key, action. Key zero is original, the remaining eight are fresh. Sort history rows by history_ix. In history_uu, history_ue, history_eu and history_ee the first character identifies the earlier tape, the second the last crop. The two look_probability columns are v3521 and v6021. Grade arrays carry game, tape and optionally time. The two approach panels use subsets indexed into engine_choices by approach_ix and specific_ix. Movement arrays report probability of staying. Dream arrays use the original 192-game order of the stochastic panel.
- Except for official release lower bounds, numbers are calculated on CPU. [verify.py](verify.py) checks core metrics independently of the reporting scripts. It uses 128 interior and 64 ending games in the independent check. Masks are typed as booleans before applying complement. A partial run with integer ending masks during development was discarded before reporting. After an interrupted release job the last 96 roots were completed using the deterministic batch seeds. The reported tables use every root. Separate scoring reruns reproduced the JSON unchanged.
- Normal uncertainty intervals use 2,000 paired whole-game bootstrap draws in [measure](../../../saccade/eval/ap1_metrics.py). The lower bounds in the release procedure use 4,000. Probes are exploratory on DEV. FINAL untouched.
