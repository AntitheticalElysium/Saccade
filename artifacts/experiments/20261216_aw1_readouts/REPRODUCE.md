# Reproduction

Run from the repository root with the original frozen AP1 world 1, S0 sensory and label files, training and S1 DEV tapes, and the sibling experiment caches listed in [the previous audit](../20261216_ap1_integration/REPRODUCE.md). The initial HEAD here was 11e2b799. A separate agent was working in the same checkout on the eye qualification and world diagnostics. No code under saccade was edited by these experiments. The matched factual replay and historical-prior replays check for changes to the computations that matter here.

[Verified inputs](verified.json) identifies the checkpoint and saved products. The CPU Mamba reference is installed by the imported integration harness only inside the diagnostic process. The arrays under run/ are local caches, about 21 GiB including prefixes and models. Use an empty scratch folder for independent reproduction. Scripts resume complete numbered batches. Running serially is safest for memory. Use a pair of local CPU threads for extracting and repeating the ordinary histories. All comparisons here used a CPU. The 6 GiB GPU remained reserved for the concurrent diagnostics.

```sh
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=.
experiment=artifacts.experiments.20261216_aw1_readouts
mkdir -p artifacts/experiments/20261216_aw1_readouts/run
run_aw1_test() {
    threads="$1"
    stage="$2"
    shift 2
    OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" nice -n 16 .venv/bin/python -B -m "$experiment.$stage" "$@"
}
run_aw1_test 1 tape
run_aw1_test 2 extract pilot
for part in dev train val
do
    run_aw1_test 2 extract "$part"
    run_aw1_test 1 dataset "$part"
done
run_aw1_test 2 states
run_aw1_test 1 forks
run_aw1_test 1 pairs_engine
run_aw1_test 2 past train
run_aw1_test 2 past dev
run_aw1_test 1 remote
run_aw1_test 1 remote --report
run_aw1_test 1 intent
run_aw1_test 1 suffix
run_aw1_test 2 fit motion
run_aw1_test 2 fit motor
run_aw1_test 1 fit motor direct
for part in motion motor
do
    run_aw1_test 1 evaluate "$part"
    run_aw1_test 1 evaluate "$part" --fork
done
run_aw1_test 2 specific
for seed in 16201 16202
do
    run_aw1_test 1 audit world "$seed"
    run_aw1_test 1 localize "$seed"
done
run_aw1_test 1 sensory
run_aw1_test 1 sensory --report
run_aw1_test 1 benchmark
run_aw1_test 1 query_bank
run_aw1_test 1 access
run_aw1_test 1 access --report
run_aw1_test 1 influence
run_aw1_test 1 influence --report
run_aw1_test 1 exposure
run_aw1_test 1 exposure --report
run_aw1_test 1 transfer_stats
run_aw1_test 1 motor_late
run_aw1_test 1 starts --smoke
run_aw1_test 1 starts
run_aw1_test 1 pairs_engine --all
run_aw1_test 1 broad
run_aw1_test 1 broad --report
run_aw1_test 1 roll --smoke
run_aw1_test 1 roll
run_aw1_test 1 dream_stats
run_aw1_test 1 sensory --dream
run_aw1_test 1 roll --extra
run_aw1_test 1 dream_stats --extra
run_aw1_test 1 transfer_stats --dream
run_aw1_test 1 roll --replica
run_aw1_test 1 dream_stats --replica
run_aw1_test 1 replicate
run_aw1_test 1 verify
run_aw1_test 1 plot
```

Thread counts affect CPU reductions. Resampling and checkpoint selection are deterministic given the extracted arrays, code and backend. Repeating optimization on different builds can produce different fitted policies. Where two or more fits are combined, average per-case scores across them then resample whole games. They do not estimate between-world or between-seed uncertainty.

## Where to look

- **Boundaries.** `tape.py` rebuilds the shuffled acquisition history from the real uniform and learned look log. `extract.py` computes common inputs, removes only the current read and checks causal parity. `states.py` streams every simulator branch's true history including each possible post-command belief. Recorded positions grade outcomes and supply canonical odometry. They are never supplied directly to a supervised head.
- **One-step predictors.** `models.py`, `fit.py`, `evaluate.py`. The archive of earlier, broader AP1 sensory fits is loaded only as a baseline. Each independent motion or motor head is selected by its own calibration losses on disjoint TRAIN episodes. Motor training masks exogenous targets independently, pads at the horizon boundary and omits invalid targets. The output vocabulary is the action alphabet. Motion uses the observed displacement vocabulary with no command mask. `audit.py` checks counterfactual directions offline against simulator rules and validates that evaluator on every true recorded move and the 1,024 simulator fork directions. `localize.py` swaps current representation tokens. `sensory.py` repeats the command query on coarse vision and light. `specific.py` localizes current memory use. `exposure.py` and `motor_late.py` test continued learning across contexts. Only the readouts change.
- **Imagined trajectories.** `starts.py` packs the entire true life through the cut and reconstructs the four stores, pending writes and discovery history. `roll.py` uses the published eye and the same command sequence and noise per root on all arms. Identical sampled motion up to a given time permits shared prefix computation. The original and mixed diagnostics use the first fitted seed. A third run repeats the mixed pair with seed 16202 and fresh post-cut random draws. `dream_stats.py` scores each. `transfer_stats.py` makes the paired comparisons. Ground is the reader's modal terrain at each of 63 screen locations versus the corresponding recorded future. Position and terrain are fixed-horizon diagnostics including predictions after a sampled death. Rewards include the terminal step and stop there. The separate live-path indicator stops at death. A branch is unsupported only relative to the 64 replayed tapes agreeing up to that point. It is not a statement of impossibility.
- **Evidence outside the view.** `forks.py` sets the evaluator's tasks using only the past through arrival at a decision. `pairs_engine.py` replays fresh simulator continuations. `past.py` reconstructs earlier visual tokens. `remote.py` asks what happens if the correct observation is supplied. `intent.py` and `suffix.py` audit the demonstrator. `query_bank.py` tentatively displaces **only a query**. The command sequence and horizon are offered by the evaluator. The real past, time cutoff, writer and bank weights never advance. `access.py` and `influence.py` train and intervene on the movement readout using true ordinary attempts. Terrain or success labels from the two-alternative test never train these readouts.
- **Audit.** `paired.npz` collects per-episode IDs, commands, targets, score components and outcomes. `verify.py` checks these against the JSON reports, input hashes and repeated controls. `verify.py` needs the original scratch outputs. The small NPZ and JSON reports can be inspected without a world checkpoint.

### Corrections during execution

1. In the branch test an initial post-action replay changed the sequence shape and therefore changed numerical rounding. Every command in the corrected replay uses the same shape. Full checks on all 256 roots compare every earlier token and the factual post-action state exactly.
2. The first batched rollout smoke selected only the first lane of a readout. The full run uses all lanes. Sharing identical prefixes matched independent traversals bit for bit over the smoke segment, reducing nine advances to four. The historical baseline is replayed independently in the main and mixed runs.
3. The one-thread current-read withdrawal smoke failed an absolute-difference check on packed fp16 features (maximum 0.5 with activations exceeding 1,000). The full two-thread replay reproduced all factual states and logits exactly. All paired interventions use the same execution settings.
4. The first offscreen scoring script attempted to apply 1,194 predictions to 256 engine IDs. It failed before scoring. After aligning by ID, both score tables were rebuilt from the same observations, engine tapes and weights. The code checks exact ordering of the selected subset. In the broad control, the empty prior is recomputed directly at full precision before storage. This avoids any residue from subtracting two independently rounded features.
5. The lack of night examples in the initial screen was discovered from the episode support, after the initial readouts had been fitted. The exposure comparison keeps those original failures. The additional mixed replay and prospective stress tests are exploratory. The held-out panels have been used to diagnose this world before.
