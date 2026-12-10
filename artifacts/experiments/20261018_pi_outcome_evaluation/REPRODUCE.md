# Result authority and reproduction

This is the plain-PI outcome assay. PI_ENTER and IC are excluded. Original checkpoint/source files, NOTEBOOK and WHITEBOARD are read-only inputs. Output data live in `artifacts/eda/pi_outcome_evaluation_v1`. PROTOCOL and its three amendments fix the scientific comparison; EXECUTION and RESUME_NOTE preserve execution repairs.

The successful progression is `data_complete.json` → per-world `features_*.json` plus `features_complete.json` → `heads_complete.json` and `reward_only_complete.json` → three `evaluation_*.pt` plus `evaluation_complete.json` → `scores.json` with `complete:true` → `integrity.json`. A `*_progress.pt` is resumable computation, not a final result. `head_pipeline_status.json` records an old import failure and is superseded by the actual completed reader artifacts. `reader_checks_final.json` checks the final fitter source; the earlier synthetic-check file is preserved.

CPU analysis from completed forecasts, using the repository virtual environment and four numerical-library threads:

```sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python artifacts/experiments/20261018_pi_outcome_evaluation/analyse_cpu.py
```

```sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python artifacts/experiments/20261018_pi_outcome_evaluation/audit_data_cpu.py
```

```sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python artifacts/experiments/20261018_pi_outcome_evaluation/reader_checks_cpu.py
```

```sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python artifacts/experiments/20261018_pi_outcome_evaluation/integrity_cpu.py
```

```sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python artifacts/experiments/20261018_pi_outcome_evaluation/make_figure_cpu.py
```

Preparation and fitting should not be rerun to obtain another favorable result. The fixed TRAIN tape and all20 readout checkpoints remain available. `fit_gpu.py` and `reward_only_gpu.py` verify their source identities and reuse completed checkpoints; they do not optimize the world. The original `features_gpu.py` successfully created all three caches but its last encoder digest fails on scalar BN counters. Its completed cache manifests and the successful `encode_reward_gpu.py` finalizer are authoritative; do not delete/recompute those caches to repair the wrapper. The native worlds themselves contain no BN.

`evaluate_gpu.py` verifies current source/cache/reader hashes, reuses each completed model, resumes a partial model every10 roots, and generates each root's full noise tape from its fixed index. Main output is15-frame context/H16/M8 for each PI checkpoint and M1 for D. The cold8 control is H1 only. No DEV outcome chooses a head, checkpoint, temperature, stopping point or action subset. SLEEP-ineligible alias and escape5 results are explicitly explanatory posthoc diagnostics; all17 actions remain primary.

The raw terminal logits, reward predictions/probabilities, health readouts, calibrations, per-root metrics and episode IDs are retained. All intervals bootstrap143 episode clusters, conditioning on the saved world/readout endpoints and noise tapes. They are not independent scratch-training intervals or confirmatory sealed-set results. H1 post-state classification is an instrument check; H16 actor-style continuation products and offline first-action choices are neither actor returns nor a full stochastic-dynamics validation.
