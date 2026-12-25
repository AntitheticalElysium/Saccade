# Reproduction and audit

The experiment is isolated from the library. It uses AP1 world 1’s checkpoint and the earlier law-control and reader checkpoints. [Checks](verified.json) include the map census, stream and sample order, saved state contents, gradient paths and endpoint SHA-256. [Method](METHOD.md), [sampling](sampling.md), [budget](BUDGET.md), [enrollment](manifest.json) and [verification program](checks.py). From the repository root use the project environment with its pinned CUDA stack and the earlier artifacts available. Use a new private run directory for a repeat. Jobs write under the experiment's ignored run directory. The launch helper refuses to compete with a busy GPU. Use one GPU job at a time.

```bash
D=artifacts/experiments/20261221_phase5
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$D/run"
.venv/bin/python "$D/generate.py"
bash "$D/job.sh" sensors acquire.py
.venv/bin/python "$D/audit.py"
.venv/bin/python "$D/census.py"
bash "$D/job.sh" trial preflight.py 1
bash "$D/job.sh" batch batch_speed.py
bash "$D/job.sh" train fit.py --fixed-kernels joint space belief soft scaffold
.venv/bin/python "$D/checks.py"
PYTHONPATH="$D:." .venv/bin/python -c 'import panels; panels.cases()'
bash "$D/job.sh" forecast judge.py quick:joint forecast:joint forecast:belief forecast:space forecast:soft forecast:scaffold forecast:parent
bash "$D/job.sh" views judge.py visual:joint visual:space visual:soft visual:belief visual:scaffold visual:parent
.venv/bin/python "$D/analyse.py"
bash "$D/job.sh" binding binding.py
.venv/bin/python "$D/independent.py" generate
bash "$D/job.sh" replicate independent.py encode test
bash "$D/job.sh" sleep sleep_eval.py
.venv/bin/python "$D/figure.py"
```

The reader sees fixed acquisitions made by the published eye. All five original fits ran together in one process with the default autotuning flags. The same holds for the main forecasts. The visual panels and additional confirmation use the pinned Mamba configuration. The new `--fixed-kernels` option is for a fresh rerun. For an original-style repeat without this protection omit the option. Independently repeated training is not guaranteed to reproduce the same numbers under different kernel choices. The committed pair totals can be inspected without rerunning training.

## Restart and precision

* Replaying the original one-stream first attempt restored saved tensors exactly, but further execution differed. After deterministic reductions the four-stream restore crossed five deaths in the actual switch checkpoint. On the short preflight the next losses and parameters matched exactly in-process. [Initial](profile_initial.json) · [Revised](profile.json) · [Multi-stream](batch_speed.json).
* Training completed continuously. When we later repeated update 333 from the real switch in another process, the maximum loss difference was 0.000177 and the gradient norm differed by 0.0345. The seven Mamba-3 Triton kernels can choose their launch configurations at runtime. Holding the entire state fixed and varying the launch geometry changes the next forward and backward results. No tested configuration recovered the original unlogged profile exactly. [Observed difference](relaunch_initial.json) · [Kernel intervention](kernels.json) · [Remaining combinations](crossed_kernels.json).
* [replay.py](replay.py) pins seven configurations in process, without modifying installed files. Starting at the actual switch weights, I rehearsed eight 64-step updates on the actual transition group from reset and serialized its 512 observations. I continued the next 256-step update in that process, then replayed it from the same checkpoint in a fresh process. All pre- and post-update hashes matched for the entire model, optimizer, history, record, cache, recurrent carries and PyTorch RNG. Losses, gradient norms and component gradients matched exactly. [Original process](origin.json) · [Fresh process](restart.json). The rehearsal is a test of restoration. It never replaces model weights in the fitted study.
* For standalone diagnostics, run the launcher with `replay.py origin`, `replay.py restart`, `replay.py warps`, `replay.py cross` in separate processes. The initial smoke runs also uncovered a local-module name collision and a missing device argument in the evaluation harness. Both were fixed before the paired panels. The reported training arms did not depend on these scripts.

## Retained boundaries

The time and space indexing are experimental. A full AP1 needs a bounded performance implementation and continued-learning checks. The archive is unlimited only within the fixed world. The implementation stores the historical lower state and raw observations in the agent’s latent codes, along with derived reader-specific projections. The private overlay extends rows by concatenation. It never updates a committed factual tensor in place. Branch isolation and chronology have test coverage. No rollouts are scored here.

## Separate schedule test

The isolated launcher enables the pinned kernel profile from the first update. It writes a marker next to the model. All unmodified results are kept in the original arm directories. Start from a fresh follow-up directory and preserve the original enrollment and evaluation weights. The last commands replay the actual switch checkpoint and verify the reports.

```bash
bash "$D/retention.sh"
.venv/bin/python "$D/retain_grade.py"
bash "$D/job.sh" longresume long_resume.py
.venv/bin/python "$D/verify_scores.py"
```

The old and revised timing snapshots are intentionally kept separate. The full data products under `run/` are local, including training traces, final weights, resumable states, and rendered sensor tapes. The compact score arrays and source manifests are tracked. The historical continuation's branch names and stored snapshots are unchanged.
