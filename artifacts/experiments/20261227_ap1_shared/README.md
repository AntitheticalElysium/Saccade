# Craftax AP1 with the shared field key

A new experimental parent for AW1. The user chose the stage boundary and left the overnight choice to Codex. [Plan](PLAN.md) · [Preflight](PREFLIGHT.md) · [Results](RESULTS.md). The trainer and run live separately from canonical Saccade, the 25 December joint pilot and Claude's continuation.

## What is trained

The world receives ordinary observed interactions. Pretraining uses the executed actions, not labels of what an expert would have done. There is no imitation pass or motor optimizer. The motor files in the generated package are interfaces for a later experiment. Their code is never asked for a decision during AP1. The settings for AW1 in the copied file do not activate it. The eye still learns by next visual and outcome gain, with the inherited qualification panel and serving schedule. There is no motor signal or forced release in this training.

One time-ordered memory holds the sensed fields. The denoiser uses its four successive sets of questions with their soft mixture and option to return nothing. Mamba asks about earlier moments mid-stack. The common field projections learn from these consumers. The noise-only test channel from the pilot now holds the actual action that produced the stored outcome. The action leading into the observation is kept separately. The action label becomes available in the store only together with the later consequence. Running moments are read from the completed past, with observations published in order once all streams have completed backward. Gradient credit can cover 256 observations while the belief and eye regain access to newer evidence every 64. These are distinct schedules. The physical store is still written once per real observation.

## Reproduce

From the repository root, in the project's Python environment. Use the pinned generated 25 December Craftax package, the original input corpora and the colocated timing experiment. The input hashes are checked before deriving the new package. [Build script](build.py) is authoritative. It rewrites only its own `arm/craftax/saccade` directory. [Package digests](package.json) cover the output. The trainer includes the active optimized kernels and launch settings, the model, corpora, S0 sensor and location data in its resume contract.

```bash
Z=artifacts/experiments/20261227_ap1_shared
F=artifacts/experiments/20261226_query_speed
.venv/bin/python "$Z/build.py"
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$Z/check.py" cpu
bash "$F/run.sh" gpu craftax ../20261227_ap1_shared/check.py cuda
bash "$F/run.sh" gpu craftax ../20261227_ap1_shared/rehearsal.py refresh
bash "$F/run.sh" gpu craftax ../20261227_ap1_shared/rehearsal.py trace
```

The rehearsals are disposable runs. The accelerated teaching schedule and synthetic activation in them exercise the transition into active sensing. Neither appears in the training entry point. The actual program is [runner.py](runner.py) with its recorded decision. It is started under [launch.sh](launch.sh). The latter holds an exclusive lock, checks for a busy GPU, and resumes the current run from its own last complete recovery point. It never starts another stage. Standard output goes to `run/train.log`. The run's own logs are the enduring record of training and eye qualifications.

## Storage

The folder is `artifacts/saccade_ap1_shared_craftax/p1_world1/`. Preserve `latest.pt`, `predictive_gaze.bin`, `predictive_gaze.jsonl` and `log.jsonl` together. The first nine numbered snapshots hold full-precision model and eye weights for evaluation, configuration and provenance. They omit the duplicate optimizer, rehearsal buffer and stream tensors, and are explicitly marked evaluation-only. The latest checkpoint is always a full, atomically replaced recovery point. The final numbered snapshot and latest name reference the same full file. Restart a training run only from the recovery point. If the operating system stops the process between releases, the post-checkpoint trace is truncated to the previous recovery offset on resumption. No old study is deleted.

The [disk estimate](storage.json) accounts for the longest physical world, old and new recoveries coexisting during a save, learned weights, eye, trace and ten evaluation snapshots. It is an estimate of the maximum new data required, with some overhead. Check the actual free space and preserve other projects' files.
