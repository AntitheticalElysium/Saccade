# Evaluation-only recovery, 2026-11-05

The user requested resuming the dead evaluation queue. `saccade-p1f21.service`
was failed/oom-kill at 11:44 AEDT. The kernel explicitly records global OOM
(`CONSTRAINT_NONE`, not a CUDA error or the 24 GiB cgroup limit): evaluator
PID1665635, anonymous RSS 11,125,868 KiB. Training completed; checkpoint 10 and
its original selection remain unchanged.

The S1 evaluator retained its final full per-cell train/dev tables after S1.1
while allocating S1.2 frame features and probe arrays. It now deletes those
dead references, collects garbage, and returns free allocator pages on Linux
before S1.2. An AST comparison against HEAD proved the only changes are that
delete and gc/malloc_trim calls; all computational statements are unchanged.
No model, training, probe definition, data population, RNG or metric was changed.

Original S1 SHA256:
`b1cd8af74e144289ab8063f4ab8b84437a5d7872a53b3e1c398dca2e9c1e92f2`.
New S1 SHA256:
`6abfb2b2e36b484f0eb136b7c7966f97f5363d0823d35babe29b006b111e7767`.
The original source seal is preserved as `SOURCE_PINS.pre_eval_memory_fix.json`,
SHA256 `961fad6ef91b6ea2dbcad5eddf62ad71c69a5a5493aca56575e1cf8345a605c4`.
Only the S1 entry was changed in the current seal, with an explicit amendment.

Manual worker `resume_evaluation.py` checks the source seal and selected
checkpoint hash, preserves interrupted statuses/partial reader in
`evaluation_resume_20261105/`, and restarts only the same evaluation battery.
The interrupted attempt completed no whole queue stage, so S1 restarts; training
and selection are not rerun. Original logs remain and new S1 output is appended.

Unit: `saccade-p1f21-eval-resume.service`, 20 GiB cgroup cap,
`MALLOC_ARENA_MAX=2`, four OMP/MKL threads, `JAX_PLATFORMS=cpu`,
`MAMBA_DETERMINISTIC=1`, unchanged CUDA allocator setting.
Started 12:02:45 AEDT. Subsequent checks show the trained/untrained S1.1 readings
and S1.2 belief reading reproduce the interrupted attempt exactly in printed
JSON. The queue remains active; this note does not declare evaluation complete.

Checkpoint SHA256 remains
`de007bf1950e5446eb090f62c148877e24454bf60af147ba27d810d51b951061`.

## Second recovery, 13:31 OOM

The first recovery completed S1 and both interface readings, then the kernel
killed M0.5 evaluator PID1697363 at 13:31 AEDT (global OOM, anonymous RSS
10,374,468 KiB). At that instant CPU uptake PID1685853 held about 1.22 GiB RSS,
and the heavy Python supervisor also retained about 0.43 GiB. Uptake was only at
100/250 episodes and had not saved a completed result. No metric failure or
checkpoint corruption was involved.

The revised runner:

- Verifies and preserves completed S1, interface_random and interface_guided.
  It retries incomplete stages only, with the original commands and populations.
- Runs the CPU uptake reading last, serially, rather than alongside another
  memory-heavy reader. Interrupted uptake progress was not checkpointed, so its
  full original 250-episode reading restarts; no rows are omitted.
- Uses one lightweight supervisor without importing torch/JAX. The status is
  updated on ordinary failure and through systemd ExecStopPost after a hard kill.
- Drops M0.5's dead guided dev encoding before its S1 regression panel and frees
  cell tables before entity-count sampling. The guided encoding contains roughly
  1.4 GiB of percept/belief tensors. AST tests verify the same calculations and
  arguments; only object lifetimes and dict construction were changed.
- Preserves each prior source seal and records both queue-runtime and
  memory-only source amendments. Training, selection, RNG, data, probe settings,
  samples and metric calculations remain unchanged.

Nine focused recovery/worker tests passed (one unrelated membership test was
excluded); `RECOVERY_CHECKS.json` records the source validation and the three
verified completed stages. The initial serial recovery was stopped during its
first encoding so the M0.5 cleanup could also be applied before the heavy phase.

Current unit: `saccade-p1f21-eval-recovery3.service`, started 14:00:03 AEDT,
MemoryHigh=10 GiB, MemoryMax=11 GiB, OOMPolicy=stop, with an ExecStopPost failure
hook. It confirmed all three completed stages were kept and resumed M0.5.

Claude's revised commit `5bbe2a2c` and `launch.sh` were not changed. Its waiting
`trace-queue.service` was restored at 14:00:19 AEDT: after **the entire** F2.1
evaluation succeeds and the GPU is free, it runs the 40-episode Stage B GPU
smoke, then F2, then F2.1's selected checkpoint. It stops on failure. No duplicate
trace queue or training job was launched.

## User priority amendment, 14:08 AEDT

The user requested Claude's F2 and F2.1 traces before the remaining evaluations.
Both `trace-queue` and `saccade-p1f21-eval-recovery3` were stopped normally; no
OOM occurred in recovery3. Root/readings status records this deliberate
deferral, with M0.5 interrupted and all three completed readings preserved.

`trace-priority-queue` now runs the 40-episode GPU smoke, F2, then F2.1, through
the existing trace launcher with explicit `--before-evaluation`. Failure stops
the chain. After all traces succeed it launches `saccade-p1f21-eval-recovery4`
with the same serial recovery worker, 10 GiB MemoryHigh, 11 GiB MemoryMax and
hard-failure hook. This is a queue-order change only; no checkpoints, training,
measurement populations or calculations change.
