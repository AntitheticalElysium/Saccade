# Reproduction

## What can be checked without a GPU

From the root of the checkout, run `OPENBLAS_NUM_THREADS=1 .venv/bin/python artifacts/experiments/20261217_active_recollection/verify.py`. This uses NumPy, the JSON reports and the compact `paired.npz` archive. The archive holds per-episode numerator, denominator and reference totals. Verification recomputes the estimates, supports and 95% intervals by resampling paired episodes. It does not require the original checkpoints and it cannot test whether the original environment or neural computations were correct. Source scripts, positive controls and the local arrays let a reviewer go further.

## Complete reconstruction

Use base `32c6deb2` plus this folder. Frozen Craftax Classic world 1 checkpoint 10, existing S1 reader, gaze tapes, the coefficients in [learned place read](../20261217_learned_place_read/), and the training and DEV archives must be available locally. Reconstruct the [preceding experiments](../20261217_memory_in_action/REPRODUCE.md) first. Their motor fits, rollouts, panels and ordered per-address calibration arrays are dependencies. The source database is local. No FINAL data is used. The many-gigabyte `run/` directory remains outside Git. Use an isolated fresh checkout for reproduction. A run with partial results reuses completed blocks and existing model weights in its own directory. Never mix checkpoints or split orderings.

Here is a serial sequence. In the investigation we overlapped independent workers on a 6 GiB RTX 3060 Laptop GPU and a 31 GiB host. The scripts check available RAM before large allocations. Some CPU experiment processes ran pinned to four cores. Timings during contention are not standalone training benchmarks. A CUDA path is indicated by `study_cuda` even when only part of the computation requires it. Use separate processes because some scripts install the learned place route or the CPU Mamba implementation in memory.

```sh
export PYTHONPATH=. JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1
export OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR=/tmp/ap1-rover-plots
study=artifacts.experiments.20261217_active_recollection
study_cpu() {
  threads="$1"
  target="$2"
  shift 2
  CUDA_VISIBLE_DEVICES="" MKL_NUM_THREADS="$threads" OMP_NUM_THREADS="$threads" nice -n 10 .venv/bin/python -B -u -m "$study.$target" "$@"
}
study_cuda() {
  target="$1"
  shift
  MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -B -u -m "$study.$target" "$@"
}

# Original v3521, reread the same factual gaze tape under common noise.
study_cuda paired --test
study_cuda paired

# Correspondence, ranking and accepting a query.
study_cpu 2 associate
study_cpu 2 search
study_cpu 2 refuse
study_cpu 2 familiar
study_cpu 2 calibrate
study_cpu 2 orientation
study_cpu 2 conflict
study_cpu 1 remove
study_cpu 2 present
study_cpu 2 dense
study_cpu 2 reliability
study_cpu 2 update

# Factual prefixes, every legal crop and actual action consequences.
study_cpu 2 sites
study_cpu 2 engine
study_cuda acquire valid --test
study_cuda acquire valid train
study_cpu 2 look pack valid train
study_cuda acquire dev --test
study_cuda acquire dev
study_cpu 2 look pack dev
study_cpu 2 look train current temporal integrated sparse ordinary delayed act_current act_integrated --cpu
study_cpu 3 look train pair_temporal pair_integrated --cpu
study_cpu 3 look eval --cpu
study_cpu 2 eye_grade
study_cuda live --test
study_cuda live
study_cpu 1 roundtrip
study_cuda live --confirm
study_cpu 2 remember --select
study_cuda remember --test
study_cuda remember

# Natural command tapes, preserving matched histories under altered feedback.
study_cpu 2 rules train dev
study_cuda law train
study_cuda law dev
study_cpu 2 law --reader
study_cpu 2 law --report
study_cpu 1 compare_law --linear
study_cuda compare_law

# Spatial reversals and crossed initial outcomes.
study_cpu 2 forks
study_cuda replay
study_cpu 2 scenario --prompt
study_cpu 2 scenario
study_cpu 2 outcome_path
study_cpu 2 shortcut --erase
study_cpu 2 shortcut
study_cpu 2 hidden
study_cuda hidden --read
study_cpu 2 hidden --score
study_cpu 2 episodes extract p --cpu
study_cpu 2 episodes extract natural --cpu
study_cuda events valid train dev simple hidden
study_cpu 2 events valid train dev simple hidden --merge
study_cuda episodes fit p
study_cuda episodes fit natural
study_cpu 2 observed

# Additional counterbalanced encounter histories. All readers trained on TRAIN only.
study_cpu 2 curriculum
study_cuda curriculum --encode --test
study_cuda curriculum --encode
study_cpu 2 learn --encode
study_cuda learn
study_cpu 2 isolate
study_cpu 2 relate --prior
study_cpu 2 relate
study_cpu 3 match
```

## Implementation controls

- The G1 test first repeats the same computation without a treatment. With ordinary reductions a few values differed by several millionths. The paired run requests deterministic algorithms and checks parity before scoring.
- A smoke run caught a duplicated episode index in the counterfactual eye history. The corrected code indexes a carry by site, and uses the batch of alternatives within that site. The original failed validation stopped before its first output block. The successful run checks all candidate-outcome scores against the native scorer and the smoke tests reverse candidate order.
- Causal recurrent scans with different batch lengths and segment boundaries vary numerically. The direct sensory replay threshold initially halted one training block above 0.015 RMS. The disambiguation checks reproduce the very same numerical grouping of the candidate and separately compare downstream motor probabilities with the uninterrupted scan. A saved block requires both checks when the original threshold is reached. See `audit_*.json` for actual discrepancies. The score of a factual crop is distinct from the factual hidden-state comparison.
- Changing the current fixation and the unseen sharp crop leaves the exposed pre-look physical features identical in the smoke test. Subsequent events cannot reach the event query. The response scorer separately checks that exchanging the order of its two potential futures simply exchanges its answers.
- Explicit government of the devices matters. On CPU, the first-event intervention uses the reference Mamba implementation in the earlier AP1 integration directory. On GPU, the delayed-return smoke caught a device mismatch before the intervention was run. The additional equipment experiment first caught an extra axis on its common random tape in its smoke. Incomplete smoke runs do not supply results.
- Uncertainty concerns sampled episodes for this fixed world and the specified trained policies. The same root appears multiple times in several designs. Only the root is resampled. Multiple fits or samples within a game do not independently increase the game count. Intervals are pointwise. The explicitly identified follow-ups reuse DEV and do not constitute a new held-out benchmark.

## Additional tests, after the first controlled comparisons

Use the same definitions and working directory as above. The equipment test initially had an extra dimension in the simulator key array. The corrected version checks the true forks. The delayed challenge has a stricter eligibility condition described in [the study record](PLAN.md). Keep the first test and its zero eligible cases before extending the same histories. The CPU reference for the four-attempt encoder is slow, so only its smoke runs there.

```sh
study_cpu 1 mechanism
study_cpu 2 stress --test
study_cpu 2 stress
study_cpu 2 stress --encode --cpu --test
study_cuda stress --encode --test
study_cuda stress --encode
study_cpu 3 stress_score
study_cpu 1 separate
study_cpu 2 broad
study_cpu 2 direct
study_cpu 1 tape

study_cpu 3 attempts
study_cuda attempts --encode
study_cpu 3 attempts --late
study_cuda attempts --late --encode
study_cpu 4 reactivate

study_cpu 3 utility --prepare dev valid train
study_cpu 3 utility
study_cpu 3 utility --prepare dev valid train --ordinary
study_cpu 3 utility --ordinary
study_cpu 3 utility --prepare dev valid train --exposed
study_cpu 3 utility --exposed
study_cpu 2 choice_report

study_cpu 3 address --prepare --test
study_cuda address --test
study_cpu 3 address --prepare
study_cuda address

study_cpu 1 export --extended
OPENBLAS_NUM_THREADS=1 .venv/bin/python artifacts/experiments/20261217_active_recollection/verify.py
study_cpu 1 graph
```

The single-interaction validation in the ambiguity treatment uses `baseline_code_*.npz`. Those are fresh encodings of the earlier original games under exactly the same fixation random tape as the additional-attempt arm. The delayed challenge checks equality of all original frames before accepting the continuations. The fitted utility models use the names `value_*.pt`, separate from the fixed controllers.

During the original investigation, the return process stopped with exit code 143 after 76 complete pairs. It resumed at the next pair with its original pair-indexed seed. The scoring pass checks exact equality to the sorted manifest of 950 before reporting results. The additional ordinary-action input builder also needed a correction for a singleton last batch. Both full runs completed from the recorded inputs. The live test uses blocks of eight reset keys and one complete output file per block. Keep that batch size to reproduce the streams.

The raw arrays and paired totals permit two levels of verification. With local inputs, rerunning `export --extended` rebuilds the paired statistics from the model decisions, test cases, eligibility masks and simulator payoffs. With only the compact Git files, `verify.py` independently recomputes estimates and intervals. The point estimates average per-fit policy outcomes unless stated otherwise. This is different from taking the maximum score across fits or presenting a selected fit.
