# Result authority and reproduction

Primary: `artifacts/eda/pi_dynamics_diagnosis_v1/fan_scores.json` (expected scores over 32 simulator futures); `diagnosis.json` (single-factual-future and counter/event/camera diagnostics); `localization.json` (fresh-history events); `qualification.json` (lighting, reader-held-out and H1 support checks). The report labels which estimand each number uses.

All scripts use existing sources/checkpoints as read-only inputs and hide CUDA. No learned model is invoked by these additions. CPU numerical libraries use four threads. New outputs are confined to this source directory and `artifacts/eda/pi_dynamics_diagnosis_v1`.

From the repository root:

```sh
for script in replay_truth_cpu decode_cpu state_flags_cpu analyse_cpu fan_cpu score_fan_cpu localization_cpu qualify_cpu make_figure_cpu integrity_cpu; do
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python "artifacts/experiments/20261018_pi_dynamics_diagnosis/${script}.py" || break
done
```

Simulator replay/fan scripts reuse a complete result only if its recorded input contract matches. The extended fan validates all 6,400 H1 outputs against the original forks; terminal absorption and energy-score arithmetic have independent checks. Saved forecast semantic decoding is bit-equal to the prior assessment’s overlapping outputs. The integrity script verifies new source/input pins and all upstream matched-execution contracts for D and plain PI1/2, including original checkpoint hashes and zero BN counts.

An intermediate CPU analysis edit failed before publishing results because a movement-local variable was inserted in the wrong loop. The trace is preserved in `analyse_flags_failed.log`; the corrected analysis was fully rerun. No reported conclusion depends on that failed execution. The final figure was visually inspected.

The prior actor-pilot recommendation is superseded by the current user instruction to defer it. No actor pilot, scheduler or training job was created.
