# Same-window evidence and the repeat drive

## Paired CPU result

The probe used the original eye readout's 48 DEV episodes, with 1,440
bottom-left interventions and 440 creature-window interventions at each
checkpoint. The only change between branches at the first look was fine
versus blurred evidence at the same fixation. The branches had the same
incoming recurrent state, real periphery, record, action, and outcome.
The common history used the trained eye's approximate 80% point mass
plus uniform exploration. The experiments used the project's CPU Mamba-3
reference with its approximate GPU rounding.

On the 742 stationary cases with all six HUD slots unchanged between looks:

| Reading | P1.5 start | Eye at 3,000 |
|---|---:|---:|
| Corrected-belief distance at the first look | 2.119 | 1.873 |
| Post-action, pre-observation distance at t+1 | 0.731 | 0.604 |
| Fraction of original L2 distance remaining | 34.48% [33.48, 35.61] | 32.26% [31.27, 33.35] |
| Held-out pre-look digit NLL improvement from fine evidence, nats per digit | +0.00787 [0.00367, 0.01199] | +0.00486 [0.00125, 0.00843] |
| Repeat-drive reduction due to prior fine look | −1.28% [−1.71, −0.85] | −0.82% [−1.20, −0.48] |

Intervals are 95% episode bootstraps. Readout probabilities improved
slightly. Exact-digit accuracy was essentially flat. The retained L2
fraction is a geometric displacement ratio and does not estimate the
fraction of information retained.

The trained eye still pays 1.856 for the repeat look after acquiring a
pixel-identical crop one step earlier. With prior blur it pays 1.845,
a reduction from prior fine of −0.56% [−1.32, +0.12] on 188 cases.
At the first look, the raw drive in the trained model averages 1.642
on counter-change frames and 1.923 on frames with no change in the
three body counters. The unchanged mean is high even though this
observational split also varies the underlying state and lighting.
The exact pixel repeats provide the stronger control on novelty.

On 103 stationary creature-window cases with unchanged creature
occupancy, the trained eye retains 50.8% of its initial displacement.
The repeat drive stays near its original value. See the machine-readable
results for this subset's bootstrap interval.

## Native pre-look forecast

Two common noise draws at each of 394 sites. The next real frame is
revealed only to the scorer. The eight past frames, prior noise,
previous action, and pre-observation record are shared. The only
forecast-conditioning change is the t+1 predicted belief. The CPU
prefix-cache path matches the ordinary chunked window to 3.28e-6 in
an independent check. Swapping all fine context tokens leaves the
physical forecast bit-equal.

The held-out decoder can use the retained counter evidence. The native
four-step forecast gives no dependable improvement across the complete
HUD sample. For the trained world the first denoising call improves
stationary unchanged HUD error by 3.46% [−0.24, +6.46]. The four-step
mean for that subset goes the other way, worsening by 11.21%, with
two cases (local episode indices 36 at t=56 and 20 at t=48) accounting
for 97.7% of the net error increase. The median paired loss increase
is 2.78e-7. This panel does not establish a uniform forecast penalty.
It shows that an effect on belief and a probability
improvement in a separate reader need not improve the native sampler.

## Sensitivity

On the trained checkpoint, changing the common history to uniform gaze
left 31.58% of the initial displacement in pre-look belief. Pre-look
digit NLL still improved by 0.00493 nats per digit [0.00116, 0.00867]
on the stationary unchanged HUD cases, and the repeat drive increased
0.73% [0.38, 1.11] after prior fine.

With the original point-mass history and CPU BF16 autocast, 32.68% of
the displacement remained. NLL improved by 0.00460 [0.00097, 0.00821]
and the repeat drive increased 0.93% [0.58, 1.31]. These two checks
use the full 48 episodes for retention and drive. The native forecast
was measured on the primary FP32 CPU path.

The evidence separates partial retention from the repeat drive.
The first look leaves a measurable, partly readable trace. Yet the
reward for looking again remains roughly as high, including after
pixel-identical acquisition. The current reward therefore cannot
serve as a measure of new evidence even in cases where some evidence
survives. This experiment does not establish that P1.5 retains all the
detail an eye should use or that the eye and memory would learn this
jointly in AP1.

## Reproduction

Use the project environment with CPU-only settings.

```bash
export CUDA_VISIBLE_DEVICES='' LOC_DEVICE=cpu JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
dir=artifacts/experiments/20261203_eye_evidence_cpu
.venv/bin/python -m artifacts.experiments.20261203_eye_evidence_cpu.probe start --out "$dir/start.npz"
.venv/bin/python -m artifacts.experiments.20261203_eye_evidence_cpu.probe 3000 --out "$dir/eye_3000.npz"
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m artifacts.experiments.20261203_eye_evidence_cpu.analyse \
  "$dir/start.npz" "$dir/eye_3000.npz" --out "$dir/results.json"
.venv/bin/python -m artifacts.experiments.20261203_eye_evidence_cpu.probe 3000 \
  --uniform --no-forecast --out /tmp/saccade_eye_1203_uniform.npz
.venv/bin/python -m artifacts.experiments.20261203_eye_evidence_cpu.probe 3000 \
  --bf16 --no-forecast --out /tmp/saccade_eye_1203_bf16.npz
.venv/bin/python -m artifacts.experiments.20261203_eye_evidence_cpu.analyse \
  /tmp/saccade_eye_1203_uniform.npz /tmp/saccade_eye_1203_bf16.npz --out "$dir/sensitivity.json"
```

The analysis fits one four-fold episode-held-out decoder per stage
and digit, shared by the two branches within every fold.
