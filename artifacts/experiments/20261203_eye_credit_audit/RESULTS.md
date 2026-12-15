# Gaze credit, exposure, and the effect of fixation on training

All tests use existing data and frozen checkpoints. The eye and world
training runners are untouched. CUDA is hidden for these processes.

## Extra supervision has a measured local effect

On two real frames, a direct autograd check of the trans-saccadic pixel
loss found nonzero gradients at precisely the nine selected coarse
site outputs. Its gradient to the current fine tokens was absent.
The fine reconstruction loss trained all nine acquired fine tokens.
In normal training both losses share encoder and decoder parameters
across locations. The gaze choice is discrete. In this pilot the gaze
loss uses the detached belief-displacement drive.

The 2,000-update eye and chooser checkpoints were compared on the
same crops from 48 held-out episodes. These are same-frame foveal
reconstruction MSE, lower is better. Intervals are paired 95%
episode-bootstrap intervals.

| Window | Eye vs chooser | Eye vs P1.5 start |
|---|---:|---:|
| Bottom-left, eye's fixed window | −6.08% [−6.61, −5.63] | −6.96% |
| Far-right HUD window | +61.95% [+53.52, +70.74] | +60.52% |
| Random map window | +1.87% [+1.71, +2.04] | +0.67% |
| Creature-rich map window | +2.66% [+2.21, +3.22] | +1.12% |

This is a comparison of the complete pilot arms. Training also changed
the gaze-forecast teacher and introduced gaze gradients into shared
blocks. The comparison does not isolate fixation exposure from those
changes. Reconstruction quality measures encoding and decoding the
acquired patch. It leaves later use and gaze quality separate.
See local_grounding.json for day/night splits.

## Available and acquired examples

Reconstructed the 3,072,000 physical training-frame visits from
the start checkpoint's saved streams, through the original stream
advance code. Replaced frame I/O with label indices matched by shard,
slot and episode length. Both evaluated policies use the same tape.
The tape has 2,125,361 distinct frames.

After update 150, 971,474 of the remaining 2,918,400 visits were at
night. In 737,390 of those night visits a legal crop covered a
creature. These are the expected acquired crop counts:

| At night, after update 150 | Uniform gaze | Fixed bottom-left plus 20% uniform floor |
|---|---:|---:|
| Map-only crop covers a creature | 138,447 | 27,689 |
| Any crop, including HUD overlaps, covers a creature | 164,871 | 82,045 |

These are expected draws from fixed policy distributions, not logged
gaze or fine-exclusive counts. The bottom-left crop includes part of
the bottom map row. The earlier probe's creature-only category
explicitly excludes HUD-overlapping windows.

The REINFORCE score on the executed probability has a suppression
factor. Writing s for the learned softmax and q = .8 s + .2/49,
the derivative of log q(i) is (.8 s(i)/q(i)) times the derivative
of log s(i). Plugging the mean recorded log-odds (−16.675) for a
static map-only creature window into the factor gives 1.1e-5.
This is an illustration at the reported odds, not an average
policy gradient or a count of exactly uncredited actions.
The uniform component still samples those locations for the world losses.

## Log-score credit using the predictor already trained

From the same-window fine/blur CPU experiment, score the real crop one
step later with P1.5's own trans-saccadic head. The branches read
identical real next periphery and lighting. The target crop is held
out from both predictions. In the primary comparison, the camera
stays put and the HUD content or creature grid in the window stays
unchanged. Select actual creature cells for the mob statistic.
The difference is NLL after previous blur minus NLL after previous
fine, in nats per RGB component. Positive is better with fine.

| Target | Pairs | P1.5 start | Eye at 3,000 |
|---|---:|---:|---:|
| Stable three body counters | 742 | +0.00044 [+0.00008, +0.00081] | +0.00116 [+0.00072, +0.00160] |
| Stable creature cells at night | 44 | −0.00081 [−0.00349, +0.00101] | −0.00160 [−0.00596, +0.00084] |

This readout asks what the previous glimpse adds after seeing the
actual next periphery. The earlier four-step CPU forecast asks what
it adds before that periphery. The 44 cases limit inference about
noisy or newly appearing creatures. The tested score has no reliable
positive mob signal in this bank. This is a readout limitation
and does not establish a lack of informative crops. See the
11-02 conditional fine-information audit for the sensory upper bound.

## Reproduce

```bash
export CUDA_VISIBLE_DEVICES='' LOC_DEVICE=cpu JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
.venv/bin/python -m artifacts.experiments.20261203_eye_credit_audit.audit
.venv/bin/python -m artifacts.experiments.20261203_eye_credit_audit.training_exposure
.venv/bin/python -m artifacts.experiments.20261203_eye_credit_audit.local_grounding
```

The likelihood test requires the saved pair arrays from
20261203_eye_evidence_cpu. The reconstruction test reads the two
model_2000.pt pilot checkpoints and the original P1.5 start.
