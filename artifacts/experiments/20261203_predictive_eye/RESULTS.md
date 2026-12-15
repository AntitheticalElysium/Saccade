# Paired predictive credit on natural Craftax histories

## The predictor improved. The native fine-evidence gate failed.

Both CPU fits completed 600 updates and selected update 600 by NLL
on 16 disjoint TRAIN validation episodes. The 4,224 training pairs
come from 96 TRAIN episodes. The panel contains 3,774 pairs from 48
held-out DEV episodes. The selectors and intervention are in
[PLAN.md](PLAN.md). No eye policy was trained after the native gate
failed.

The native TSP validation score fell from 1.72589 to 1.54614 nats
per RGB component (10.4%). The direct control went from 1.72587
to 1.52812 (11.5%). Both improved on the frozen checkpoint,
so the optimizer fallback wasn't needed.

The table shows held-out NLL after prior blur minus NLL after
prior fine, in nats per RGB component. Positive values favour
looking at full acuity. The intervals are paired 95% episode
bootstraps.

| Target | Pairs | Frozen native | Trained native | Trained direct |
|---|---:|---:|---:|---:|
| Whole next frame, uniform gaze | 1,440 | −0.000430 | −0.000596 [−0.000895, −0.000317] | +0.000155 [+0.000128, +0.000181] |
| Stable creature cells at night | 141 | −0.000820 | −0.001218 [−0.003134, +0.000470] | +0.002441 [+0.001646, +0.003327] |
| Unchanged body counters, bottom-left look | 755 | +0.000632 | +0.000026 [−0.000312, +0.000387] | +0.003485 [+0.003105, +0.003851] |

The night set covers 162 cells in 45 episodes. It selects a crop
from the source frame's visible creatures, then scores the same
screen cells where creature kind stayed the same and the camera
stayed put. This selection and the labels enter evaluation only.
Subtracting the native fine-minus-blur effect from the direct one
on the same night cases gives +0.003659 [+0.001792, +0.005741].
The direct gain is small in absolute terms (0.065% native-scale
NLL on this night subset).

The direct arm holds the recurrent input to the blurred branch
for both predictions and varies only the directly supplied old crop
tokens. Its gains establish that some future-predictive evidence
exists in the fine tokens, conditional on the actual next periphery.
The native arm adapts the existing TSP head on both belief variants
and learns to predict better overall. The fine branch still gives
no gain. This points to the route from incoming glimpse through the
carried belief into the readout. The experiment freezes perception,
belief formation, and its carry. It leaves open whether jointly
training belief formation or adding the planned fine-memory route
recovers the gain. The direct control's local spatial correspondence
is a diagnostic and only shown helpful on the tested targets.

Reopened each fitted checkpoint and reproduced its paired readings.
Gathering the selected pixels from the full target bank reproduces
the canonical crop targets bitwise. All runs use the existing CPU
Mamba-3 reference. It approximates CUDA rounding. The next real
coarse view is common to both arms. This is a conditional next-crop
prediction test.

## Reproduce

```bash
export CUDA_VISIBLE_DEVICES='' LOC_DEVICE=cpu JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
base=artifacts.experiments.20261203_predictive_eye
.venv/bin/python -m "$base.collect" train --episodes 96
.venv/bin/python -m "$base.collect" val --episodes 16
.venv/bin/python -m "$base.collect" dev --episodes 48
.venv/bin/python -m "$base.fit"
```
