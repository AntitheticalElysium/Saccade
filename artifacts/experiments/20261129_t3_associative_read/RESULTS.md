# Associative placement on the frozen World-T3 checkpoint

The native fast weights and denoiser are the saved update-3,000 model. The
motion input is the recorded relative displacement, as in the original T3
replay. In inference the pilot uses Saccade's calibrated world-cell mask,
learned motion frequencies, and learned camera offsets. The selector receives
the resulting phase codes and causal episode metadata. It reads neither the
evaluator's geometry nor its raw historical values.

For each target cell, compute its camera phase plus its learned cell offset.
Match that address against the same code at every cell of past written
poses. The winner names both an old camera phase and a value slot. Query the
trained T3 bank at the selected phase, and supply the selected value at the
query cell. Sparse output-row reads use the existing causal ridge factors.
In the local competition arm, the same similarity can also select a pose
from the native temporal window and leave that cell to the original path.

The null score was fitted before DEV from 59,148 top-key scores on 64 TRAIN
episodes with no match labels. The two learned centres were 0.40990 and
0.99959 and the fitted decision boundary was 0.70474. The prototype
maintains a causal pose log and collapses duplicates during search.

An isolated check replaced the evaluator's labels and stored observation
values with objects that raise on access, and changed later phase codes.
The selected reads were bit-identical. The sparse read matched the dense
bank rows within 2.4e-6 on that fixture. An initial panel pass revealed that
the probe had retained only the last microbatch's history. Its results were
discarded. A continuation check across both microbatches passed after the
fix. The final panel also checks each logged read's occurrence time and
write eligibility.

## Held-out frozen denoising

Original panel of 2,080 requests from 34 DEV episodes. All original evaluator
arrays, including native T3 predictions and the controls, reproduced bit for
bit. The sparse row read agrees with the native query on the same rows within
0.000421 maximum absolute error. Percentage changes below are against
native T3 with the same fixed weights and noise, with paired episode intervals.

| Read | Archived, unseen pose | Archived, exact pose | New (as scored by the original panel) | Full loss |
|---|---:|---:|---:|---:|
| Same selected donor, unchanged slots | +6.95% [+2.64, +12.10] | −0.03% | +1.06% | +0.62% |
| Learned address, matched slots | **−32.53% [−37.02, −28.85]** | −0.03% | +1.01% [+0.32, +1.78] | **−2.97% [−3.48, −2.49]** |
| Learned address and local competition | **−31.76% [−36.25, −28.13]** | −0.03% | −0.06% [−0.32, +0.19] | **−1.98% [−2.41, −1.55]** |

At pure noise the local competition arm improves unseen poses by 29.39%.
The two aligned arms improve all 32 episodes with these returns. Aligning
the same selected donor values lowers unseen-pose loss by 36.92%
[32.04, 42.63] against the same-index control. The local competition arm keeps
92% of the earlier per-cell oracle's 34.44% gain and retains native T3's
exact-pose benefit. Native T3's new-cell penalty against empty memory remains
(+4.03% with the local competition arm). The intervention uses native T3
for unmatched cells, so improved donor alignment need not remove that penalty.

Geometry was applied after routing to check correspondence. Both arms
correctly serve every one of the 1,562 unseen-pose and 1,207 exact-pose
archived cells. Every accepted association matches in this panel, 115,096
without local competition and 35,812 with it. Neither arm accepts a match
for any of the 2,922 genuinely first-seen in-map cells. The original
`new` mask also includes 820 out-of-map sites, some of which have earlier
matching sightings. None of these masks enter the reader.

Local competition reduces median distinct bank donor poses from 5 to 1
over all requests served by the unguarded route, with p90 from 15 to 8.
On requests with archived cells at an unwritten pose, the median goes
from 14 to 9 and p90 from 21 to 14. This is an executable placement fix
in recorded-motion replay. The pose log grows with the episode, and the
prototype examines it exhaustively. Inferred motion, a bounded index,
and integrated training and dream cost are still open.

## Reproduce

```bash
LOC_DEVICE=cpu JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -m artifacts.experiments.20261129_t3_associative_read.probe fit

MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python -m artifacts.experiments.20261129_t3_associative_read.probe
```

Use the `report` argument with `LOC_DEVICE=cpu` to rescore the saved
read and routing arrays.
