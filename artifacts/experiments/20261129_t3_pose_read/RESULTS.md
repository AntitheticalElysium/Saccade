# World-T3 on a new view of an old place

Frozen update 3,000 and update 500, using the original paired DEV requests.
There were 1,562 archived cells from unwritten poses (280 requests, 32 episodes)
and 1,207 at written poses. Recorded motion was used throughout. The probe fits
no weights. Stored values in the CPU replay are one-hot terrain, so its reported
accuracies diagnose the memory computation, rather than measure denoising.

## Geometry is available and unused at the read

T3 computes a single key from the phase embedding of the camera centre. It uses
Saccade's frozen frequency matrix, and omits the camera's learned per-cell phase
offsets. The offsets, combined with the frozen camera-centre phase, recover the
source screen slot of the latest historical sighting for all 1,562 unseen-pose
archived cells given the donor frame. The same-cell angular cosine averages
0.9969 over requests. For the best-covering single donor, correspondence is
correct on all 1,528 supported cells. The weakest supported match has cosine
0.9901 and the strongest unsupported match has cosine 0.5307 on this panel.

One past written camera pose contains 97.82% of these cells if the pose is
chosen to maximize evidence coverage (one per request). The closest written pose
with a recency tie-break contains 35.02%. Even choosing among equally near poses
with access to the target cell mask gives 57.94%. The highest cosine over raw
pose phases contains 29.07%. The mean over the eight learned projected key
rankings is 21.92%, and the written pose with the largest absolute ridge
coefficient covers 25.26%. This coverage check judges the ranking, and does not
mean T3 actually uses a cosine top-one read.

The nearest written pose is typically two moves away (median Manhattan
distance). The best evidence-covering donor is three moves away at the median.
The raw phase and learned projected cosine maxima are around eleven moves
away. The position code supplies good cell correspondence given a donor, and
whole-pose cosine is a poor proxy for evidence coverage in this panel.

## Separating the read address from the slot mapping

Same historical writes and saved per-layer write weights. The results below
average the eight banks over the same 1,528 unseen-pose cells supported by the
chosen donor. Repeated pose keys are pooled exactly by weight. The replay
compares the learned keys with unprojected Fourier features at matched RMS norm.
The learned latent prior does not enter this terrain-label replay.

| Query and slot operation | Trained key | Raw phase key |
|---|---:|---:|
| Native query at the unwritten target pose | 38.86% | 29.07% |
| Query a written donor, keep screen slots | 52.04% | 49.10% |
| Same exact donor read, align its screen slots | **97.21%** | **91.00%** |
| Align all overlapping contributors, retain native signed coefficients | 61.94% | 50.07% |

With the trained features, changing only the slot mapping of the donor read gives
+45.17 percentage points [40.17, 49.56], paired episode bootstrap. Querying the
donor without aligning its slots gains +13.18 points [9.58, 16.75] over the
native query. At written poses the learned native read gets 98.55%. Update 500
gives 39.04%, 52.17%, and 97.49% on the first three unseen-pose arms respectively.

The actual ridge read blends entire views with the same signed coefficients at
every screen slot. With the pose feature \(\phi\), write weight \(w_i\), inverse
correlation state \(P_t\), and screen slot \(s\), the sensitivity of the read at
slot \(s\) to stored value \(v_i[s]\), holding keys and write weights fixed,
is \(w_i\phi(p_i)^T P_t\phi(q)\). This scalar is shared across slots. The bank
never gathers a different donor slot for a shifted cell.

At unwritten poses, the average per-request absolute
coefficient sum is 11.22, versus 1.48 at written poses. The share of absolute
weight from keys whose views cover a target archived cell averages 14.44% at
unwritten poses and 81.81% at written poses. These are measures of signed ridge
extrapolation and coverage, rather than probabilities or attention weights.
The normalizer and coefficients were checked against the primal ridge solution.

The problem is therefore twofold in the controlled label replay. The direct
query overweights views with limited evidence for the needed cells, and a
correctly queried donor still needs to move the evidence to the target slots.
Changing the key projection alone cannot move individual elements of a stored
view within this readout. The denoiser could in principle learn to interpret
contextualized values implicitly.

## Which part follows the paper

[World-T3 §3.2.2](https://arxiv.org/html/2610.17434#S3.SS2.SSS2) queries the
fast weights with the target camera raymap. Its regularized read has no explicit
operation to align a selected donor to a new view. The published system also
conditions each backbone layer on spatially resolved camera rays (§3.1).
Its quantitative revisit protocol pairs identical requested camera poses (§4.1),
and training explicitly retraces trajectories (Appendix C.3). Appendix A shows
three qualitative approximate returns from one clip. The paper provides evidence
of approximate transfer in that example, but its exact-pose scores do not
establish generalization to Saccade's unseen poses.

On Saccade's TRAIN split, excluding monitor episodes, unwritten-pose archived
visits account for 1,525,195 cells across 2,439,791 frames. That is 56.0% of
archived revisits but only 0.99% of map cells. This is a count of opportunities,
not a measure of their gradient contribution. It is consistent with the
projector learning repeat-view recall without learning shifted retrieval.

## Frozen denoiser and real fast weights

The same paired requests and noise as the saved update-3,000 evaluation.
All original raw evaluation arrays are bit-identical in the rerun. These
arms intervene only on the target frame, at the 1,528 archived slots covered
by a single chosen earlier donor. All 1,562 unseen-pose archive cells enter
the score, including the 34 unserved ones. Other reads and previous context
stay fixed. Donor selection and alignment use recorded geometry.

| Read supplied | Unseen-pose archived error vs native T3 | At pure noise |
|---|---:|---:|
| Query the trained bank at the written donor, same screen slots | +6.04% [+2.68, +10.04] | +1.42% [−3.22, +6.21] |
| Align that exact same bank read to the target slots | **−30.15% [−34.64, −26.34]** | **−27.27% [−31.95, −23.80]** |
| Align the observed projected values from the same donor, bypassing the bank | −31.70% [−36.09, −27.72] | −29.06% [−33.60, −25.59] |
| Latest observed value per archived cell, potentially multiple donors | −34.44% [−38.60, −30.32] | −30.33% [−35.29, −26.50] |

The aligned bank read improves all 32 episodes with unseen-pose archive cells.
Changing only the slot mapping of the same recovered values reduces the
unseen-pose loss by 34.13% [28.94, 39.84] relative to their unaligned injection.
The aligned bank read has 2.27% [1.07, 3.41] more error than the aligned
observed values from the same donor. In aggregate the single-donor bank read recovers
88% of the loss reduction in the per-cell latest-sighting oracle. Full loss is
1.68% lower than native T3 and new-cell error is 0.11% lower on this intervention.
This oracle only serves archived cells. It cannot establish automatic
rejecting of inappropriate reads on unknown cells.

The current bank therefore holds usable values at the written viewpoints.
The native shifted-view query fails to bring those values into the required
slots. A source-aware read would need both a way to find helpful old views
and to transport their evidence. The replay uses an evidence-coverage oracle
for the former, so it does not validate any deployable selection mechanism.

## Reproduce

```bash
LOC_DEVICE=cpu JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  .venv/bin/python -m artifacts.experiments.20261129_t3_pose_read.audit 3000

MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python -m artifacts.experiments.20261129_t3_pose_read.latent_audit
```

Checkpoint `model_3000.pt` SHA-256
`74f4c9b23d3c31098fa16254a43c03c0913f526e7997a8ec566eaed604088f26`.
