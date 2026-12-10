# Where fine evidence gets weak in P1.5

All four native CUDA arms completed 320 matched updates. The extra
warm-gradient check also completed. Nothing in the canonical model
or training recipe was edited. The CUDA chain used one capped service,
peaking at 3.2 GiB host memory and 2.09 GiB CUDA allocation. The
separate warm audit peaked at 4.00 GiB CUDA allocation. The first
launcher used a filesystem path as a Python module name and exited
before model work. The corrected launcher completed.

## The largest readability drop is before the recurrence

A paired source-occupancy reader saw the same local coarse tokens,
lighting, position and blurred history. Only the indicated source
representation varied between the fine and blurred branches. Scores
are NLL improvements on 720 occupied night cells in held-out DEV
episodes. Positive means the fine variant correctly predicted
occupancy better. Empty-cell controls are saved in run/retention.json.

| Supplement to the common reader | Fine advantage, nats [95% episode interval] |
|---|---:|
| Local fine token | +0.20113 [+0.16509, +0.23986] |
| Local spatial fusion, CPU BF16 reproduction | +0.14591 [+0.10071, +0.19139] |
| Global percept embedding, before Mamba | +0.01558 [+0.00993, +0.02183] |
| Corrected Mamba output, after the percept token | +0.00828 [−0.00036, +0.02136] |
| Mamba output after the action token | +0.00540 [+0.00279, +0.00836] |

The direct fine token helps on naturally sampled uniform looks too
(+0.19646 nats across 102 occupied night cells). It is a considerably
stronger signal than the local reader gets from the global embedding.
The post-action output still gives a small readable signal, alongside
a small false-positive cost on empty cells. The readers measure
accessibility in different representations. They do not measure
information conserved or prove that the internal carry erased it.

For each fixation the 576 crop values feed a rank-256 linear map
into the global percept embedding. The median sampled fine-minus-blur
perturbation has 56.5% of its squared norm in that map's row space
(562 night creature views). The other part is annihilated by the
current map. This is directional geometry, not a measure of semantic
information loss. The calculated and observed embedding differences
have median cosine 0.970 across those views.

## Opening belief helps the contrast a little. Adding the heads hurts.

The paired native objective is RGB MSE on the same nine future cells
in both branches, with common real next periphery and lighting.
All arms use the same training sites and evaluate full real prefixes.
Positive gains mean that fine reduced the error relative to blur.
The night sample is the prior experiment's 141 stationary creature
cases across 45 episodes. Whole-frame scores use 1,440 uniform
DEV gaze probes. Likelihood is in nats per RGB component.

| Arm | Whole-frame NLL gain | Night creature NLL gain | Night creature MSE gain |
|---|---:|---:|---:|
| Frozen belief, trained predictor | −0.000896 | −0.001142 | −3.068e−6 |
| Open belief, paired objective | +0.000037 | +0.000665 | +3.631e−6 |
| Open + regular G1/G2 | −0.000148 | +0.001811 | +3.750e−6 |
| Open + regular G1–G5 | −0.000346 | −0.001664 | −2.345e−6 |

- Open versus frozen improves whole-frame likelihood gain by
  +0.000932 [+0.000437, +0.001442]. The night likelihood gain
  difference is +0.001806 [−0.001352, +0.004936]. Open's own
  absolute gains stay close to zero. Its improved night MSE
  contrast includes a rise in blurred error, and does not establish
  a fine-branch error reduction.
- Adding visual losses gives no clear change in marginal fine value.
- Adding the three head losses to the same visual arm reduces the
  night marginal gain by 6.094e−6 MSE [0.144e−6, 11.427e−6].
  For NLL the gain difference is −0.003475 [−0.008209, +0.000193].
  The absolute fine-branch NLL worsens +0.016511 [+0.006607, +0.026363],
  and the blur branch worsens too. This is a training effect under
  the tested setup, not just a large gradient norm.
- This intervention uses short optimization contexts and fixed
  auxiliary heads. No arm established a dependable positive absolute
  likelihood gain to train gaze on.

## The head gradients also dominate with the saved warm carry

The short-context training probe had a median head-to-paired gradient
norm ratio of 3,783x in the mixers. Reactive reward and continuation
were the largest contributors there. This overstates the practical
ratio for the normal warm trajectory.

In eight four-lane microbatches from two actual P1.5 chunks resumed
with the saved record, belief and optimizer-era weights, the weighted
G3/G4/G5 gradient into the mixers was a median **62.2x** the paired
foveal gradient (range **23.7–151.8x**), and **87.4x** the summed
G1/G2 gradient. It had negative projection onto the paired-loss
gradient in six of eight microbatches. Cosines remained small, with
median −0.0148. In the warm audit, **G4 outcome forecasts** have the
largest median norm among the regular groups. The ratios are measured
before clipping and AdamW, and the projection measures alignment
with the paired fit loss rather than the change in held-out fine gain.
The controlled training arms measure the latter.

## Reproduction

From the project root, run the capped native experiment with the
usual single-GPU preflight and `bash artifacts/experiments/20261203_mamba_credit/run.sh`.
Then run `warm_gradients` on the idle GPU with `LOC_DEVICE=cuda`.
The modules `retention`, `projection` and `summarize` are CPU diagnostics
in the same experiment package. Set `LOC_DEVICE=cpu`,
`CUDA_VISIBLE_DEVICES=''`, `MAMBA_DETERMINISTIC=1` and restrict host
threads while running them. The training rows are read from the
existing 20261203_predictive_eye capture.
