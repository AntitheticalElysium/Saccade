# Prediction-trained sequential retrieval passes the held-out prediction test

Starting from C-800, each query group makes two hard historical choices
from all eligible observations. Its second query uses the first choice's
native attention output. Train with the ramped full-percept flow loss,
a straight-through categorical gradient, and one denoiser prediction per
training example. Eligibility is causal. The same two recent observations
are available to all arms. Evaluation uses deterministic choices with no
witness, novelty target, coverage feature, or geometry-based nomination.

Keep the learned part of the original confidence head. Its inputs are
stored percept keys, lighting, time, belief, and the native storage state.
All engineered coverage inputs, including the explicit entering-frame
prior, are absent in the new path. The ordinary 2+2 reference retains its
original scores and original hand-written historical selections.

| 1,536 updates, hard read | Requests | Episodes | Full loss vs 2+2 | Archived loss vs 2+2 | Archived loss vs initialization |
|---|---:|---:|---:|---:|---:|
| Original DEV panel | 781 | 25 | −0.40% [−0.61, −0.20] | −6.10% [−9.74, −2.36] | −8.17% [−13.57, −3.32] |
| Independent DEV sample | 771 | 27 | −0.42% [−1.08, +0.18] | −8.23% [−16.81, +0.18] | −6.30% [−10.72, −2.65] |
| Pooled, stratified bootstrap | 1,552 | 52 | −0.41% [−0.75, −0.11] | −7.09% [−11.55, −2.73] | −7.32% [−10.94, −4.10] |

Each request is evaluated on the same real target and noise at signal
levels 0, 2, 4 and 6. Intervals use paired resampling by episode.
The independent sample excluded all episodes selected for the original
panel. All trainable weights in this arm belong to the query residual
and attention calibration. The percept encoder, Mamba, record and
denoiser are frozen. Pooled full loss against the initialized clean
policy is −0.33% [−0.57, −0.13]. The independent panel supports the
learning effect against initialization. Its comparison with the rule
on its own has an interval that includes zero.

## What changed the outcome

| Controlled arm | Full loss vs 2+2 | Archived loss vs 2+2 |
|---|---:|---:|
| Same original 2+2 choices, strip all confidence bias | +4.40% | −1.11% |
| Sequential query, strip all confidence bias, 1,536 updates | +4.17% | −0.22% |
| Broad predictor adaptation, learned query, 768 updates | +32.99% | +16.03% |
| Broad predictor adaptation, fixed query, 768 updates | +31.89% | +29.32% |
| Learn a fresh small correction, still strip the original confidence, 2,304 updates | +3.93% | −0.87% |
| Retain learned native confidence, before additional G1 | +0.06% | +2.26% |
| Retain learned native confidence and train from G1, 1,536 updates | −0.40% | −6.10% |

Holding picks fixed isolates the large aggregate loss from removing the
whole original confidence function. The fixed-query broad adaptation
was stopped after its 768-update held-out result. The initial replay
summary failed on scalar row metadata and was rerun from the saved
replay. Adding the finite null to the initial normalizer fixed the
calibration gradient on empty archives. The corrected arithmetic
reproduces hard native attention within 6e-7 in an independent CPU check.

The entire archive is scored and its native log partitions and values
are cached in this replay implementation. This measures quality at
two visible historical observations per query group. End-to-end AP1
cost, compressed storage, free-running dreams and goal-conditioned
reads are open.

Reproduction uses `experiment.py capture train 18 118322`, `capture dev 6
66211`, then both captures with `--metadata`, and `train --calibrate
--native-context --updates 1536`. Capture both DEV formats with seed
721419 for confirmation and run `confirm` with the initialized and final
checkpoints. These commands use the project GPU environment with
`MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu`.
Paired outputs are in `run_clean/paired_confirmation.json`.
