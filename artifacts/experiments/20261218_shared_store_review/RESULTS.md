# Does memory need a dedicated revision mechanism?

18 December 2026 · [Design discussion](DISCUSSION.md) · [Scope](SCOPE.md) · [Estimates](results.json) · [Per-case decisions](paired.npz)

**The previous diagnostic cannot establish that.** The strong update scored each observation independently and combined the results using their order. It was mathematically a form of attention. The observed gap with a separate content scorer is evidence about particular models. It cannot identify the number of attention layers the denoiser needs.

## What I rechecked

Original [local-sighting diagnostic](../20261217_active_recollection/MECHANISMS.md#3-which-old-observations-should-persist) on real observations. The original code uses at most the first 256 steps of an episode and the last 32 matched earlier sightings at a calibrated address. The fit predicts a future peripheral token. A frozen terrain reader trained on clear real TRAIN observations scores the resulting feature. This is not the full AP1 denoiser, a learned choice of what to ask, persistent worlds or a policy test.

I loaded the earlier predictions and re-ran the three saved content-update fits and three constant fits on 185,871 previously collected DEV rows. The original correctness flags reproduced exactly. I did not optimize anything. The statistics use the prior protocol of averaging the three fitted representations before classification. Episodes are the bootstrap unit, carrying all their comparisons together, 4,000 resamples. Intervals are descriptive, pointwise and exclude refitting uncertainty. Reordering is a synthetic sensitivity test and may move the data off its training distribution.

| Frozen diagnostic | Repeated camera pose after change | All witnessed changes | Latest obscured | Stable, latest clear |
|---|---:|---:|---:|---:|
| Number of rows | 774 | 5,743 | 1,955 | 174,590 |
| Episodes | 443 | 700 | 655 | 1,000 |
| Newest only | **95.87%** | 97.34% | 81.33% | 99.37% |
| Original age, match and local content | 65.63% | 90.23% | 93.86% | 98.33% |
| Original with pooled context | 75.71% | 90.79% | 91.76% | 97.44% |
| Ordered, constant learned gain | 64.73% | 93.70% | 83.73% | 99.29% |
| Ordered, learned local gain | 91.86% | **97.72%** | **95.09%** | **99.65%** |
| Same learned gain, reverse all except the newest | 84.50% | 83.68% | 92.48% | 99.46% |
| Same learned gain, last two entries | 92.64% | 97.27% | 90.23% | 99.43% |
| Same learned gain, last four entries | 91.86% | 97.58% | 93.50% | 99.47% |

The repeated-pose rows are a subset of witnessed changes. They require a conflicting clear observation at the same pose as the most recent sighting. They do not require the return camera to repeat that pose. Episodes appear in multiple columns. The masks come from [reliability.py](../20261217_active_recollection/reliability.py#L213).

**Table interpretation.** All witnessed changes require the latest observation to be unblocked and agree with the current terrain, plus an earlier contradictory observation. That selection favors newest. The obstructed subset asks the opposite question. Neither is representative of all queries. A control winning one column does not establish a generally useful policy.

## What the mathematics says

The fitted [update](../20261217_active_recollection/update.py#L9) receives one historical peripheral token and its lighting code. In the content variant the fixation bit is zeroed. There is no previous estimate, learned support variable, current query, action or explicit elapsed time in the scoring network. The oldest valid observation gets gain 1 by construction. For subsequent observations the gain is a sigmoid of a learned local score. These are the original model's choices, not requirements for a new implementation.

For n observations in time order, with scalar gains a and vectors v,

```text
mᵢ = (1 − aᵢ) mᵢ₋₁ + aᵢ vᵢ
mₙ = Σᵢ wᵢ vᵢ
wᵢ = aᵢ ∏ⱼ>ᵢ (1 − aⱼ)
```

Later accepted evidence takes some of the available attention away from earlier observations. Since a₁ = 1, the weights sum to one. I computed them independently in log space, then applied a softmax to the resulting scores.

```text
scoreᵢ = log aᵢ + Σⱼ>ᵢ log(1 − aⱼ)
weights = softmax(scores)
```

The largest weight discrepancy against the original computation was 1.40×10⁻⁷. **Zero of 185,871 predicted terrain classes changed**, for either set of ensemble predictions. The log-space softmax uses a cumulative term. It is not an equivalence to softmax of the raw independent scores. A more general gain that itself reads a previous state would still need that state to compute its scores.

This is a special case of the weighting in [Tan et al., Stick-breaking Attention, §§2 and 5](https://arxiv.org/pdf/2410.17980). Their model permits query-conditioned scores. Our historical gain was query-independent, and our boundary condition assigned all remaining mass to the oldest item. The paper also tests repeated reassignment of a key in a synthetic associative task. That task explicitly rewards the latest assignment, unlike ambiguous visual evidence. For a future ordered control, residual mass can go to a null rather than forcing the first weak observation to be true. Use the same null option in both contenders and report saturation on long histories.

## What order contributed

- On witnessed changes, reversing only the earlier evidence with the newest kept fixed cost 14.03 points [12.61, 15.49]. On the repeated-pose subset the cost was 7.36 [4.72, 10.12]. Reversal changes which observations stand next to the last one, and which is the forced oldest. It shows sensitivity to chronology, not the necessity of a deep network.
- The ordered reader put 83.87% of the mass on the newest sighting in the repeated-pose subset, and 97.93% on the last four. With a blocked latest observation it assigned 14.77% and 86.68%, respectively. The last-two restriction lost 4.86 points [3.78, 5.97] on the blocked subset. The last-four restriction lost 1.59 [0.91, 2.33] there. These results provide no basis for a four-entry storage cap.
- On the repeated-pose subset the ordered reader rescued 206 errors of the independently scored content arm and lost 3 hits. Against newest it rescued 9 but lost 40. This is why a single aggregate, or the gap between just two readers, is insufficient.
- The content scorer and the ordered gain used different features, parameterizations and optimization. The [content scorer](../20261217_active_recollection/reliability.py#L116) uses elapsed age, alignment and local features, optionally a pooled summary. It is not a learned query emerging from a live denoiser. It had no opportunity to change the features or ask a second question at a later denoiser block. The original gain likewise did not infer a change by explicitly comparing two observations. The data do not isolate depth.

## Reproduction

From the project root with the previous local diagnostic's saved inputs and fits:

```sh
d=artifacts/experiments/20261218_shared_store_review
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python -B "$d/audit.py"
.venv/bin/python -B "$d/verify.py"
```

The verifier needs only NumPy and the accompanying paired archive and JSON. It recomputes 78 paired hit comparisons and intervals, weight summaries, the two forms' prediction equality and case counts. The full audit also checks the weight identity and matches the prior files. The sensitivities are deliberately restricted to stored evidence. There is no Phase 2 training or model integration here.
