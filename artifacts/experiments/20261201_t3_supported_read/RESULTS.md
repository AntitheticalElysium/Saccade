# Support-conditioned reads on the frozen T3 checkpoint

The four tests completed successfully. They use the matched
3,000-update checkpoint with eight independent banks and no extra
training. The decision uses the phase key of an eligible earlier
write and the aligned donor selection. Simulator labels enter only
the paired scoring and suppression counts. The null applies to the
calibrated spatial slots and their corresponding glimpse slots.

## Paired denoising

The target-only anchor reproduces all of the saved compiled losses
exactly. The suppression acts on 2,921 of 2,922 labelled first in-map
cells, zero of 2,769 archive cells, and 262 of 854 recent-return
cells. It also removes unsupported reads from 56,994 of 123,675
previous-view cells. Thus it reaches the observed first-sighting
failure through learned geometry and actual writes. It changes some
other local reads as well, so the target-only oracle is a diagnostic
comparison for new cells rather than a full-loss ceiling.

| Support rule versus active matched reference | Full | Archived | Shifted archive | New | Recent return |
|---|---:|---:|---:|---:|---:|
| Scored target only | −2.27% | −0.89% | −1.46% | −12.98% | −7.66% |
| Writer and full context, high-signal writes | −2.29% [−2.87, −1.79] | −1.03% | −1.54% | −13.03% | −7.70% |
| Writer and full context, noisy writes | −1.36% [−1.74, −0.99] | −0.79% | −1.19% | −8.20% | −5.82% |

On the full writer/context arms, residual new-cell loss versus
the empty read is +0.11% [−0.44, +0.72] with high-signal writes and
−0.07% [−0.40, +0.30] with noisy writes. Archive gains over empty
are 50.02% and 41.18%. High-signal HUD loss increases +0.26%
[+0.03, +0.50] versus active memory while glimpse loss improves
2.18%. The high-signal empty control moves +0.008% [−0.003, +0.019]
in full loss. Changed writer/context features are part of this
test. The noisy empty control matches the saved loss arrays.

[Target-only](target.json) · [High-signal writer and context](clean.json) · [Noisy writer and context](noisy.json)

## Controlled self-fed replay

Same 16 archive-enriched starts, 96 observed prefix frames and
eight generated frames with fixed recorded motion, commands and
fixation. The rule is active in the real prefix and the self-fed
branch, including the high-signal memory writes. Episodes, step
indices, archived and new-cell label counts match the saved panel.

| Supported versus original read on the matched checkpoint | Loss change |
|---|---:|
| Full | −6.31% [−20.70, +3.68] |
| Archived | +0.18% [−0.12, +0.75] |
| Shifted archive | −0.006% [−0.269, +0.101] |
| New | −15.62% [−42.60, +23.90] |

The archive gain stays intact in this replay at the resolution
of the comparison. New and full loss intervals remain wide.
Against the same model's empty dream reads, archival loss falls
78.07%. Episode 18's previous memory-on error spike falls from
1,318 to 341, while episode 9 stays near 561. The empty dream
branches share a real prefix with their respective active rules.
They differ across runs because the rule changes that prefix.
The main comparison is the paired active dream. No predicted
motion, drift recovery, or autonomous action quality was tested.

[Dream comparison](dream.json)

## Relation to CSA2 and CED

In DeepSeek-V4.1-Flash, four of the 40 layers produce global KV
stores, with three encoder producers and one decoder producer.
The decoder producer uses the final encoder hidden state. The
38 CSA2 layers retain their own main query and sliding-window
processing. Sparse selections can be shared or recomputed over
the same global cache. The architecture was trained with sharing.
The report's model-generation comparison also changes other
parts of the backbone, so it does not establish a bank-count
equivalence for Saccade.

The closest Saccade analogue is four shared historical writers
with eight layer-specific reading/injection sites. Geometry-only
sharing keeps eight value stores and saves less carry. Shared
payloads reduce both the fit count and stored state, but require
compatible value representations learned by every consumer.
For one-pass training, use a writer before its consumers in layer
order. A later producer would require the earlier layers' reads
to wait on historical states from later layers, breaking the
current layer-major graph. Saccade already shares spatial route
indices, so CSA2 index reuse is already reflected in its current
cost. CED's prefill savings do not directly price denoiser training.

The old covariance screen shows 125.5% median coefficient change
for four balanced geometry groups at unwritten poses, with 5.2%
at written poses and 5.8% at historical donors. The support rule
removes the unsupported native path from the spatial read, so
that large unwritten-query number is less informative for a
future shared writer experiment. The supported-query differences
and effects of reusing payloads still require validation. Neither
the support replay nor the old mixed-architecture hybrid isolates
a trained shared-writer arm.

[DeepSeek-V4.1-Flash §§2.2–2.3 and 4.2.1](https://arxiv.org/html/2609.19969) · [Prior bank screen](../20261130_t3_followup/RESULTS.md#effective-coefficient-screen)
