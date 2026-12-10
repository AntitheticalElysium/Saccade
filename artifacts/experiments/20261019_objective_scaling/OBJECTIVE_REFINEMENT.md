# What the results can legitimately refine about our objective

The quoted principle is a useful specification, not yet an implementable universal
loss: preserve differences affecting future dynamics/consequences, suppress those
that do not. The unresolved noun is **which future evidence defines a difference**.

## Three distinct equivalence relations

1. **Observation-channel equivalence:** two views arise from the same physical
   state/history with different appearance. Supplied valid correspondences can
   teach tolerance. They must preserve the queried outcome laws. A physical phase
   that affects dynamics must remain inferable somewhere; erasing its only visual
   cue is not a legitimate perceptual invariance.
2. **Predictive history equivalence:** histories are equivalent if they give the
   same future evidence distributions under the queried actions. This is the
   sufficient-memory condition. If future evidence includes every raw appearance
   variable, predictable appearance belongs to this state too.
3. **Decision equivalence:** differences may be discarded relative to a specified
   reward/task/policy family if they cannot change relevant action outcomes.
   This can be much coarser than predicting observations. It is not automatically
   sufficient for unrelated future tasks or faithful arbitrary-scene imagination.

No architecture choice makes these definitions identical. A shared loss can shape
encoder and belief jointly. A frame encoder cannot resolve hidden phase or decide
whether an ambiguous observation is an outlier from that frame alone. A recurrent
model cannot recover distinctions already removed by an invalid encoder invariance.

## Conservative objective specification

For evidence/query family Q, actions u and horizons k, require a recurrent state
to support calibrated conditional laws

    q_theta(Y^q_(t+k) | b_t, u, k) ~= p(Y^q_(t+k) | history_t, do(u)).

Only then ask for a compact state. This is a scientific contract, not a proposed
numerical loss or claim that available passive data identifies do(u). Action
coverage/causal assumptions must support that interpretation. A fixed grounded
evidence target gives a meaningful proper-score test. If the encoder/projector
also defines its own freely co-adapting target, collapse or factor deletion can
change what is being predicted; the scalar proper-score theorem does not protect
those deleted distinctions. A noncollapsed representation need not keep them.

Valid view consistency is a compatible additional constraint when Q is invariant
to those views. Neither global matching of all internal vectors nor a generic
variance floor establishes this. Native probabilities must remain sensitive to
physical changes and insensitive to validated appearance changes. A constant
predictor is invariant and useless, so these tests are inseparable.

Recurrent updates must retain those capabilities as observations/actions arrive;
sampled unknown content must have an appropriate joint future law. Good separate
marginals do not prove joint stochastic coherence. Good average loss does not
bound rare consequential errors tightly: normalizing over D coordinates dilutes
the contribution of a single coordinate by D, with further dilution for rare
conditioning events. Constraints/evaluation must expose the relevant strata.

## What we have not selected

The query family, valid appearance transformations, coverage, compression budget,
practical probabilistic target, cost and acceptable per-capability errors remain
choices to establish. This study does not select a generic weighting rule, show
that all nuisance can be removed, or identify the best projection of Raw.

A frozen-Raw projection remains a reasonable isolating diagnostic once its views
and grounded future targets are specified. It must preserve tested physical
changes and action consequences through recursion, rather than merely improve
static probes/consistency. The present study neither runs that experiment nor
establishes that Raw's encoder is PI's principal bottleneck. No new architecture
is required by these results.
