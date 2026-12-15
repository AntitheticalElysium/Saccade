# Bounded scalar-retention study: reference gate failed; retention comparison untested

**Subsequent correction:** the recommendation to park scalar regret before its
direct comparison was too strong in light of R54b and existing belief/memory
evidence. [Prospective exploratory followthrough](FOLLOWTHROUGH_PROTOCOL.md)
now runs the already authorized fixed budget with existing references unchanged.
This original gated attempt remains stopped/failed; its gate is not reclassified
as passed. Followthrough outcomes must be read separately.

**Later bounded diagnosis:** [decision and new measurements](DECISION_AFTER_DIAGNOSIS.md).
Fresh CAL feature inference changes the history-gain estimate by only .0000000653;
the numerical discrepancy does not explain the failed gate. A single FIT-selected
top10percent sparse-history subset also has unresolved CAL benefit, .016580
[−.031367,.067815]. No new fitting or continuation. Exact low-level feature parity
remains unresolved, but is not a demonstrated cause of this outcome.

2026-10-19. **The requested SIMPLE-versus-REGRET retention comparison has not
been run.** The fixed reference pass failed the registered historical-information
gate. Per protocol, stop this recipe without extending reference fits, training
the four continuation arms, or escalating to matrix regret. This is a no-go for
this measurement setup, not evidence that scalar regret is inferior to ordinary
prediction or that PI cannot use history.

```mermaid
flowchart LR
    A["Recorded real histories + simulator forks"] --> B["Frozen Raw and both plain PI parents"]
    B --> C["Fixed episode-held-out reference heads"]
    C --> D["Action contrasts: pass"]
    C --> E["Incremental history: unresolved / gate fails"]
    E --> F["Stop: no representation continuation"]
    F --> G["Retention, native imagination and decision gains: untested"]
```

## Measured result

On89 CAL roots from86 independent TRAIN episodes, positive differences favor the
full-history reference. Confidence intervals are paired episode bootstrap95%,
conditional on the fixed fitted reference models. Risks are squared errors of
observation-derived future tests divided by FIT marginal variance. They are not
reward units, mob accuracy, rollout coherence or decision quality.

| Registered check | Risk reduction | 95% CI | Outcome |
|---|---:|---:|---|
| H1 within-root action contrast, full reference versus copy | .022591 | [.018370,.026805] | pass |
| H4 within-root action contrast, full reference versus copy | .007114 | [.000914,.013263] | pass |
| H4/temporal prediction, full history versus separately fitted latest-only reference | −.000074 | [−.020456,.019228] | fail |

For scale, copy action-contrast risks were .125426 atH1 and .104327 atH4. The
point reductions are18.01% and6.82%, respectively. They establish limited
reference-head action skill, **not new information retained by a trained belief**.
No encoder, input projection or Mamba parameter was updated.

The predictive-skill qualification itself retained7,488/19,440 scalar functions,
with simultaneous guards over the complete bank, positive skill on both fixed
CAL halves and skill>=.05V. All five test types had nonempty support:

| Function type | Qualified /3,888 |
|---|---:|
| Local H1 | 2,922 |
| Local H4 | 373 |
| Spatial pair H1 | 2,968 |
| Spatial pair H4 | 261 |
| Temporal pair H1,H4 | 964 |

This qualification says the full reference beats an action-tape-only baseline on
average. It does not prove relevance, historical dependence, rare-event coverage
or preservation of all predictive directions. Very fine-scale H4 functions were
poorly supported:6 local and2 spatial functions at the finest bandwidth versus
373/261 across scales. This describes the estimator/bank; it does not establish
that fine physical information is absent.

## Post-gate diagnostics; no additional fitting

The latest-only reference is not a weak negative control. Its H1/H4
action-contrast risks are .095476/.094636, compared with full-history
.102835/.097213. Compared with the stronger action-only baseline rather than
copy, full-reference H4 action gain is .004359 with an unadjusted95% interval
[−.000499,.008986]. Its H1 gain is .016004 [.014048,.018137]. These are descriptive
post-gate comparisons, not new selection criteria or reasons to move the gate.

By test type, full-history gains over latest are localH4 .007614
[−.018564,.032587], spatialH4 −.008285 [−.029943,.012005], and temporal .000448
[−.016729,.019737]. There is no demonstrated positive type-level H4/history
effect to rescue the registered aggregate. Sparse beneficial functions could
still be hidden by averages; their absence has not been established.

Full versus repeated-prefix frozen feature RMS differences were .22336/.21196
for the two PI seeds and .56174/.54716 for their action tokens. The controls did
change the features. **Sensitivity to history is not useful predictive memory.**

Native outcome support was counted only after the gate, without any selection or
fitting. CAL has35 independent episodes with action-differentiated H4 reward,
20 with a health drop,10 with a drink drop and9 with a terminal branch. The opened
DEV panel has83/42/37/9, respectively, across200 episodes. Thus several ordinary
outcomes exist, but rare endpoints are limited, and none of these counts establishes
that the outcomes require older history. Native-reader fitting was not run.

## What was controlled and checked

Reuse the exact historical selected512 TRAIN roots (497 episodes), no event-based
replacement. Episode hashing gives308 FIT roots/300 episodes,89 CAL/86,
115 AUDIT/111; use200 distinct already-open native DEV episodes, disjoint from
TRAIN. Fork all17 initial actions, two independent environment-key sequences,
H1/H4, with a root-specific blind three-action continuation shared across initial
actions and keys. Common random numbers reduce action-comparison noise; branches
are not independent episodes. Terminal states absorb subsequent transitions.
These are snapshot interventions under this continuation, not posterior hidden-state
sampling, arbitrary policy values or accurate distribution estimates from two keys.

All712 replayed root images matched recorded RGB exactly. All8 TRAIN sentinels
matched old KEY7 reward/health/death labels for all17 actions. Contexts use
recorded RGB; Raw final ViT patches receive the existing extra affine-free LN
and FP16 rounding. No learned CLS/patch projector is a target. DEV cache maxabs
.001953125 meets the registered .002 tolerance. Native outcomes are in separate
files; reference fits read only observations/actions/future tests and TRAIN masks.

References use both frozen original PI parents, real15-frame and repeated-latest
inputs, identical nominal head shape and training budget,3 FIT episode folds plus
one all-FIT refit,300updates each:2,400 small-head updates total. The qualification
and aggregate gates use CAL only. No reference sweep, extra family, extra updates,
native labels, DEV-based model selection or sealed sets. Prediction caches are
consumed only under their FIT/CAL masks; AUDIT entries were not fitted/scored by
the reference stage. Original source/checkpoint hashes remain unchanged.

### A numerical audit remains unresolved

The read-only post-check found zero dummy-future influence, correct current-action
index14 and zero BatchNorm modules in both PI backbones. However, exact frozen
feature reproduction in a fresh process failed even after matching the extraction
batch and FP16 output rounding. On the two checked queries/seed/condition,
same-batch maxima range .011719–.022461. Within-process repeated inputs give
exactly identical outputs. Cross-batch RMS differences are .003737–.004073.

A fixed seed1 first-batch comparison gives BF16/cache RMS .001505 and max .021103;
disabling autocast's weight cache leaves this unchanged. FP32/cache RMS .004348
and max .050781. **The precise cross-process execution cause is unresolved.**
Do not explain it away as BatchNorm, input batch size alone, or harmless rounding.
The original failed checks and amendment are preserved. Fixed-cache reference
scores can be recomputed exactly, but native-checkpoint numerical reproduction
has not passed. No continuation was promoted through this failure.

## Cost and scope

- CPU exact collection:97.41seconds.
- Shared frozen Raw encoding/target preparation:34.75seconds host GPU.
- Complete bounded reference stage, including four frozen-feature extractions:
  295.13seconds (4.92minutes), under the20minute cap. Extraction163.25seconds;
  fixed head fits/prediction/qualification account for the remaining131.88seconds.
- Additional audits perform inference/arithmetic only, no additional fitting.
- World/recurrent/encoder continuation updates: **zero**. Actor updates:zero.

The hardware can execute this reference recipe cheaply enough; that does not
establish a favorable total SIMPLE-versus-REGRET cost ratio. Neither that ratio
nor common-reader retention transfer was measured. The prepared continuation
script is **unrun and empirically unvalidated**, and its gate guard forbids launch
from the saved failed calibration. No scheduler, service, automation or queued job
was created. The generator study remains untouched/on hold.

## Interpretation and decision

**Established:** fixed observation-derived references learn some action-dependent
future-test skill, mostly accessible from the latest frame; we have not validated
an incremental historical-information target on independent CAL episodes.

**Not established:** why the history check failed. The future bank may weakly
expose the needed older facts, the finite reference fit may underuse history, the
repeated-prefix/frozen-PI interface may affect learnability, or these short
horizons/data may need little history. The numerical execution discrepancy also
limits transfer claims. These explanations have not been separated.

**Not tested/falsified:** scalar regret versus ordinary scale-normalized prediction,
long memory's potential, coherent stochastic generation, native imagination,
action selection, or the usefulness of a different target family. Failure of an
average history-skill gate is a conservative readiness failure, not a theorem that
minimax protection cannot help rare histories. The gate itself is sufficient for
readiness, not mathematically necessary for all versions of Objective A.

**Decision:** stop this registered recipe. Do not spend a continuation or matrix
budget on the strength of the successful action-head metrics, and do not respond
by automatically adding reference complexity. Objective A has not yet earned a
retention-success claim or demonstrated superiority over the simple objective.
The user's requested comparison remains open; this report does not substitute
reference calibration for that result.

WHITEBOARD §8 requires remembering history-determined facts and producing coherent,
decision-useful imagined futures. This run establishes neither. For §9(1), a
qualified predictable scalar still need not distinguish nuisance from important
information; for §9(3), rare consequential retention remains untested. Compact
chance (§9(2)), spatial addressing during imagination (§9(4)), and decision cost
(§9(5)) cannot follow from these head fits. R55's nuisance-dominated target energy
and R68's negative encoder intervention motivate objective work but do not validate
this bank or regret formulation. PI's known output-support/readout limitations
remain separate from the present measurement failure.

Evidence: [protocol](PROTOCOL.md), [reference results](../../eda/scalar_retention_v1/reference/result.json),
[post-gate audit](../../eda/scalar_retention_v1/audit.json),
[frozen semantics](../../eda/scalar_retention_v1/frozen_semantics.json),
[precision isolation](../../eda/scalar_retention_v1/precision_isolation.json),
[preserved audit amendment](AUDIT_AMENDMENT_01.md). All new outputs reside under
`artifacts/eda/scalar_retention_v1`; all new sources under this independent directory.
