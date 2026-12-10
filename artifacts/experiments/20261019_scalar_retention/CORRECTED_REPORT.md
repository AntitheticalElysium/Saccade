# PI loss comparison: the candidate was tested; useful retention is not established

2026-10-19. This report supersedes the recommendation to park Objective A before
its direct comparison. It preserves the original failed reference gate and the
invalid uncentered attempt. All new world-model training and evaluation is now
complete; no further training or queued work follows from this report.

```mermaid
flowchart LR
  A["Raw facts and some useful PI belief information already exist"] --> B["Choose future tests and allocate prediction loss"]
  B --> C["Matched normalized mean versus scalar regret"]
  C --> D["Measured: regret loses generic prediction; no retention win"]
  B --> E["Confirmed gap: visual tests can miss reward-relevant history"]
  C --> F["Reward assay fails controls; action MSE rewards shrinking"]
  D --> G["Do not promote to useful imagination or decisions"]
  E --> G
  F --> G
```

## Decision

The user's correction was justified. NOTEBOOK R54b, independent PI localization
and E17 already establish **some** action-conditioned and historical information
in trained recurrent beliefs. A failed average-history reference gate did not
test scalar regret and did not establish missing information. An encoder change
is not an evidence-backed substitute for the loss investigation.

The direct comparison now supplies a narrower negative: **this scalar-regret
recipe does not earn promotion over ordinary scale-normalized prediction at the
fixed budget**. It is worse even on the fixed FIT monitoring maximum it tries to
minimize, and worse on independently fitted generic future readers. This is not
a proof against the population regret criterion, a converged optimizer, or useful
long memory. Increasing covariance machinery is not justified by these results.

The requested useful-history comparison remains scientifically unresolved:
the primary reward assay fails its positive control and no-state baselines.
Do not select normalized prediction as a successful consequential world-model
objective from that assay either. Its generic predictive advantage is real for
these fixed readers; useful imagination was not tested.

## What was actually controlled

- Two original plain PI parents; frozen canonical Raw joint10k patch backbone,
  extra affine-free token LayerNorm, FP16 cache, no learned patch/CLS projector.
  Existing PI input projection/Mamba/spatial layers/norm plus a shared future head
  are trainable. Emission/chance modules remain unused and unchanged.
- Exactly 1000 valid updates per arm and seed; identical paired initialization,
  root/action batches, optimizer, context15, clipping and monitoring. A shared
  200-update head-only warmup per seed precedes cloning. No native label trains
  the belief or selects its loss. No encoder, actor or PI_ENTER training.
- 308 FIT roots/300 episodes, 89 CAL/86, 115 AUDIT/111, 200 already-open DEV/200.
  All four episode sets are disjoint. All17 first actions, two simulator key
  sequences, common fixed blind three-action continuations, terminal absorption.
  AUDIT is adaptation-held-out TRAIN, not held out from old world pretraining.
- Same 19440 generic local/joint spatial/temporal functions. Corrected qualified
  REGRET support7379; SIMPLE trains the mean normalized error on the full bank.
  Separate full/repeated-latest15 common readers are fitted on FIT only.
  MLP128/300updates is primary; full-dimensional ridge is sensitivity, no PCA.
- Parents/source/data pins, paired sampler states at0/500/1000, zero BN, nonzero
  Mamba updates and unchanged unused emission weights verified in
  `corrected_followthrough/verification.json`. Both arms' original parents remain
  byte-identical. Dummy-future influence and resumed next-parameter difference0.

The reference's unresolved history gain remains unresolved. No learned reference
was refit. The followthrough is explicitly exploratory after that failed gate,
with endpoints fixed before its updates: FOLLOWTHROUGH_PROTOCOL.md plus
CORRECTION_03.md and FOLLOWTHROUGH_EVAL_DETAILS.md.

## Measurements: optimization and held-out predictions

Lower is better. FIT monitoring is not an independent generalization endpoint.

| Fixed FIT-monitor maximum normalized regret | Seed1 | Seed2 |
|---|---:|---:|
| Identical start | 3.92834 | 3.89398 |
| SIMPLE, update1000 | **1.49650** | **1.58829** |
| REGRET, update1000 | 1.79310 | 1.68144 |

Thus the uniform mean-loss arm beats the tested worst-coordinate optimizer on
its own final monitoring maximum. The exact cause of that optimization gap is
unresolved. Single-function gradients, finite-step interference and noisy risk
selection are hypotheses, not established explanations. No budget extension.

| DEV fresh common-reader measurement | Parent s1/s2 | SIMPLE s1/s2 | REGRET s1/s2 |
|---|---:|---:|---:|
| Generic future normalized proper risk, linear | .59359/.59547 | **.52159/.52664** | .60401/.60660 |
| H4 reward MSE, primary MLP | .12069/.11992 | **.08397/.08733** | .11788/.17212 |
| H4 within-root action-centered reward MSE, MLP | .04144/.04166 | .02067/.01972 | .01943/.02001 |
| Real minus repeated-prefix reward benefit, MLP | .00413/.03076 | .00214/−.00437 | .01652/−.02678 |

For the last row, benefit is repeated-prefix risk minus real-history risk;
positive means real history helps. It is an assay, not proof of historical
necessity. Repeated frames/neutral past actions are an intervention on inputs.

DEV seed-mean paired episode effects, gains defined SIMPLE minus REGRET risk:

- Action gain +.000477, 95% CI [−.000383,+.001421]; seed directions disagree.
- Extra historical benefit −.004011 [−.023756,+.014821]; unresolved.
- Full-history reward-risk gain −.059343 [−.085787,−.034527]; REGRET is worse
  for these fixed MLP readers, but their validity limitation below matters.
- Generic future-risk gain **−.081196 [−.090880,−.070886]**; both seeds worse.
  Mean REGRET risk .60531 versus SIMPLE .52411, about15.5% higher. Raw-copy
  profile risk .43035 is a stronger generic baseline than all these readers.

AUDIT agrees on no primary MLP retention win: action gain+.000355
[−.001412,+.001779], history−.008528 [−.034986,+.018649], reward−.065564
[−.103340,−.030298], generic future−.062809 [−.079968,−.043954].
Linear native readers prefer REGRET on action MSE (+.014062 [.010470,.017821]
on DEV), but not history or calibrated reward. Choosing that family after seeing
the results would violate the declared primary. Full results retain both.

Intervals use4000 episode bootstrap samples, keeping the two trained seeds
paired. They are conditional on these two seeds and fixed readers. DEV contains
97 reward episodes and83 action-opportunity episodes, but only9 terminal episodes;
continuation-event conclusions are underpowered. No count certifies that an
outcome actually requires older history.

## Why native score improvements are not a usefulness result

The DEV no-state action-tape baseline has action MSE **.01856**, below every
adapted primary MLP; zero action contrast scores .01904. Zero reward has proper
H4 MSE **.06418**, below every learned primary reader. The apparent parent-to-arm
action improvement therefore does not demonstrate better action reasoning.

An algebraic no-fit audit confirms shrinkage. With action-centered predictions p
and two-key targets y, error=E[y²]+E[p²]−2E[py]. Parent prediction variance
.02883/.03130 falls to .00386/.00382 for SIMPLE and .00271/.00308 for REGRET.
Covariance with real effects also falls. REGRET's gain over zero contrast is
−.000384/−.000962, unresolved at either seed. All fixed native predictions and
decompositions remain available; this audit replaces no primary metric.

The planned positive control was insufficient for reward. Giving readers current
Raw plus **realized key0 H1/H4 Raw futures** yields DEV H4 reward MSE .27102 MLP,
.38206 ridge, versus **.06675** for zero reward on the identical key0 labels.
Continuation's ridge control does work: H4 Brier .000693 versus constant .002353.
That success does not validate the separate reward endpoint.

Fresh parent H1 health-decrement ridge AUROC is .94563/.97463 on this panel;
14 positive episodes makes effect-size inference limited, but missing all health
information is clearly not the right diagnosis. Adapted linear accessibility is
lower (.60276/.76240 SIMPLE, .52796/.57576 REGRET). This is reader accessibility,
not proof of irreversible erasure. No nonlinear health reader was selected or fit
after observing these secondary scores.

## Genuinely new source-level and native-fork finding

Native reward = new achievement count + .1×health change. On DEV, its second
moment decomposes into .061912 achievement term + .004469 health term −.002206
cross-term = .064175. These are additive quadratic terms, not independent shares.
The identity is verified on saved branches to max error5.96e-8. Achievement novelty
can require history absent from the planned current/future image positive control.

One predeclared CPU intervention uses actual FIT root `train_0001`, episode
`support-v2:20270731:395:15`, t159, actions[5,6,16,3], original simulator keys.
Mark only the newly earned achievement bit4 as already earned, preserving every
other root field. Results:

| Original versus already-earned state | Difference |
|---|---:|
| Current RGB maximum absolute difference | **0** |
| H1/H4 RGB maximum absolute difference | **0** |
| Saved physical statistics excluding achievement count | **0** |
| Termination | identical |
| Four-step reward | **1 versus0** |

This is an actual simulator alias, not a toy learned experiment. An encoder of
these images, or any fixed deterministic RFF/covariance construction on them,
cannot distinguish this pair's reward novelty. Broader claims about all hidden
state or which other consequences the bank misses are not established.

The general lesson is that a future-test bank must include the relevant generic
environment-output channels. Visual predictive equivalence can differ from
reward-relevant equivalence. This does **not** justify hardcoding achievement
bits, health classes, mobs or event lists into training. Nor does adding generic
reward/continuation by itself establish a sufficient or successful new objective.
It identifies a real coverage requirement for the proposed criterion.
The alias proves that these images are insufficient for perfect reward
disambiguation. It does not quantitatively explain all the positive control's
excess error; reader fitting/generalization remains an additional uncertainty.

## Corrections and cost accounting

The initial attempt penalized its action-baseline intercept, creating apparent
predictive skill from nonzero unconditional offsets. CORRECTION_03 documents
actual function7773 and its exclusion. Fixed centered ridge algebra, no learned
reference refit, changes support7488→7379. Both valid arms use the identical
FIT-mean+sqrt(V) output map. The initial uncentered S1SIMPLE1000 and S1REGRET950
saved updates (possibly up to49 more unsaved) remain invalid/preserved.

Valid optimizer+monitor time: SIMPLE326.03/325.08s, REGRET325.37/331.96s.
Ratios .998/1.021 pass the1.25 target. Shared warmup32.96s total; frozen reference
295.13s and corrected baseline algebra4.91s. Charging the latter to REGRET raises
per-seed training cost ratios to **1.447/1.471**. Shared data/frozen Raw preparation
97.41s CPU +34.75s GPU; matched frozen extraction575.96s, common-reader fitting
61.48s. Invalid debugging costs are additional: saved optimizer/monitor634.52s,
shared warmup16.18s, possible unsaved work and disposable mechanics checks.
Do not describe the study as only4000 total updates spent.

Scoring reconstructs the unchanged RFF functions in FP32 from frozen encoded
futures because separately rounded FP16 moments produced negative implied
variances. Training targets/scales remain unchanged. FIT mean-rounding error is
1.1621e-6 in normalized squared units. No negative-risk clamp or post-score model
selection. Source-pinned, previously audited tie-safe AUROC/AP replace an absent
scikit-learn dependency without installing packages or changing definitions.

## WHITEBOARD implications and one next measurement

WHITEBOARD§8/§9(1,3) still demand a training signal for retaining useful distinctions
under finite capacity. Existing belief information does not make this problem
disappear. R54b shows an output/interface gap; R55 shows unfavorable target
geometry; R68 gives no support for its tested encoder replacement. A single-frame
encoder also cannot recover the demonstrated hidden reward-novelty bit from
identical images. A loss cannot expand PI's swap-only stochastic support either.
Compact chance, sampled-content persistence, spatial addressing and decision
value remain untested by this study.

**Recommendation:** do not fund longer training or matrix escalation of this
recipe. Keep normalized prediction as a cheap predictive baseline, not a validated
world-model solution. Continue the objective program, focusing on whether its
generic future tests actually cover decision-relevant historical distinctions.

The next economical measurement is **one readout-only assay repair** on the saved
parents and four adapted beliefs, reusing the successful R54b anchored multihorizon
protocol rather than another world continuation. Predeclare it, require original
parents and true-future controls to beat state-blind baselines, and evaluate
observable future consequences separately from reward novelty. It must not
retroactively replace this study's failed primaries. No such new fitting has
been launched or queued by this report.

Evidence: `artifacts/eda/scalar_retention_v1/corrected_followthrough/{result.json,
verification.json,training_criterion_audit.json,post_score_assay_audit.json,
positive_control_audit.json,native_reward_alias.json}`; pinned protocols and logs
in this directory; NOTEBOOK R54b/R55/R68, independent PI localization and E17.
