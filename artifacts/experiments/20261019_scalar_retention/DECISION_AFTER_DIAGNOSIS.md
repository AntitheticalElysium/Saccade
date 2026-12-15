# Read after bounded gate diagnosis

**Later correction:** its recommendation to park the loss is superseded by
[FOLLOWTHROUGH_PROTOCOL.md](FOLLOWTHROUGH_PROTOCOL.md). The user correctly points
to existing R54b/belief/E17 evidence. A failed finite-reference average-history
gate does not select between training losses. All diagnostic measurements below
and the original failed gate are preserved; the new comparison is exploratory,
prospective, fixed-budget and uses no further reference fits.

2026-10-19. User asks whether the failure is diagnosed, whether to proceed, or
whether to find a simpler objective. No continuation training is launched.

```mermaid
flowchart LR
    N["Numerical reproduction differences"] --> X["Do not explain gate failure"]
    S["FIT-selected sparse history functions"] --> U["CAL benefit remains unresolved"]
    X --> C["Target versus reference learnability not separated"]
    U --> C
    C --> D["Park regret; no increase in reference/matrix complexity"]
```

## New measurements, no fitting

The inference diagnostic completed in62.81seconds, below its120second cap. It
recomputes frozen PI features for the89 CAL roots using the exact original global
B16 extraction batches, both original parents and both history conditions. It
then applies the already fitted heads. Original caches, heads, sources, targets,
qualification and gate are unchanged.

Applying saved head weights to original cached features reproduces saved CAL
predictions **exactly** (RMS/max difference0 for both conditions). Replacing the
features with freshly recomputed ones perturbs predictions by RMS .00037393
(full) and .00043580 (latest). The history-gain statistic changes from
−.0000742983 [−.02045646,.01922789] to
−.0000742330 [−.02045407,.01921940], over the same86 independent episodes.
The point change is .0000000653. **The observed numerical discrepancy is not a
sufficient explanation for the failed gate under this refresh.** This does not
identify the exact low-level feature-reproduction cause or prove every execution
path numerically interchangeable. Further kernel archaeology is unnecessary for
deciding whether this reference gate is passed.

The second diagnostic selects exactly the highest positive10percent of scalar
H4/local,H4/spatial,temporal functions using FIT OOF predictions alone:1,166 of
11,664 functions, distributed523/328/315 across those types. On300 FIT episodes,
their full-history gain is .088355. On86 CAL episodes, gain is .016580 with95%
episode interval [−.031367,.067815]. Thus the fixed subset does not demonstrate
transferable positive history skill. The wide interval also does not establish
absence. This is post hoc diagnostic evidence on already-open CAL, not a newly
registered validation result or justification to reverse the old gate.

No model/refit, extra root, DEV/AUDIT prediction, native label selection or
hyperparameter sweep was used. Two hypotheses have been checked: the numeric
discrepancy does not rescue the history result, and this FIT-only sparse-function
selection does not establish a hidden positive CAL effect. Neither check
distinguishes poor target coverage from limited reference learnability.

## What the failure does and does not diagnose

The source confirms that the reference is a finite7602→256→240 shared MLP. Its
Raw-history inputs are the queried local and partner cells, supplemented by
compressed frozen PI summaries from both parents and action tape. It is **not an
unrestricted predictor over the entire uncompressed observation history**. Its
latest-only condition also changes the frozen PI execution. Equal nominal head
shape/budget does not ensure equal difficulty or make failure to exploit extra
history evidence that extra history contains no useful information.

The bank comprises future-observation functions atH1/H4. Its construction has
not established that these queries frequently require older observations. It
also has not established native/consequential relevance of its supported
functions. Thus the unresolved alternatives remain: insufficient historical
target signal, inadequate finite-reference extraction/optimization, or the
history/control interface. None has been identified causally. Scalar-regret
optimization was never run and cannot be the measured failure mechanism.

The original average-history gate is conservative; it is not mathematically
necessary for every minimax-retention benefit. The extra sparse check addresses
one way it could be too coarse but cannot exclude all such possibilities. Keep
the failed gate and do not reinterpret this as a negative objective comparison.

## Recommendation

**Park reference-normalized regret as the active candidate.** No matrix
escalation, larger reference, extra fitting budget or long continuation. The
hardware cost is not the main obstacle; the proposed reference/test system has
not demonstrated the historical capability it would use to justify loss
allocation. Its blind spots could remove exactly the facts we want to preserve.
That is a methodological risk, not an observed erasure of a particular fact.

Keep the existing reference-free scale-normalized predictive loss as the working
baseline, not as a demonstrated solution or a newly discovered objective:

    L_simple(theta,phi) = mean_j E[(g_phi,j(b_theta(h),U)-psi_j(Y))^2]
                              / max(Var_FIT[psi_j(Y)],epsilon).

Here psi includes the same local and nonlinear joint future tests, U the queried
action tape, and all scale estimates are TRAIN-only. This removes reference skill
estimation, reference-based exclusion and worst-test selection. It addresses
amplitude imbalance, but does not guarantee nuisance invariance, rare-history
retention or coherent samples. The earlier measured geometry (65.99% of bounded
RFF scroll-aligned change energy on persistent cells;80.89% for action-centered
RFF targets) already cautions against calling a simpler bounded/action-centered
loss a solution to relevance.

Before any further objective training, the one useful next measurement is the
already specified fresh common-reader history check on frozen existing beliefs,
using generic native reward/continuation only for evaluation. Fit real and
repeated-prefix conditions separately by episode, with fixed readers/budget.
This would ask whether the panel exposes accessible **consequential** history
information at all, independent of the RFF reference qualification. A positive
would localize a weakness of the current bank/reference assay; a negative would
leave belief versus data/reader insufficiency unresolved. It would establish
neither a better objective nor a better world model. It was not run or queued
as part of this bounded diagnosis.

WHITEBOARD§8 asks for history-resolved, consequential imagination.§9(1,3) concern
label-free relevance and sparse retention. The current outcome does not justify
buying more formal protection around an unvalidated relevance/measurement signal.
It supports a simpler experimental baseline and a sharper retention measurement,
not a declaration that ordinary prediction solves the research problem. Chance,
world-addressed memory and actual decision value remain separate obligations.

Evidence: [bounded plan](GATE_DIAGNOSIS_02.md),
[numerical effect](../../eda/scalar_retention_v1/gate_diagnosis_02/numerical_effect.json),
[FIT-selected history check](../../eda/scalar_retention_v1/gate_diagnosis_02/sparse_history.json).
