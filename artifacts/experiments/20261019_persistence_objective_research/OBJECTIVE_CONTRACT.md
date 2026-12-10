# Controlled predictive retention: reference objective contract

Research specification,2026-10-19. This fixes the conceptual prediction object and
retention rule. It is not an executable training protocol, a chosen architecture,
or evidence of an optimal practical loss. Unresolved choices are explicit rather
than hidden in coefficients.

## 1. Prediction object and inputs

The input h contains legally observed observations, actions and native outcomes.
A state b=φ(h) is adequate only relative to a declared future-query family Q.

The conservative reference target is the **joint future sequence**

\[
Y_{t+1:t+K}=(E_{\rm ref}(o_{t+1:t+K}),r_{t+1:t+K},c_{t+1:t+K}),
\]

under intervention/action plans. E_ref is fixed while defining/validating the
target. Initially the existing frozen Raw normalized-patch interface can serve as
the reference evidence space, with its already-measured retention and nuisance
limitations. It is a diagnostic anchor, not an endorsement of its geometry as the
eventual learned state. Native rewards and continuation are generic environment
signals; no mob/HUD/timer/terrain labels become training targets or weights.

The recurrent state need not equal E_ref(o). It can retain a sufficient history
statistic and predict evidence when queried. The generation target and the object
being remembered are different roles. This separation is a contract, not a demand
for separately implemented networks.

Future evidence prevents the reference objective from depending solely on sparse
immediate outcomes. Outcomes prevent visual agreement alone from being treated as
task sufficiency. Both capabilities are judged separately. This does **not** solve
the problem by assigning an arbitrary relative coefficient.

## 2. Ideal predictive objective and compression order

For a fixed informative target and sufficiently expressive normalized model, a
reference predictive term is

\[
L_{\rm pred}=\mathbb E_{h,\mathbf a,Y}
[-\log p_\theta(Y_{t+1:t+K}\mid \phi(h),\operatorname{do}(\mathbf a))].
\]

This is a likelihood for a joint sequence, not a product of unrelated per-time
forecasts. A suitable proper distributional criterion can replace explicit
likelihood. This statement alone does not derive a denoiser, an ELBO or a teacher.
Those require their own model and conditioning assumptions.

The design target is to minimize representation/update/compute cost **subject to**
acceptable control, evidence and recursive forecast errors. Numerical tolerances,
horizon sampling and practical optimization remain to be specified from data and
capability requirements. Theory does not supply a universal λ or an hours/updates
budget. Average replay loss must not stand in for rare or unsupported capabilities.

With Raw evidence this reference includes predictable nuisance. It is deliberately
honest about that limit. A latent state can ignore observation-private input noise
if it does not improve any future query; the observation predictor may still have
to represent the noise distribution. A pure pixel/latent distribution score does
not know which predictable background details are task-irrelevant. Reducing that
obligation requires validated nuisance correspondences or a narrower, justified
query family—not relabelling every slow factor as signal or every surprise as noise.

If E_ref becomes jointly learned, the fixed-target argument no longer protects
retention: easier targets can result from discarded distinctions. A replacement
must establish grounding through outcome/evidence sufficiency and justified
normalization/invariance assumptions. Non-collapse alone is insufficient.

## 3. Persistence and update semantics

- **Retention:** histories may be merged only when the required controlled future
  laws agree. Old facts that still change those laws must remain recoverable for
  prediction, though their vector coordinates may change.
- **Observation update:** U(b,a,o') must support the same required future forecasts
  as encoding the extended real history. Mere agreement with an empty/collapsed
  teacher does not qualify.
- **Imagination:** advancing the state/kernel without new real evidence must keep
  calibrated joint uncertainty. A sampled static unknown is shared across later
  queries in its branch; dynamic hidden content evolves rather than remaining
  frozen. The definition does not enumerate which Craftax entities are static.
- **Coupling:** independent prior samples are not individually required to equal
  one factual future. Match distributions or compare a teacher branch conditioned
  on the realized innovation. Point loss is valid on a sufficient deterministic
  conditional transition.
- **Readout:** continued predictive usability, not unchanged token values, is the
  criterion. A scene, an expected consequence and a sampled hidden hypothesis are
  not interchangeable objects. The policy may use only information that its
  imagined observation history could reveal.

## 4. Data and temporal exposure

The ideal intervention law is not identified merely because both action names
appear somewhere in replay. Coverage must distinguish actions at comparable
histories, with sequential positivity or justified structural assumptions.
Conditioning on an entire future behaviour-action sequence can select outcomes;
it is not automatically an intervention distribution.

Context and target horizon must cover the proposed information use. H1 can require
a long past; some broader retention queries need delayed revisitation. State
initialization, burn-in, gradient truncation and deployment history must be part
of any eventual protocol. No existing sealed panel is opened for this research.
Existing simulator forks remain evaluation controls, not newly authorized training
data for a canonical recipe that excludes them.

## 5. Acceptance criteria before optimization is interpreted

1. Query targets and readers have a positive control and retain distinctions
   relevant to the intended use. Known failures of a reader are not information
   ceilings.
2. Candidate forecasts can express the outcomes/distributions under assessment.
   No loss comparison can diagnose an outcome excluded by the model's support.
3. Old-history removal changes a genuinely memory-dependent prediction; repeated
   prefix/time/length controls separate use from incidental context effects.
4. Joint/path measures distinguish coherent uncertainty from correct marginals
   with wrong coupling; persistence is judged together with necessary changes.
5. Actual generated feedback preserves capabilities over the required horizon.
   Teacher-only gains and observed-policy association do not establish decision use.

These conditions constrain the interpretation; they do not authorize a new
screening campaign. Existing relevant positive controls are reused.

## Remaining scientific decisions

The reference contract is defined without semantic Craftax training labels. It
does not yet remove predictable nuisance efficiently, fix PI's support, choose a
tractable joint predictor, or prove the training dataset identifies every needed
counterfactual. The most important next specification decision is whether validated
nuisance relations can narrow the evidence queries without deleting consequential
information. If not, retain the conservative evidence obligation and measure its
cost explicitly. Do not invent an invariance from a convenient name such as lighting.

The supporting derivation, source boundaries and exact counterexamples are in
[REPORT.md](REPORT.md) and[SOURCES.md](SOURCES.md). There is no claim that this
reference objective is the empirically best loss for D4MJ.
