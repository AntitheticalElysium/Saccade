# Learned delayed prediction: an auditable positive result, with a negative control

2026-10-19. **The observation-only learned GRU acquires a useful distinction between
persistent hidden changes and transient corruption in this controlled family.
Extra prediction delays do not improve on the next-step control.** This is not a
universal nuisance-removal objective or a PI result.

```mermaid
flowchart LR
  S["Persistent hidden bit + episode dynamics"] --> X["Noisy observations"]
  N["Independent observation corruption"] --> X
  X --> B["Learned GRU belief"]
  B --> Q["Forecast future observation probabilities"]
  F["Observed future bits only"] --> L["Proper predictive loss"]
  Q --> L
  L --> B
  Q --> E["Held-out forecast and ambiguous-event tests"]
  O["Hidden labels / exact Bayes: scoring only"] -.-> E
```

## 1. Objective and precise guarantee

For recurrent belief b_t=f_theta(b_(t-1),x_t), train

    L = E_(history,K,future) [-log q_theta(X_(t+K) | b_t,K)].

K is an independently sampled query lag. The target is the distribution of future
evidence, not a fixed internal vector, a clean hidden-state label or a probability
treated as a sampled physical state. Here the evidence is a binary observation;
this is a mechanism test, not an image-scale reconstruction-free implementation.

The expected excess log loss is the expected KL divergence from the correct
conditional future law. Consequently, at a realizable global optimum, histories
with different queried future laws cannot be merged without paying loss. For two
equally weighted binary histories with probabilities p1,p2, their conditional
minimum excess Brier loss after merging is (p1-p2)^2/4. This is predictive
sufficiency, not a requirement for a particular latent coordinate or vector
invariance. It does not prevent spare capacity from retaining noise.

For a stationary symmetric hidden bit with flip probability alpha, observed through
independent bit corruption beta, the nonzero-lag correlation is

    C_k = (1-2 beta)^2 (1-2 alpha)^k.

Two lags identify transition and corruption rates in a single regime. The actual
benchmark has two episode-constant regimes, selected with known equal probability.
Four pooled lagged correlations identify both pairs up to regime permutation:
their second-order linear recurrence recovers the two transition eigenvalues,
then the emission amplitudes. The explicit assumptions and derivation are in
PROOF.md and PROOF_EXTENSION.md. Independent transition-matrix algebra agrees
within floating-point precision; hidden-path enumeration checks the filter to
2.22e-16. None of these computations teaches the GRU.

The theorem does **not** say an individual surprising observation can always be
classified correctly. A real change and corruption can produce the exact same
observed history. Nor does it guarantee optimization, stable parameter estimation,
physical latent identification outside this family, or removal of predictable
nuisance. Far-away prediction can discard genuine fast state; a short-lag anchor
is therefore retained. One-step autoregressive likelihood is already sufficient
for the full observation law at an appropriate population optimum.

## 2. What was trained and held fixed

PROTOCOL.md was written before generation/fitting. TRAIN/DEV/TEST contain
131072/8192/32768 independently generated72-observation episodes, with separate
random streams. Each episode chooses (alpha,beta)=(.08,.02) or(.02,.08); the model
receives neither rates nor regime identity. Only the observation file enters
optimization. Hidden/noise labels, oracle forecasts and exact update equations
are confined to evaluation or separate proofs.

The same4577-parameter GRU32/MLP model receives either64 observations and randomly
queried delays1/2/4/8,64 observations and next-step queries only, or just the
current observation and the same multiple-delay schedule. Each gets4000 Adam
updates, batch128, one target per example, three matched seeds, identical initial
weights and training episode/query schedules. There is no normalization layer,
dropout, architecture change, test-based checkpoint choice or budget extension.
The comparison matches capacity, updates and target count, not FLOPs. The
next-step arm gets more lag1 targets, so its result does not isolate why it wins;
the experiment establishes no practical advantage for allocating this fixed
target budget to multiple delays.

All nine fits finished on CPU. Each recurrent fit took60–64seconds; current-only
fits about5seconds. Three seed jobs ran concurrently, each with two CPU threads.
All pinned training/evaluation sources and final checkpoint hashes match. The
original PI generator, active sources, checkpoints, sealed panels and actors were
not used or changed. No recurring follow-up remains.

## 3. Measurements: the learned predictor, not an oracle demonstration

Fixed final-checkpoint TEST results, averaged over three seeds:

| Predictor | H1 Brier, lower better | Ambiguous-event forecast AUROC | Frozen regime-reader accuracy | H8 joint log loss, nats |
|---|---:|---:|---:|---:|
| Current-observation-only learned control | .120688 | .4997 | 50.26% | 3.23156 |
| Learned64-context, delays1/2/4/8 | .104725 | .7717 | 87.32% | 2.88883 |
| Learned64-context, next-step only | .104464 | .7775 | 87.43% | 2.88516 |
| Exact64-context Bayesian reference | .104018 | .7855 | Not this diagnostic reader | 2.87119 |

The event panel contains2534 independent episodes:1265 clean hidden changes and
1269 observation outliers, each observed as a changed bit after at least three
equal observations, with an uncorrupted preceding observation. The score is the
model's native probability that the next observation agrees with the new bit.
Its AUROC measures discrimination between those causes; it is **not** a calibrated
posterior probability of the cause. The exact future-forecast score is a matched
reference, not an upper bound on every possible hidden-cause classifier.

All three recurrent seeds beat the current-only control. Multiple-delay minus
current-only H1 Brier is -.0159635, paired95% episode-bootstrap interval
[-.0172354,-.0147059]. This interval conditions on these three fitted models;
it is not a population confidence interval over initialization seeds. Separate
multiple-delay H1 scores range .104563–.104889, and event AUROCs .7684–.7744.

The current-only model approximates its own information-limited oracle
(Brier .120552). Thus failure of that control is not simply failure to fit.
Multiple-delay forecasts also approach the64-context oracle at lag8:
mean Brier .208509 versus .207150.

H8 joint log loss evaluates the **normalized autoregressive observation law**
formed by the model's lag1 probabilities and recurrent updates, not a product of
independent marginal heads. Its probability is evaluated on real held-out future
strings using the chain rule, conditioning each factor only on earlier bits.
There is no test-time fitting. Carrying the GRU from64 through72 inputs is a small,
explicit length extrapolation. Near-oracle average joint score here does not
establish rare-event calibration, clean hidden-state trajectories or control.

## 4. What the controls falsify or limit

**Delay is not the demonstrated ingredient.** Multiple-delay minus next-step H1
Brier is +.0002611[+.0000757,+.0004427]; BCE difference +.0005383 has interval
[-.0000073,+.0010783]. Next-step-only learning has slightly better mean H8 joint
score too. This fixed-budget experiment supports learned contextual prediction,
not the claim that longer prediction delays are necessary or superior.

**High probe performance alone is weak evidence.** The post hoc random-GRU control
has hidden-bit reader AUROC around .993 before world learning, versus around .995
afterward. Its regime reader accuracy is only54.60–55.57%, and native future Brier
is .2395–.2481. After predictive training, regime accessibility reaches about87%,
native forecasts improve, and observed-history effects are appropriate. The
primary evidence is those learned native forecasts, not hidden-label readout alone.
Frozen diagnostic readers use8192 TRAIN episodes and the same fixed fitting
procedure; they never update the GRU.

**The learned response depends on intervening evidence.** A post hoc functional
check holds512 observed TRAIN prefixes and the current bit1 fixed, comparing
final observed sequences0001 versus1111. The exact mean next-bit1 forecast gap is
.34235. The multiple-delay model's seed gaps are .33416/.23715/.24175;
next-step-only gaps .36965/.33594/.26476; current-only gaps are exactly0. These
are observed-history queries, not newly calibrated causal interventions. The
nonuniform accuracy of these gaps is retained rather than called perfect filtering.

**History lookup does not explain the result.** Independent episode identities do
not imply unique observed strings in a binary process:884 TEST histories also
occur in TRAIN. On the31884 unseen64-bit histories, multiple-delay H1 Brier is
.104723/.104883/.105038, next-step .104590/.104505/.104728, current-only
.121102/.120993/.121205, oracle .104151. The central result survives.

**Population identifiability is not stable finite-data estimation.** Exact mixture
moments recover(.08,.02)/(.02,.08). Direct inversion of finite TRAIN correlations
instead gives approximately(.0904,.0978)/(.0295,.0051). Small moment errors amplify
through the mixture inversion. This supplementary estimator was not used by the
GRU, but its failure rejects an easy claim that an identifiable process's physical
parameters have therefore been recovered by the learned model.

## 5. Prior work and implications for WHITEBOARD8–9

This is not a new general algorithm. Predictive-state methods already define
memory through future-observation distributions. Predictive-State Decoders2017
directly trained neural recurrent states with future-statistics supervision;
PSRNN2017 combined predictive-state learning with neural refinement. Spectral
HMM learning provides assumption-dependent guarantees. Noise2Noise/Noise2Self
provide related learned corrupted-data precedents with essential conditional
expectation/independence conditions. Their exact theorems are not silently applied
to our binary mixture; SOURCES.md records the differences and inspected sections.

For WHITEBOARD9 question1, this provides a controlled positive result: without
state/noise training labels, future evidence teaches a learned recurrent model to
update differently when observations support a lasting change versus an outlier.
The generic principle is **retain the information needed for conditional future
laws**, not copy slow features or ignore every unpredictable event.

For question3, some unobserved state information becomes accessible through
history and remains useful for prediction. There is no sparse-reward or visual
benchmark here, so general reconstruction-free retention remains open. Questions
2(compact chance),4(spatial addressing) and5(decision/sample cost) are not answered.
The H8 observation-law check is only a small stochastic-coherence control.

Predictable nuisance is the critical remaining boundary. If a supposedly irrelevant
visual factor also persists, a generic future-observation score rewards it too.
If signal and nuisance have interchangeable temporal laws, swapping their hidden
roles can leave all observations unchanged. Delay alone cannot resolve that
semantic ambiguity. Extra structure must be justified by valid views, observation-
channel interventions, action consequences or a stated family of future tasks.

The next discriminating question is whether a learned belief preserves a fast,
consequential variable while tolerating a **temporally correlated** observation
channel change. Test that distinction with validated same-state views/known
observation-channel interventions, rather than funding a delay-only PI loss swap.
No further model training or architecture modification is launched by this report.

Authoritative evidence: PROTOCOL.md, PROOF.md, PROOF_EXTENSION.md, results.json,
test_predictions.npz, aggregate.json, supplemental_results.json,
history_collision_audit.json, source_archive.json and integrity.json. Supplemental
checks are explicitly post hoc; original fits and primary endpoints remain fixed.
