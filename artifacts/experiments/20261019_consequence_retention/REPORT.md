# Consequence retention: exact specification, learned demonstration, compression failure

2026-10-19. Independent, CPU-only. Existing PI/LeWM sources, checkpoints and evaluation
sets were not changed. No actor, full world model or automation was started.

```mermaid
flowchart LR
    H["History: brief rare cue + persistent appearance + transient noise"] --> E["Learned history encoder"]
    E --> P["Prediction-only gradients: rare decisions missed"]
    E --> Q["Delayed native-outcome gradients: cue used; correct decisions"]
    Q --> B["Behavioral profile sufficient for these queries"]
    E --> C["Forced one-bit joint training: reference collapsed"]
    B -. "not established" .-> W["General persistent, stochastic, recursive world state"]
```

**A learned neural model can acquire the required historical distinction from native
delayed outcomes. We have not selected a universally sufficient objective or a reliable
one-bit joint-training recipe.** Ordinary outcome supervision and a learned constraint
both work at the verified continuous capacity. Their decision results are identical.
The strict compressed implementations fail their feasibility gates and are preserved.

## 1. The precise objective, rather than an arbitrary sum

Define the future query family first: action interventions/tapes, horizons, and the
native outcomes or fixed evidence the desired world must predict. Minimize state
cost subject to a proper prediction-risk tolerance on each protected query, measured
against a learned training-only reference. The multiplier is a way to enforce that
requirement, not a semantic discovery mechanism. See [OBJECTIVE](OBJECTIVE.md).

A historical distinction needs to persist while it changes one of those future laws.
An independent nuisance does not change that law. A random consequential outcome
must be represented as a probability distribution, not erased because its individual
sample is unpredictable. This is related to reward-predictive representations and
information-state theory; it is not claimed as a new algorithm ([sources](SOURCES.md)).

This experiment uses native reward queries only to make that definition falsifiable.
It does **not** propose reward/continuation as the complete WHITEBOARD state. The
explicit observation decoder is an experimental competitor for capacity, not a proposed
reconstruction objective for D4MJ.

## 2. What existing D4MJ data actually justifies

The already-open reward forks contain 200 roots from **143 independent episodes**,
17 actions and one H1 draw/action. No sealed data were opened and no new Craftax
forks were collected or fitted.

- Reward exactly matches achievement delta + .1 health delta, maximum float error
  2.24e-8. There are **1,782 nonzero rewards /3,400 branches**. Thus this selected
  panel does not support a blanket claim that immediate reward is always sparse.
- Reward varies across actions at all 200 roots. Immediate termination varies at
  **22/200**. In the existing 32-key fan, action-dependent death probability varies
  at **22,77,174,200 roots** at H1,H4,H8,H16. Horizon choice changes the distinctions
  the native target can teach.
- Of 27,200 within-root action pairs, **20,512** share immediate reward and
  continuation; **9,279** of those have different successor pixels. Such a pair
  occurs at every root. This does not make the pixel differences consequential;
  it shows that immediate outcomes do not specify all observed dynamics.
- These forks cover a first-action intervention and their registered continuation,
  not every future action policy. They remain evaluation data, not new training data.

Measurements: [initial audit](existing_data_eda.json), [target resolution](target_resolution_eda.json).

Canonical code confirms joint encoder/world prediction plus SIGReg, then a frozen
encoder during bridge consequence learning. TC subtracts a temporal mean before
SIGReg: it regularizes within-window variation, not an explicit time-constant
retention target. This corrects that detail in the quoted description.

## 3. Exact separating result

The controlled world has a persistent bit S, present in 10% of episodes, visible
only at frame0. Two independent appearance bits persist and eight noise bits change
every frame. After 16 observations, an independently randomized action earns a
Bernoulli reward with probability .9 if it matches S and .1 otherwise. Hidden-state
labels are never learner targets. The native reward endpoint itself is positive
about half the time; the rare item is S=1, not a rare positive endpoint label.

For all **256 deterministic one-bit encodings** of S and the two appearance bits:

| Population one-bit solution | Appearance + outcome score, omitting constant noise entropy | Correct choices |
|---|---:|---:|
| Every optimum of the equally weighted sum | 1.164541 nats | 90% |
| Encode S | 1.711377 nats | 100% |

All four sum optima encode an appearance bit. Only S and its complement meet the
illustrative population outcome tolerance h(.1)+.01. Randomizing the encoder cannot
improve the unconstrained entropy-sum optimum. Thus proper future prediction plus
an outcome term can still prefer irrelevant persistence under a finite budget.

For this particular law, native outcome excess cross-entropy is an expected KL.
Selecting the wrong action requires at least .368064 nats of two-action average KL
on that history. Consequently:

    expected decision regret <= 2.173534 * outcome excess log loss.

This is a population result for the declared action coverage/law. It does not prove
SGD convergence or an analogous bound for arbitrary Craftax losses. The executable
enumeration and proof are [here](exact_results.json) and [here](PROOF.md).

## 4. The neural experiment, including its failed first stages

The initial learned two-state recurrent encoder fails in all three seeds: its
outcome-only reference collapses to the prior. A GRU32 with a one-bit terminal code
also fails. A history-attention encoder with that same sampled one-bit output fails
as well. Their TRAIN-CAL risks remain **.4685–.4693**, above the registered .36 gate.
No main compressed comparison is run against those failed references. All nine fits,
source pins, optimizer/RNG states and pre-TEST amendments are retained.

A privileged mechanical assignment confirms the attention/one-bit network can
represent the successful solution, and a fresh registered objective has nonzero
encoder gradients. That control is **not learned evidence**. We have observed collapse;
we have not uniquely established its optimization cause. See
[first amendment](IMPLEMENTATION_AMENDMENT.md), [second amendment](REPRESENTATION_ONLY_AMENDMENT.md),
[mechanics](mechanics.json).

The separating diagnostic removes that discrete output bottleneck and uses a
conventional learned attention-pooled 32-dimensional history state. The native
query head predicts both Bernoulli action probabilities. It learns from factual
randomized actions/rewards, without an oracle or hidden cause labels.

Then three matched controls use the same encoder, both heads, initialization,
data/batch tapes, Adam .003, batch256 and **4,000 updates**. Both heads train at
ordinary proper-loss scale in all arms. Only encoder gradient routing/weighting
changes: observation-only; observation+outcome with coefficient1; observation plus
learned per-action outcome constraints. The learned reference sets the thresholds
on TRAIN-CAL only (.334982/.336804 nats); neither TEST nor hidden labels calibrate it.

TRAIN has 65,536 independent episodes. TRAIN-CAL has16,384 and DEV8,192. Each TEST
has32,768 independent episodes, with64 native draws per action stored as counts.
All three seeds and fixed fits finish before TEST opens. No normalization layers,
BN state, GPU dependence or episode/history overlap occur.

### Held-out learned results at the trained delay

| Encoder supervision / model | Native outcome log loss | Correct choices | Correct rare-state choices |
|---|---:|---:|---:|
| Prediction only; trained detached native reader | .472259 | 89.938% | 0% |
| Prediction + native outcome, equal coefficient | .326621 | 100% | 100% |
| Prediction + learned native constraint | .326535 | 100% | 100% |
| Native predictive profile only | .326125 | 100% | 100% |
| Current observation only | .473108 | 89.938% | 0% |
| Analytic population reference, not learned | .325083 | 100% | 100% |

Means over three fits, **32,768 roots including3,297 rare roots**. Zero observed
choice errors does not establish zero population error. Individual rewards remain
10% stochastic even with perfect decisions. Native probability RMSE for the three
successful methods is .01788/.01700/.01526; this is more than a retention proxy.

The equal-weight arm's log-loss improvement over prediction-only is
**−.145638 [−.149564,−.141815]**. The constraint changes the score by a much smaller
**−.0000856 [−.0001194,−.0000534]** relative to the sum. That latter direction varies
across fitted seeds and produces no decision gain; it does not justify claiming a
superior general objective. Intervals resample episodes conditional on these three
fits, not training-seed populations.

All constrained fits satisfy their TRAIN-calibrated thresholds on TEST. At **32
observations**, twice the trained delay/distractor frames, all successful fits still
choose correctly on every root (including3,268 rare roots); log losses are
.327776/.327222/.326521. This is **history-buffer retrieval**, not learned online
recurrent persistence or self-fed imagination.

### Separating controls and limits

- Erasing the initial cue reduces all successful fits to the fixed-action accuracy
  (89.938% at TEST16); every rare-state choice is then missed. Historical evidence
  is being used. This is an out-of-distribution sensitivity intervention, not a
  demonstration of calibrated uncertainty when the cue was never observed.
- Swapping all appearance/noise while keeping the cue changes **zero choices** in
  every fit at both lengths. Probabilities still move: RMS .019–.024 at TEST16.
  This is approximate decision invariance, not exact nuisance-free latent state.
  Constant failed models also pass the swap check; it is meaningful here only
  together with correct rare-state decisions and the cue-erasure control.
- The derived preferred-action bit equals S in the successful fits. It cannot
  preserve the independent appearance bits for an arbitrary new task. The full
  hidden32-vector may still preserve them; we do not claim otherwise.
- The prediction-only native pipeline fails with a properly trained reader, but
  no nonlinear information-absence theorem follows for its hidden state.
- Ordinary native supervision and constrained supervision both succeed at the
  relaxed capacity. The exact one-bit counterexample does not contradict that:
  hidden32 can retain both cue and appearance. The failed compressed fits remain
  unresolved rather than being replaced by the successful continuous result.

![Held-out results](results.png)

Measurements: [all seeds and interventions](test_results.json), [means](aggregate.json),
[paired intervals](paired_intervals.json), [constraints](constraint_satisfaction.json),
[KL bound check](bound_verification.json). Full training/data/RNG/source verification:
[integrity](integrity.json). **24 small CPU fits**, each4,000 updates, summed individual
fit wall time220.96seconds; no full model training.

## 5. The important scaling counterexample

With rare-state probability .001, a representation that forgets S completely loses
every rare-state decision, yet its excess native outcome score is only
**.001754 nats**. It passes a .01-nat average-risk allowance. At p=.0001 the cost is
only .0001757 nats. Proper scoring and reference constraints therefore do not
automatically protect arbitrarily rare consequential facts. Query exposure and
tolerances need an explicit capability interpretation. This is an exact calculation,
not a new neural fit or a tested remedy ([mechanics](mechanics.json)).

## 6. Implications for WHITEBOARD §§8–9

1. **Separate nuisance, chance, hidden state and memory:** delayed native queries
   teach use of historical information in a learned model. Persistent appearance
   can nevertheless win pure prediction; persistence alone does not define relevance.
2. **Chance granularity:** the models predict a calibrated Bernoulli outcome law.
   They do not test a joint spatial chance variable or coherent generated paths.
3. **Reconstruction-free consequential retention:** native outcomes provide a generic
   anchor without semantic object labels. Their finite task/horizon coverage and
   average-risk tolerances are inadequate as a universal world objective.
4. **Memory and addressing:** buffer retrieval succeeds; learned compressed recurrent
   persistence and world-aligned retrieval are unproved. The negative discrete
   feasibility results caution against inferring optimization success from existence.
5. **Useful imagination/cost:** the learned models improve the controlled expected
   decision (.82 fixed-action reward to .9 with the cue). This is not actor learning,
   Craftax improvement or readiness for imagination training.

The defensible direction is **anchored action-conditioned future capability**,
combined with an explicit account of what the world must preserve beyond the current
reward task. No new Raw encoder, PI change or architecture follows from this toy.
We have a working learned distinction, a precise conditional guarantee, and a
preserved failure to train its strict compressed version—not a selected best loss.
