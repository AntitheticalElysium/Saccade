# What should persist, and what objective can teach it?

Independent research pass,2026-10-19. This is an objective definition and evidence
assessment, not a new architecture or training result. Primary definitions,
methods, relevant proofs and implementation paths were checked;19 papers/20 PDF
versions are archived with hashes. Reading scope and assumptions are in
[SOURCES.md](SOURCES.md). Exact finite CPU checks are in
[counterexamples.json](counterexamples.json). Existing PI memory evaluations
continue separately. No new world, actor or generator training was launched.

## Main judgment

The strongest foundation is **controlled predictive sufficiency**: retain whatever
distinctions in the history are necessary to predict the relevant future
distributions under actions. Make those capabilities survive recursive updates.
Compress only subject to retaining them.

This defines persistence by what the state can still predict, not by whether its
coordinates stay fixed. It also defines the scientific obligation that precedes a
choice of L1, denoising, contrastive loss or KL weight: specify the future queries
whose answers must remain available, and the data/assumptions that identify them.

```mermaid
flowchart TD
    H["Observation / action history"] --> B["Information state b"]
    B --> Q["Joint future predictions under actions\nObservable evidence + consequences"]
    B --> U["Update with new evidence"]
    B --> K["Imagine an action and sampled outcome"]
    U --> N["Next information state"]
    K --> N
    N --> F["Same future-query capabilities\nPreserve, revise or broaden uncertainty as warranted"]
    F --> Q
```

The diagram specifies roles and contracts, not separate required neural modules.
It does not select a canvas, object slots, LongMamba or a new chance architecture.

## 1. What is the object that should persist?

Three different things are commonly called persistence:

1. **Information persistence:** an old observation still changes the correct
   prediction after it is out of view.
2. **World-branch persistence:** a sampled unknown fact continues to have consistent
   effects in that branch until dynamics or evidence justify changing it.
3. **Coordinate persistence:** a feature vector or token is copied unchanged.

The first two are requirements for our objective. The third is an implementation
choice. An invertible change of coordinates preserves information; copying an old
coordinate chart into a new context need not preserve correct predictions. Hidden
objects can also change while unseen, so keeping their old state exactly is not
necessarily correct. Their *conditional future law* must be propagated.

Predictive state representations describe state through controlled future tests
rather than named physical variables[S01]. Approximate information states give a
control-oriented definition through reward sufficiency and prediction of the next
information-state distribution[S02]. Neither definition requires Craftax labels.
Observation-predictive sufficiency is stronger than control sufficiency[S03,S05].
The expected-reward condition concerns ordinary expected-return control; it is
not a guarantee of a full reward/risk distribution or a faithful observable scene.

For D4MJ this means we should not identify "memory" with a persistent screen token,
an entity count, a hidden-state norm, a nonzero old-prefix gradient or a longer
input window. The operational question is whether a prediction that requires old
evidence remains correct after the intervening observations and imagined actions.

## 2. A precise retention criterion

Let h be the agent's actual observation/action history and b=φ(h). Let Y denote a
specified future query target, and let a be an intervention/action plan. A history
distinction may be discarded only if merging it leaves the required predictions
unchanged:

\[
\phi(h)=\phi(\tilde h)\quad\Longrightarrow\quad
P(Y\mid h,\operatorname{do}(\mathbf a))
=P(Y\mid\tilde h,\operatorname{do}(\mathbf a)).
\]

The quantifiers matter: a family of queries, horizons and actions, not one
behaviour-policy trajectory. Predicting observable controlled sequences together
with recursive observation updating supports adaptive decisions; matching only
expected returns of a few open-loop plans does not establish that stronger property.
Value equivalence is explicitly relative to the policies and functions considered[S06].

An information-theoretic way to ask what old history contributes is

\[
I(Y_{\rm future};H_{\rm old}\mid H_{\rm recent},\operatorname{do}(\mathbf A)).
\]

Nonzero conditional information means that some old evidence is still needed for
these queries. This is a definition of the desired capability, **not an assertion
that a neural MI estimator can measure it reliably on our dataset**. A failed
finite probe does not prove it is zero. Context length and prediction horizon are
different: even an H1 resource forecast can require a reset observed dozens of
steps earlier.

This criterion also resolves an important ambiguity: **unpredictable from the past
is not the same as uninformative about the future**. A newly realized random
position can be difficult to forecast but important once observed. Independent
renderer noise need not affect any consequential future query. Conversely, a
predictable background can be irrelevant to control. Predictability alone does
not select the intended distinction.

## 3. The irreducible choice: which future queries?

There are two defensible anchors, and neither alone gives everything we want.

| Anchor | What it protects | What it does not establish |
|---|---|---|
| Future reward, continuation and control-relevant value predictions across actions | The consequences of the task, without enumerating mob/resource classes | Dense teaching before sparse consequences; faithful spatial scenes; suitability for new tasks |
| Future observable evidence in a sufficiently informative feature space | Broad predictive knowledge, including facts that might matter later | Removal of predictable nuisance; appropriate finite-capacity allocation |

The first risks prematurely discarding prerequisites not rewarded in the sampled
horizon. The second can repeat R55's loss-currency problem. We should not pretend
that naming both in a weighted sum resolves the trade-off.

For the present research goal, the query contract should include **generic outcomes
and future observation evidence**, with separate adequacy criteria. It should use
joint distributions where coherence matters. The evidence features must be
validated for retention and nuisance sensitivity; the Raw features are an existing
reference, not a proven ideal target. Learning the target jointly creates another
degree of freedom: the target can become easier by losing distinctions.

This is the main unresolved specification, rather than which optimizer balances
three scalar losses. If we want transfer beyond one reward function, the query
family must be broader than that function. "Task agnostic" has a retention cost;
"control sufficient" always has a scope.

## 4. What current theory and implementations actually support

**Self-prediction needs grounding.** Ni et al. distinguish a next-latent kernel
from a prediction of its mean; self-prediction alone admits trivial abstractions.
Their practical minimalist algorithm also learns Q-values, and its anti-collapse
theorem has linear assumptions[S03]. Distribution/variance regularization can
prevent a constant without guaranteeing retention of the relevant distinctions.

**Bisimulation is a specification, not an automatic salience detector.** DBC uses
reward and transition differences, a Gaussian transition approximation and critic
learning[S04]. Its code confirms these multiple teaching paths. Sparse rewards,
partial observability and insufficient action coverage are not removed by adopting
the name. A value-equivalent model can be useful without preserving a scene[S06].

**Predictive information is promising under explicit assumptions.** Recent
identifiability work distinguishes information retention from latent distribution
matching. Its recovery result requires private nuisance, conditioning variation,
specified conditional families and successful optimization; excess capacity can
retain nuisance[S17]. LeJEPA identification assumes particular latent dynamics and
dimension conditions[S16]. SplitJEPA additionally relies on supplied invariant
pairs[S18]. These are informative principles, not established assumptions of our
stochastic, partially observed data.

**Practical decoder-free successes combine signals.** PBL uses recurrent forward
and reverse bootstrapping with RL[S11]. R2-Dreamer retains posterior/prior dynamics,
outcome losses and redundancy reduction[S14]. JEDI uses conditional denoising,
outcome heads and stabilization; it explicitly does not claim to optimize its
complete variational-bottleneck expression[S15]. These results establish feasibility
of reconstruction-free learning, not that their individual terms solve our retention
problem. None is a controlled comparison against our PI checkpoints.

## 5. What makes information persist through updates?

There must be a feasible update path and a teaching signal for its future use.

- **Recursive state/update sufficiency:** assimilating the next real observation
  should produce a state with the required future predictions. During imagination,
  the learned transition kernel must preserve those capabilities in distribution.
  This permits changes of coordinates and new evidence; it does not demand a fixed
  vector. It is also not a proof that any particular recurrent architecture can
  learn the update at our capacity and budget.
- **Credit beyond disappearance:** training must contain histories in which an old
  fact becomes unavailable in current observations but remains useful for later
  predictions. The loss and optimization must reach that evidence. Continuous
  visibility or mostly short examples can satisfy a next-frame task without
  demonstrating this ability. Longer inputs alone do not supply the missing use.
- **Shared branch uncertainty:** a static unknown should not be redrawn independently
  every time it is queried. A changing hidden process must evolve with its correct
  dependencies. Good one-time marginals do not enforce either property.
- **Prediction compatibility:** observed and imagined updates should support
  compatible *future forecasts*. A latent-distance agreement is sufficient only
  when its chart and stochastic coupling make that comparison meaningful.

PlaNet's overshooting compares multi-step priors with informed posteriors and stops
long-distance posterior gradients[S10]. That precedent is different from forcing an
independently sampled future to match one factual realization with point loss.

Sparse update gates can provide exact carry paths: VSG is a direct precedent. But
its objective includes reconstruction, rewards and a sparsity prior, and its SVSG
variant needs KL masking on updated dimensions[S09]. The gate does not identify
important content on its own. We should not infer that another copy mechanism is
the missing objective.

Sequential information costs can encourage reuse: RPC gives a coding credit for
information predicted from the previous representation/action[S07]. This is a
principled alternative to penalizing all state size or all changes identically,
but also changes behaviour and trades information against reward. ALM derives a
single return-oriented objective, yet its practical modifications remove the exact
bound guarantee[S08]. Neither licenses guessing a KL coefficient for PI.

## 6. Four exact checks that constrain the objective

These are finite-distribution calculations, not trained synthetic models, D4MJ
measurements, or repeated empirical shuffle experiments. The script uses only the
Python standard library and never opens a model or dataset.

### A. Maximal future MI and non-collapse can still drop consequential information

State contains a fresh fair bit S and a static fair distractor N. The next S is
independent, N persists, actions are sampled independently, and r(S,a)=1[a=S].
The full-state next-step MI is1 bit. Encoding only N also attains1 bit and has
nonzero variance. It loses a1-unit difference in optimal action values between
states with different S. A predictable representation need not be sufficient for
the reward. The same example gives prediction MSE0 for N versus.25 for S.

This is a concrete warning against an unrestricted arbitrary-reward reading of
future-latent MI sufficiency. We checked both TACO's camera-ready text and arXivv3:
its stated theorem/AppendixH should not be imported without reward-timing and
sufficiency qualifications. The practical code also uses reward/CURL and critic
gradients[S12,S13]. **The counterexample does not refute the complete algorithm.**

### B. Posterior/prior KL can charge useful realized information

For a fair binary outcome O, q(z|O) records its bit and the prior p(z)=Bernoulli(.5)
is exactly the correct predictive mixture. Nevertheless,

\[
\mathbb E_O\,\mathrm{KL}(q(z\mid O)\|p(z))=\log2=0.693147\ldots,
\qquad \mathrm{KL}(q_{\rm mixture}\|p)=0.
\]

In general the first term decomposes into mixture-matching KL plus information
about O retained in z. Jointly collapsing the encoder/prior can save this cost.
With a fixed informative target, fitting the prior remains proper; the issue is
joint representation learning and what other signal protects the information.
Thus this KL is not a direct measurement of aleatoric entropy or sufficient
retention. Ni et al. also distinguish ideal and practical stochastic objectives[S03].

### C. Correct marginals can coexist with broken persistence

A bit sampled once gives paths00 or11, each with probability.5. Redrawing it gives
00,01,10,11 uniformly. Both have per-time event probability.5 and expected marginal
Brier.25. Their probability of changing is0 versus.5. Exact population joint
energy scores are.353553 versus.426777, favouring the true persistent law.
This demonstrates the need to specify a joint path target; it does not claim high-
dimensional energy scoring alone is a powerful practical coherence test.

### D. Globally seeing every action does not identify alternatives at a history

The behaviour policy chooses a=S. Two worlds, r=1[a=S] and r=1 for every action,
produce identical observed records. Predicting reward1 has observed MSE0 but MSE.5
on uniform within-root action interventions in the first world. No objective can
identify which unseen alternative is correct from those records alone without
additional assumptions/coverage. Policy-associated shortcuts have relevant
precedent[S19]; we do not propose its actor-based remedy.

This is a data-identifiability limit, not evidence that our existing simulator
forks are defective. Those forks remain evaluation evidence, not a new training
source for the canonical recipe.

## 7. A defensible mathematical objective contract

An ideal design can be expressed as a constrained predictive compression problem:

\[
\min_{\phi,U,P}\;\mathcal C(\phi,U,P)
\quad\text{subject to}\quad
\mathcal E_q(\phi,U,P)\leq\epsilon_q
\quad\text{for the declared future queries }q\in\mathcal Q.
\]

Here E_q measures mismatch of the relevant controlled future laws, including
recursive predictions; C is a declared representation/update/compute cost. This
is a **design specification**, not a tractable algorithm or a proposed set of
numerical weights. Worst-case/theoretical conditions must not be relabelled as
guarantees from finite average replay loss. Its point is to make retained
capabilities the constraints rather than accidental by-products of compression.

For fixed informative targets, a normalized conditional joint likelihood or another
appropriate distributional criterion can estimate predictive mismatch. Conditional
denoising or a sufficient inferred-chance decoder are possible realizations, with
their own assumptions. A point loss on a deterministic transition *conditioned on
the realized sufficient chance* is legitimate. This contract does not select a
diffusion model, a Gaussian, a codebook or a gate.

Before defining an implementable loss, its specification must answer:

1. **Targets:** exactly which generic outcome/evidence queries, at which horizons,
   and why they preserve the distinctions our downstream actor will need.
2. **Grounding:** how the target cannot become easier by erasing those distinctions;
   what non-collapse does and does not establish; which genuine invariance pairs,
   if any, are available and information-preserving.
3. **Stochastic object:** the joint conditional law being learned, supported outcomes,
   and how training branches are coupled to factual targets.
4. **Update/read semantics:** how observed and imagined states retain the required
   predictions after occlusion, movement and new evidence; where gradients flow.
5. **Identifiability/exposure:** which action/history contrasts the data support,
   and which claims would remain extrapolation.

"Use distributional loss + reward + multi-step" is not yet this specification.
Likewise, supplying positive pairs or a dense teacher is an assumption whose
quality must be checked, not an explanation that can be skipped.

## 8. What this changes for D4MJ

| Existing local evidence | Implication for the objective | What it does not prove |
|---|---|---|
| R55 target-change geometry; October10 optimizer-allocation audits | Plain feature distance is an unsuitable sole definition of consequential fidelity | The gradient shares of today's PI; a particular replacement loss |
| R68 patch-trained encoder loses downstream persistence/motion for the tested recipe | Patch-level prediction and non-collapse are insufficient evidence of useful retention | Failure of every predictive representation objective |
| New localization: belief health/drink discrimination exceeds the original emitted reader, but fitted emissions are competitive on overall proper errors | Keep forecast accessibility, output generation and calibration separate | That the belief already knows every consequence |
| Native chance's conditional count/HUD support limit | Check feasibility before judging a new objective on the unchanged operator | That denoising will learn the missing events from this dataset |
| E17 same-slot memory versus little moved-slot gain; E18 read-path failure | Retention requires appropriate retrieval and update semantics | Necessity of a canvas, or failure of all long recurrent models |
| Current phase tracker and long-history controls | Test a query whose answer actually needs old information | An RGB information ceiling from a counter-only tracker |
| E21's teacher/self-fed damage gap and current latest-frame interventions | Judge future predictive capabilities during recursion | Exposure bias as the sole cause, or a generic multistep-MSE remedy |

A changed view is not necessarily nuisance: position often requires compatible
equivariance, and lighting can reveal a predictive phase. We must distinguish
appearance-only variation from the physical information correlated with it.
Treating adjacent frames or arbitrary brightness changes as invariant can discard
exactly what the model needs to remember.

Also distinguish an agent's information from a sampled hidden-world hypothesis.
Keeping an unknown fact consistent inside an imagined branch must not expose that
fact as known to the policy before observable evidence could reveal it. This is a
future design boundary, not an observed actor defect; no actor has been trained.

## 9. Relation to WHITEBOARD's five open questions

| WHITEBOARD§9 question | What this research supplies | Remaining obligation |
|---|---|---|
| Separate uncertainty roles without labels | Controlled-query sufficiency and an explicit nuisance-assumption audit | A validated generic query/evidence family and sufficient coverage |
| Choose chance granularity/generality | A joint conditional-law requirement; information cost is not automatically aleatoric entropy | Empirical support, coherent outcomes and compute at an appropriate granularity |
| Retain fast, sparse-reward facts without reconstruction | Consequence grounding plus broader predictive evidence; counterexample to prediction/non-collapse alone | Show rare distinctions survive actual learning and remain useful later |
| Address memory during imagination | Functional retention/retrieval and recursive update consistency, rather than vector age | Measurements across movement and occlusion with the model's own addressing |
| Improve decisions at acceptable cost | Query scope tied to downstream decisions, expectations versus samples kept distinct | Actual decision value and total sampling/update cost |

[OBJECTIVE_CONTRACT.md](OBJECTIVE_CONTRACT.md) fills these roles with a conservative
fixed-evidence/native-outcome reference and explicit remaining choices. It does
not claim to remove predictable nuisance or to be a runnable optimum. The next
design decision is how to narrow its evidence obligation using validated nuisance
relations or a justified query family, before selecting weights or funding
training. This research supports a principled objective family; it does not
establish an empirically best loss or authorize another arbitrary short negative
as a verdict on the original idea.
