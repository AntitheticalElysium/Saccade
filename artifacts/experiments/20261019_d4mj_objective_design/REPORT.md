# A D4MJ objective for retaining predictable distinctions

2026-10-19, Sydney. Independent design review requested after the user stopped the
synthetic studies. **No training, synthetic experiment, new simulator collection,
sealed evaluation access, checkpoint change, architecture change or automation.**
Two CPU-only measurements reuse already-open real forks. This report proposes an
objective; it does not claim that a new objective has succeeded on D4MJ.

**Recommendation:** test a fixed-target, action-conditioned predictive-state
objective that minimizes the **worst fractional loss of demonstrated predictive
skill**, at the actual model's fixed capacity. Do not select another weighted sum
of Raw regression, reward heads and invariance penalties. History bisimulation is
a precise alternative when the intended abstraction is explicitly relative to the
native task; it is not an adequate specification of a general imagined world.

```mermaid
flowchart LR
  H[Real observation/action history] --> E[Raw backbone: existing evidence]
  E --> P[Trainable input projection]
  P --> B[Actual spatial Mamba belief]
  B --> Q[Belief-only future-test predictions]
  F[Real future observations under specified actions] --> T[Frozen evidence tests: local, joint, temporal]
  Q --> L[Worst normalized predictive regret]
  T --> L
  L -. gradients .-> P
  L -. gradients .-> B
  E --> C[PI Raw copy path]
  B --> C
  C --> G[Concrete generated state and feedback]
  G -. separately evaluate; not a predictive mean .-> H
```

## 1. What our architecture and evidence actually constrain

Source inspection covers WHITEBOARD §§1–9 and 18–22, the relevant NOTEBOOK
entries, `d4mj/lewm.py`, `20260927_levers/tworld.py`, and the original
`20261015_whiteboard/pi_model.py` / `pi_train.py`.

* **Raw/TC joint training:** four-frame projected-CLS next-state MSE plus .09
  SIGReg. TC centers each window over time before SIGReg; it does not impose
  task relevance. The encoder is frozen during the later bridge.
* **The spatial models use a different feature stage:** final Raw backbone
  patches, an additional affine-free per-token LayerNorm, commonly FP16-rounded,
  then the trainable 192→256 world input projection. They do not use the learned
  CLS projector. Do not transfer a projector/BN result to these inputs.
* **PI belief:** six spatial/temporal Mamba layers, with a finite real/generated
  observation window (normally 15 usable observations). Deployment rebuilds this
  window; this is not automatically an unbounded online recurrent state. The
  action token makes the returned current feature action-conditioned.
* **PI emission:** exact Raw-token copying after inferred scroll, hard edits,
  and stochastic disjoint swaps. At fixed belief its chance path cannot sample
  changes in HUD or mob counts. R59 readout accessibility, static mob retention,
  belief prediction, and generated dynamics are separate questions.

The strongest relevant observations are:

| Existing result | Consequence for an objective |
|---|---|
| R55: roughly 64% of target-change energy is persistent/rendering/HUD drift, 27% unseen entering terrain, about 9% identified consequential change | Raw squared error chooses an allocation by feature geometry and frequency. This is target energy, not measured PI optimizer allocation. |
| R2: much drift already occurs at layer 0/pixels, with deterministic lighting and camera position important | Predictable appearance is not necessarily removable by delayed prediction. Day/night can also predict real dynamics. |
| Raw rare-content decoding is strong; R59 projection/readout stages differ | Missing visual information is not established as the principal PI bottleneck. Linear decoding failure is not information absence. |
| R68: MoP minus Raw matched-D persistence −.152 [−.206,−.102] at 12k; mob-motion result −.079 [−.144,−.019] at 36k; consequence difference −.032 [−.102,+.039] unresolved | Patch prediction plus isotropic anti-collapse is an unsuccessful tested recipe, not a semantic retention criterion. |
| Corrected Part B: patch SIGReg locally opposes camera-aligned transport at all eight checkpoints; CLS SIGReg at seven, with three paired checkpoint indices | Marginal feature regularization can conflict with transport geometry. These local derivatives neither explain the whole R68 deficit nor establish a repair. |
| PI full-belief health AUROC .915/.904 versus native readout .800/.861; drink .635/.645 versus .546/.561 | Information accessible before emission can be suppressed downstream. Better belief alone is not a calibrated generated consequence. |
| PI fixed-history count variation is zero; simulator H1 variation occurs at 19/200 zombie, 87/200 cow, 14/200 skeleton roots | No representation objective can make the existing swap-only chance operator express all required conditional outcomes. |

The older proper-score audit already found nuisance allocation under Raw energy
scores. Its region score devoted .503 of systematic output-gradient allocation to
unchanged-HUD jitter. A proper score addresses distribution fitting; it does not
choose which observable distinctions deserve scarce capacity.

## 2. What the literature offers, and what it does not

These are different definitions of relevance, not interchangeable regularizers.
Primary sources and the precise passages inspected are in [SOURCES.md](SOURCES.md).

| Family | Required grounding | What it can discard | D4MJ failure mode |
|---|---|---|---|
| Predictive-state representations / approximate information states | A sufficiently rich set of future observable tests under actions, history support and learnable conditional laws | Histories indistinguishable by those tests | Predictable rendering belongs to an observation PSR. Finite tests/horizons omit distinctions. Action coverage and partially observed history matter. Kernel embeddings represent laws, not concrete scenes. |
| Action-conditioned bisimulation | Native reward and action-conditioned successor laws; a sufficient state/history, with all-action coverage for all-action claims | Differences irrelevant to the chosen reward/transition equivalence | Sparse delayed rewards and learned-transition errors weaken grounding. On-policy equivalence is weaker. Unrewarded detail useful for another task can disappear. Ordinary frame-MDP DBC does not establish POMDP memory sufficiency. |
| Information bottlenecks, VIB, sequential compression | A relevance variable/distortion plus a real stochastic or coded capacity constraint | Information not worth its distortion cost | Compression cannot define relevance. A predictable nuisance may be cheap and useful for the selected target; rare facts can cost little in average risk. Deterministic width is not measured bits. A conditional coding prior can make predictable old information cheap without making it consequential. |
| JEPA-style / self-predictive learning | Predictive views, a target encoder, noncollapse control and appropriate action/history conditioning | Distinctions omitted by the learned target or views | Noncollapse is not semantic sufficiency. Point regression can represent a mean; a sampled state cannot be replaced by that mean. A co-adapting target can silently redefine the task. Raw/TC/MoP provide direct local evidence of these limits. |
| Valid multi-view invariance / structured denoising | Views sharing all queried information, or explicit causal/factorization assumptions | View-private or structurally irrelevant factors | Lighting and fast motion are not automatically disposable. Shared predictable distractors remain. Denoised MDPs' reconstruction and structural assumptions are not a drop-in decoder-free solution. |

Ni et al. distinguish predicting a successor distribution from predicting its
expected latent. Their self-prediction analysis does not make noncollapse alone a
solution to relevance. Boots et al.'s PSR tests are intervention-conditioned; their
observational identification discussion explicitly uses blind policies. Federici
et al.'s multi-view result assumes the views are mutually redundant for the desired
task. These assumptions must be carried into an implementation.

**There is no evidence here for a universal, task-free instruction that retains
all potentially useful facts while deleting every predictable nuisance at finite
capacity.** One must specify a family of future evidence, tasks, interventions or
validated observation equivalences. Avoiding Craftax class labels does not remove
this choice. We can make it generic and explicit instead of choosing a mob list.

## 3. New real-data falsifications before training

### 3.1 Bounded kernels and action centering do not by themselves fix allocation

[Fixed measurement plan](MEASUREMENT_PLAN.md), [code](measure_real_geometry.py),
[results](geometry_results.json), [frame/checkpoint manifest](frames_manifest.json).
The first 32 distinct episode seeds in the already-open R55 selection are used:
32 roots, each with all 17 actions × four keys. Frozen canonical Raw CPU inference;
extra affine-free token LN and FP16 rounding match the spatial evidence stage.

Fixed Gaussian random Fourier features (RFFs): 64 features at each of three
bandwidths, calibrated exclusively on native TRAIN tokens. Median distance
l=16.41332; bandwidths l/8, l/2, 2l. Reconstructing the calibration draw and joining
the original episode IDs verifies 0/2,048 same-episode pairs; the source has 285
windows from 279 TRAIN episodes. No diagnostic frame calibrated the metric.

| Share of target-geometry energy on persisting-content cells | Raw squared distance | Bounded RFF distance |
|---|---:|---:|
| Scroll-aligned copy change | 58.31% | 65.99% |
| Future features centered over the 17 actions, fixed screen coordinates | 87.68% | 80.89% |

The first row rejects the claim that bounded kernel distance alone removes this
allocation problem. The second rejects action centering alone as a demonstrated
solution. Camera/view consequences remain large. Persisting-content cells are
74.27% of scored cells; their energy is not a certified measure of irrelevant
information. These are geometry measurements, not model gradients, learned scores
or a population event-frequency estimate. HUD strata use R55's coarse
whole-HUD-if-any-displayed-value-changed convention. Semantic strata only describe
the result; they are not loss weights. CPU inference/statistics took 29.51 seconds.

### 3.2 Immediate native outcomes do not specify the needed abstraction

[Code](measure_native_aliases.py), [results](native_aliases.json): the existing
opened native panel contains 200 roots from 143 episodes. There are 82 distinct
observed H1 vectors of 17 rewards/termination flags. Among 494 cross-episode root
pairs sharing that observed vector, the maximum action's P(death) differs by at
least .25 at H4/H8/H16 in 190/348/429 pairs, respectively.

This supports temporal/recursive tests rather than only immediate reward and
continuation classification. It does **not** prove equal H1 conditional laws:
reward has one observed branch/action, whereas death frequencies use the existing
32-key fan. Pairs reuse roots and are not 494 independent experimental units.
This analysis supplies no equivalence labels to a learner.

## 4. Objective A — preserve the worst fraction of predictable future evidence

This is the recommended **design hypothesis**, not an empirically selected winner.
It makes the currency of retention explicit, instead of assuming that any proper
score or information bottleneck fixes Raw's currency.

### Ground the future tests without naming consequential events

Let h_t=(o_0,a_0,...,o_t), z_t=E_theta(o_t), and
b_t=F_theta(b_(t-1),z_t,a_(t-1)). On the current spatial model this notation means
the corresponding finite-window calculation. A query includes a horizon and a
specified action plan U; define

    Y_q = psi_q(E_0(o_(t+1:t+k))),
    mu_theta,q = g_theta,q(b_t, U).

E_0 is the frozen, correctly staged Raw evidence encoder, not the trainable target
of a co-adapting JEPA. psi_q is fixed before fitting. The proposed small bank is:

* identical multi-bandwidth RFF tests at **every** patch position;
* joint RFF tests on position pairs selected by a fixed generic grid/random rule;
* joint temporal tests involving H1 and H4 evidence, plus a global sketch.

Bandwidths/scales and sketches use TRAIN only. No health index, object class, attack
mask, sleep label or future-selected event weighting defines the bank. Native
reward/continuation may be reported as downstream audits; they need not define A.
Joint tests matter: separate cell marginals cannot establish coherent alternatives.
Finite RFFs protect only their measured moments; they are not an injective encoding
of every possible future law. A projection that cannot resolve a distinction does
not make it irrelevant.

The predictor sees history only through b_t. Giving it Raw tokens or a copy buffer
as an extra shortcut would not test belief retention. Initial Raw backbone freezing
allows the existing trainable input projection and Mamba to be tested cleanly. The
general loss can reach an encoder too, but full ViT unfreezing requires RGB and a
consistent observed/generated-state interface; cached Raw tokens cannot do that.

### Normalize by predictable skill, not amplitude or total error

Fit on TRAIN a **history-blind** baseline m_0(q,U) and a learned, full-history
reference m_*(h_t,q,U). Cross-fit by episode. The reference can combine qualified
Raw-history and existing frozen Raw/TC/PI-belief readers; it never sees simulator
hidden state, a realized future, or DEV frames as prediction input. It must beat
the history-blind baseline out of episode. Existing weak or support-limited native
PI emissions are not an adequate reference ceiling by assumption.
For the first comparison, full history means the **same available 15-observation
window** as the student, not a privileged longer or full-episode past.

For each test group q define error second moments

    C_q^theta = E[(mu_theta,q - Y_q)(mu_theta,q - Y_q)^T],
    C_q^0     = E[(m_0 - Y_q)(m_0 - Y_q)^T],
    C_q^*     = E[(m_* - Y_q)(m_* - Y_q)^T],
    S_q       = C_q^0 - C_q^*.

Use only the positive eigenspace of S_q whose improvement exceeds the TRAIN
episode-resampling uncertainty. Freeze that qualification and its inverse-square-
root W_q. Unsupported directions are **unknown**, not irrelevant. In particular,
an underpowered rare-event estimate must not become evidence for deleting it.

The fixed-capacity objective is

    minimize_(theta,g) max_q lambda_max[
        W_q^T (C_q^theta - C_q^*) W_q
    ],

with the eigenproblem restricted to the qualified subspace. This is a minimax
normalized **predictive regret**, not a sum of task-specific losses. Optimize with
stopped adversarial directions from running TRAIN risk estimates, then ordinary
SGD on independent minibatches. Directions/normalizers never adapt to DEV results.

A history-blind model scores 1 in a qualified direction; matching the reference
scores 0; beating it may score below 0. The factual future remains the supervised
target: this is not distillation to the reference's forecast. The reference sets a
recoverable-skill scale and risk comparator. Its subtraction has no direct target
gradient; the choice of deficient direction changes the allocation.
Directional squared risk is proper for its conditional test mean. The minimax
reference-relative aggregate need not identify a unique calibrated distribution;
finite tests and slack against an imperfect reference allow nonuniqueness.

**Why this differs from Raw:** a large Euclidean amplitude, duplicated easy
coordinates or a large irreducible variance is not automatically a large reason
to spend capacity. A bad predictable direction cannot be hidden by summing many
already-good ones. Within a full, qualified subspace the generalized-eigenvalue
criterion is invariant to invertible linear reparameterizations of the tests;
finite estimation/qualification weakens that ideal property. A rare distinction
can receive a large *fractional* deficit if the tests and reference resolve it.
There is no rare-fact guarantee when they do not.

**Crucial limitation:** predictable lighting may still be protected. That is correct
relative to observation prediction, especially if phase changes transition laws.
The proposal avoids Raw's amplitude/count-based dominance; it does not magically
identify all physically irrelevant appearance. Valid independent rendering views
can remove view-private prediction skill. They cannot justify erasing shared
predictable phase or replacing the relevance definition.

Do not use copying for m_0: a copy baseline would exempt precisely the persistent
facts the belief is supposed to retain. Copying is a useful diagnostic comparator.

### Distributional and compression implementations

g predicts a conditional mean of **nonlinear joint tests**, hence a distribution
profile. Do not feed this profile back as a concrete Raw state. For an actual
stochastic world, evaluate psi on two independent complete generated trajectories.
The unbiased matrix risk is the symmetrized expectation

    C_q^theta = E[sym((psi_q(X_1)-Y_q)(psi_q(X_2)-Y_q)^T)].

This has the same population mean-profile risk. Squaring a finite sample average
instead adds a model-variance penalty and can reward deterministic output. This
extension still requires coherent individual samples and separately measured
persistence; matching finite moments is not a coherence guarantee.

Keep the actual width/context fixed in the first test. A later genuine rate
variant could minimize E KL[q(u_t|h_t) || p(u_t|b_(t-1),a_(t-1))] subject to the
regret bound, with a sampled noisy code actually feeding recurrence. That bounds
new-code information under its assumptions, not total Mamba memory or useful
information by itself. **No rate penalty is selected for the first experiment.**
Matching width and precision controls a resource budget; it does not prove that
capacity is currently binding rather than optimization or access being limiting.

Main risks: weak reference; poorly resolved tests; optimistic skill covariance;
rare conditional histories hidden by population averaging; insufficient action or
horizon support; unstable adversarial directions; optimization trading all skills
badly under insufficient capacity; predictor-head improvement mistaken for changed
belief; retained information never used by the emission mechanism. No nonconvex
convergence or universal control guarantee is claimed.

## 5. Objective B — all-action distributional bisimulation of histories

This alternative has a clearer answer to nuisance **relative to the current task**.
Let P_h^a be the conditional joint law of native reward R, continuation C, and the
next stopped-target belief B', given observed history h and intervention a.
Terminated successors use a fixed absorbing code. Define

    d_theta(h,h') = ||b_theta(h)-b_theta(h')||_1 / dim(b),
    c_d((r,c,b'),(r',c',b'')) =
        |r-r'| + kappa |c-c'| + gamma d(c b', c' b''),
    T_d(h,h') = max_a W_(c_d)(P_h^a, P_h'^a),
    L_B = E[(d_theta(h,h') - stopgrad(T_(d_target)(h,h')))^2].

The successor law must itself be fitted to factual joint native outcomes and
stopped successor beliefs with a proper distribution score. Otherwise a constant
encoder/transition can invent its own success. EMA target updates and grounded
native rewards are needed; they do not prove SGD avoids collapse. A small uniform
sample OT estimator is supplied in the accompanying component code. Treating a
single privileged simulator snapshot's fork distribution as the agent's posterior
belief law would be wrong in a POMDP.

This is a joint-law history variant, not a claim to reproduce practical DBC or
inherit its MDP theorem. It uses generic native rewards/actions/termination rather
than a Craftax event list. Rendering-only differences with equivalent controlled
future laws can vanish. Uncontrollable hazards remain when they affect those laws.

But arbitrary unrewarded world details may vanish too. Its grounding must propagate
through delayed effects, not stop at the H1 profile; the new native alias analysis
shows why. Sparse coverage, transition misspecification, truncation and the PI
swap restriction make a premature implementation particularly misleading. It is
therefore a useful task-focused alternative, **not the recommended general-world
objective for the first test**. Generic reward/termination heads alone are not B.

## 6. What is measurable before further world training

1. **Evidence/feature geometry:** the new forward-only results above already rule
   out two shortcuts. Existing Raw/TC/PI probes locate accessibility differences;
   source-pinned Part B measures a local optimization conflict. None selects A.
2. **Reference and test adequacy:** TRAIN-only episode-cross-fitted future-test
   heads, compared to history-blind, latest-frame, older-history-ablated and
   action-shuffled controls, can qualify predictable directions. This requires
   small reader fits, not a new world. It has **not** been run in this audit.
3. **Counterfactual availability:** the existing TRAIN `latent_forks` panel has
   512 roots / 497 episodes and all 17 H1 actions, but stores old CLS latents, not
   correctly staged spatial futures. Replay/extraction is needed. A real root is
   the independence unit; its 17 actions and repeated keys are not 17 episodes.
4. **Coverage and interpretation:** that TRAIN collector and legacy BC DEV differ
   strongly: damaging/safe H1 choices occur at 31 TRAIN roots versus 196 legacy
   DEV roots. Do not interpret transfer failure as information loss. Full-snapshot
   RNG forks vary chance conditional on that snapshot; they do not integrate all
   hidden states consistent with the visible history.
5. **Causal action plans:** H1 intervention fans identify their local supported
   action comparisons. For multi-step tests, predeclared blind action tapes or a
   specified intervened continuation policy are legitimate. Conditioning on a
   logged future behavior-action tape is not automatically a do(U) experiment.
6. **Appearance validity:** native source separates private render noise
   (`state_rng` used by rendering) from daylight phase, which affects zombie
   spawning. Renderer-noise resampling is a plausible physics-preserving view;
   arbitrary day/night invariance is not. A changed observation can still change
   what is inferable: match predictive laws only for mutually sufficient views.

No sealed evaluation pool should be used to fit tests, reference normalization,
heads, hyperparameters, thresholds or adversarial directions. Evaluation semantic
readers remain legitimate downstream audits, not objective-training labels.

## 7. Smallest meaningful D4MJ test — one paired retention comparison

This is a proposed registration, **not launched**. First qualify the TRAIN-only
reference/test bank; if it cannot expose useful action/history-dependent skill,
the experiment is not ready. That failure is an estimator/coverage result, not a
reason to run a toy or claim such information absent.

* Use both existing plain PI seeds, the actual 15-observation spatial Mamba and
  trainable Raw→world input projection. Freeze the Raw ViT. Give identical
  generic future-profile heads to both conditions, with history reaching them
  only through the belief; include local, joint and H1/H4 temporal tests.
* Reuse the 512-root TRAIN ledger by replaying RGB/spatial evidence. Split all
  fitting/calibration by episode. H1 data reuse is immediate after extraction;
  H4 intervened blind-tape continuations are a **specific missing data item**,
  not something present in the old CLS cache. Fix tapes independently of state
  and use the same roots/actions/keys across arms. Do not use test forks to fit.
* Control: uniform proper squared risk on the **same** frozen nonlinear future
  tests, restricted to the same TRAIN-qualified subspaces. Treatment: A's worst
  normalized regret. Both see identical batches,
  actions, horizons, initial heads, capacity and the existing phase optimizer.
  The contrast tests the combined normalization/allocation objective; it does
  not identify which of those two ingredients caused a gain. Keep current
  reference predictions and metric calibration identical and frozen.
* Use a matched head-only warmup, then a fixed **1,000-update** projection/belief
  continuation, with both PI initializations. This is a short allocation screen,
  not a claim that 1,000 updates is enough to judge long-memory potential. Freeze
  all details and the primary endpoint before any new DEV evaluation. Do not
  extend the budget because a result is negative.
* Primary endpoint: episode-held-out H1/H4 **generic joint future-test risk** in
  TRAIN-qualified directions, plus within-root action contrasts. Fix primary
  directions from TRAIN; show full held-out covariance diagnostics separately.
  Record absolute risk/skill and uncertainty, not just the normalized ratio.
* Refit identical fresh future-test readers on frozen resulting beliefs to
  distinguish head co-adaptation from changed accessibility. Compare older-real
  history against length-matched repeated-prefix controls and action shuffling.
  Use exact future evidence to verify the test pipeline. Report weak positive
  controls as inconclusive rather than an information-absence verdict.
* Existing mob/resource/damage/movement readers can audit whether generic
  improvements transfer. None enters training or model selection. Report their
  episode support; rare failures cannot be inferred away from an average score.

This tests **which real future information the existing finite-capacity recurrent
representation retains**, not whether supervised consequence classifiers can fit
labels. It does not train a new encoder from scratch, assert online persistence
beyond 15 observations, or establish actor readiness.

The boundary is deliberate: changing the belief while freezing PI's old emission
head introduces a coordinate/readout mismatch. Scoring that old head as a clean
world comparison would be a design error. Conversely, keeping all of PI's old
edit/chance posterior losses while replacing only its point term retains Raw's
old geometry inside those targets. That is not a clean replacement of the whole
objective. Do not declare A successful at imagination from the retention screen.

For a subsequent actual generated-trajectory test, the supplied two-sample score
can train the already-existing unrestricted Direct completion, at identical
capacity/objective-independent sampling in both conditions. It needs no new
architecture, but it is a separate world-training claim and is not launched or
scheduled here. PI's constrained chance support must not be the sole judge of
whether a learned belief knows how outcomes differ.

## 8. WHITEBOARD interpretation

| WHITEBOARD §9 question | What the proposed experiment can answer |
|---|---|
| Separate nuisance/chance/memory without semantic labels | A tests a generic observable predictive criterion. It does not uniquely identify physical nuisance or hidden-state uncertainty. |
| Compact coherent chance | Joint tests detect some coupling failures; a mean profile is not a sampled transition or a bit-rate result. PI's support limitation remains. |
| Sparse/fast information retention | Worst fractional skill can expose small predictable directions if tests, reference and exposure resolve them. There is no universal rare-event guarantee. |
| Memory and spatial addressing | History controls test useful retrieval within current context; no Long Mamba or world-addressing claim follows. |
| Decision quality and cost | Downstream audits can test transfer, but no actor result or sample-efficiency claim follows from this screen. |

**Decision:** stop toy proofs and generic encoder replacement. The next uncertainty
is whether changing the *allocation criterion* changes retained action-conditioned
future information in the actual belief. A is a concrete way to test that without
a Craftax consequence list. B is better grounded for a fixed reward task but
narrower than WHITEBOARD's world-model ambition. Neither has been established as
the best objective; the real-model comparison is what would discriminate them
from another attractive mathematical expression.

Implementation components: [objective_functions.py](objective_functions.py).
Syntax compilation passed. It contains risk matrices, qualification/whitening,
adversarial direction selection, a factual-target loss, an unbiased two-sample
profile score, an optional real Gaussian-channel rate, and small-sample joint OT.
It is **not an integrated trainer or validated training recipe**. An integrity
manifest records the measured inputs and implementation version.
