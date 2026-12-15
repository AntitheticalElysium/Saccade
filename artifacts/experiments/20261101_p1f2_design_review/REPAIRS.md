# What the regression repairs mean inside Saccade

2026-11-01. Explanation and proposed separating tests; no change to the approved learner or P1-F2 objective.
Evidence: `../20261101_regression_localization/REPORT.md`. New mathematical checks in this directory do not
demonstrate a learned-model fix.

## One loop, with distinct jobs

```mermaid
flowchart LR
    B[Current belief] --> A[Actor: action and fixation]
    A --> P[Predict belief]
    P --> X[Sample peripheral percept and light]
    X --> G[Sample fine view at the requested fixation]
    P --> G
    A --> G
    X --> O[Reward and termination models]
    G --> O
    P --> O
    O --> U[Correct belief with observations and outcomes]
    G --> U
    X --> U
    U --> B
```

The proposed factorization removes the current query from the peripheral generator, not past foveal evidence from
the belief. X is an observation, not a concrete complete simulator state. The actor continues reading its belief,
and the same reward enters the imagined return and belief update. TSP remains a training-time teacher; it is not the
mechanism that samples the future at deployment. Records/store can later extend the belief/conditioning interfaces.

P1's learnability chooser asks where another training crop is useful. P3's VoI policy asks which observation will
improve a decision. Good learning locations need not be good decision locations once learned. P2 is presently world
post-training, not a phase with an already established VoI actor. Keep that distinction and its explicit fixation
schedule. With the world frozen during P3, training progress is not an intrinsic objective for its eye.

## Repair A: train the outcome readout across the queries it will encounter

The existing reward/continuation head may underuse information available in its own inputs. That is demonstrated
for beta's random-gaze table predictions: a short uniform-input head refit improves generated table-attempt fair
Brier .0675 -> .0203/.0207 without changing the encoder, Mamba or generated samples. A matched guided-input refit
does not. However, uniform refits worsen guided table scoring, and wake/death remain poor.

The repair direction is ordinary head training with broad, coherent gaze coverage and validation across policies,
not blindly installing the uniform diagnostic head. Keep useful foveal evidence: it can legitimately sharpen a
posterior. Check marginal reward/termination distributions for each fixed query after integrating over its possible
glimpses; an actor must not create expected reward by choosing a passive view. This remains necessary after the
new physical-query mask. It is especially important if P1 uses retrospective target-dependent crop selection.

This changes neither the role of reward as an observation nor the actor interface. The demonstrations establish
accessibility and a partial readout repair, not globally calibrated imagination.

## Repair B: integrate the learned field more accurately where that helps

On frozen beta, Euler-8/no churn increases random-gaze risky death .0059 -> .0576 (recorded .1445) and improves its
fair Brier. This is a measured inference-level effect with no retraining. It leaves a large deficit and does not
repair the wake timing or table readout. Higher terminal noise trades premature wakes for missing required wakes.

The implementation is a sampler recipe at the existing generator interface. The new two-stage F2 model needs its
own physical/glimpse schedule and measured cost; the old sampler result is not evidence that eight steps is optimal
for that model. Keep false-event, conditional timing and coherence readings alongside counts/recall. No sampler has
yet earned adoption as a complete repair.

## Repair C: train the distribution actually produced by generation

P1 trains `D(real_future + sigma * noise, history)` with the diffusion loss. It trains reward/continuation heads
on **real successor** percepts. Numerical autograd confirms reward/continuation do not directly reach D. They do
shape perception and memory, so the issue is not that consequences are absent from every learning signal.

Our wake control shows a generation gap already at the first pure-noise query. This does not justify replacing
diffusion with pointwise regression from independent noise to the one recorded future: for a stochastic future,
that would favor averaging/modes instead of learning the distribution. Nor is inserting the real future an
admissible repair.

### Start with the already planned distributional P2 route

CURRICULUM §2 already proposes two independent generated futures, a joint energy score, and gradients through the
sampler and belief update, with the encoder frozen. This is the existing architecture's route for judging complete
generation, not only reconstructions of noisy real futures. It has not yet demonstrated a repair.

A bounded diagnostic can start at horizon one from actual prefixes, freeze the representation and belief to remove
target drift, and compare native G1 continuation against the same continuation plus sampled-percept scoring. Use
natural training data, matched optimizer/data budget, and independent sample draws; keep the predeclared wake/stay,
random/risky, count/coherence and both-gaze dev readings. This asks whether training the actual sampling path repairs
its conditional forecast without another full encoder run. Longer histories then follow the existing exogenous-action
window restriction; horizon-one predictive tests do not establish causal action generalization or actor value.

### An explicit generated-outcome gradient is a separate, untested amendment

Current P2 detaches sampled reward/termination values (`CURRICULUM.md:85-99`). Their errors can affect distance
weights, but do not supply a derivative through the outcome probabilities into the generated percept. Therefore
including reward in the score does not automatically teach the denoiser how to change its sample to fix reward.

If that missing route is targeted, one concrete generic candidate uses the **existing outcome probability heads**.
For a real prefix/action/query, generate two independent complete percepts P1/P2, and let q1/q2 be the frozen
heads' predicted probability vectors for joint (reward-bin, termination). Score the observed environment outcome y:

    L = dot(q1, q2) - q1[y] - q2[y].

Conditional on the prefix, E[L] = ||q_bar||^2 - 2 q_bar[y], where q_bar is the model's marginal outcome forecast.
This is the multicategory quadratic proper score up to a constant. Backpropagate through the head's **input**, the
sampled percept and the denoiser; hold head parameters fixed during the diagnostic so the readout target cannot
move to flatter the generator. There is no multinomial draw in this gradient path, no hard-coded wake rule and no
simulator-state training label. The real environment reward and termination already belong to the architecture.

Independent draws matter. Scoring each independent sampled event against the one recording favors the mode for
rare binary events. Even naive squared error on a finite two-member mean penalizes sample variance. The fair
two-sample score removes that extra term. Exact CPU enumeration (`check_forecast_score.py`) with truth probability
.2 gives optimal generated frequency 0 for those naive objectives and .2 for the fair objective, with the score
identity verified to 2.3e-16. A separate multicategory autograd identity verifies derivatives with respect to q1/q2.
These are mathematical checks, not training results or confirmation of a full M0 gradient implementation.
The counterexample concerns an independently sampled forecast matched pointwise to a recording; it is not an
argument that EDM's correlated noisy-target denoising objective is mathematically invalid.

[Ferro's fair-score analysis](https://empslocal.ex.ac.uk/people/staff/ferro/Publications/ferro2013.pdf) supports the
finite-ensemble distinction; [Pacchiardi et al.](https://jmlr.org/papers/volume25/23-0038/23-0038.pdf) supports training
generative forecasts with proper scoring objectives. Neither validates this particular composition with Saccade's
learned outcome head. Its parameter gradient route, weight/scale, computational cost and sample independence need
explicit tests before any learner change.

The natural separating continuation would compare (A) G1 only, (B) G1 plus the planned sampled-percept score, and
(C, only if explicitly chosen) B plus this generated-outcome probability score. Same frozen representations,
parent checkpoint, frames, optimizer schedule and fixed budget; no class rebalancing or checkpoint cherry-picking.
No such training has been launched by this review. Do not silently fold C into tonight's P1-F2 chooser test.

## What this still cannot guarantee

- Correct outcome marginals do not identify the correct physical scene. A generated percept can exploit a learned
  head. Keep the latent/percept objective and independent physical/state/coherence readers; check more than the
  head used for training. A full quadratic outcome score is proper for outcomes, not strictly identifying of worlds.
- If the belief lacks hidden achievement history or cooldown state, forcing the image generator to compensate can
  create misleading visible evidence. Diagnose/fix that memory deficit rather than calling reward improvement a
  physical repair. The bright wake and table tests were selected precisely to localize accessible-state cases.
- Good one-step forecasts do not prove recursive consistency or real-environment decision value. Successful bounded
  tests should lead to the declared P2/S2 and actor/control test, not an indefinitely expanding proxy campaign.
- P1-F2's selective grounding and shared features may improve the physical generator indirectly. The physical mask
  and chooser do not create the direct generated-outcome gradient above. Conversely, this generator-training repair
  does not teach a useful sensing policy or establish that glimpse evidence survives in memory.

These are compatible repairs at different interfaces. They preserve the fovea's contribution and the belief-MDP
loop; they do not make precise peripheral reconstruction the goal, restore a hidden-world simulator, or require
records/store for failures already visible in the current frame. The TSP nuisance/semantic tradeoff remains a
representation question to measure separately and hold fixed inside the chooser comparison.
