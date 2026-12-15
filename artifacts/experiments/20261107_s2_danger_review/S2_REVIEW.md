# Independent S2 proposal review, 2026-11-07

Reviewed `saccade/design/S2_PROPOSAL.md` at bfafb929, TEST_SPEC, CURRICULUM,
STEP_SPEC, the terminal-window audit and current oracle code. CPU-only checks in
checks.py / CHECKS.json; no GPU jobs or Claude files changed.

## Verdict

Keep the three layers: coherence, consequences, decision usefulness. Moving beyond
aggregate entity counts is necessary for this project. Training BC first and
resimulating its continuation is a useful frozen-world decision test. The proposal
already correctly says static tests cannot prove sufficiency for P3.

Do not implement the current truth/ranking definitions or freeze the proposed
blockers unchanged. They can reject an exact model for the wrong reason. The
issues below concern identification and evaluator power, not a demand for another
architecture intervention.

## 1. L2 compares incompatible states after trajectories diverge (lines 48-54)

After independent stochastic branches, the simulator's state is not the state
depicted in a generated frame. Conditioning on an adjacent zombie in the model's
frame does not make the separately replayed simulator's state an oracle for that
situation. Choosing 'imagined versus real' in open question 4 is not a sufficient
definition of the estimand.

Two valid but different measurements:

1. From a shared real observed prefix, compare model and simulator **trajectory
   distributions**, using the same exogenous action schedule or the same feedback
   policy rule. Stratify by information at the shared start. After branches
   diverge, each feedback policy acts on its own observations. Compare event
   timing, return/death distributions, and joint summaries, not paired futures.
2. Check **internal transition consistency** within generated histories: inventory
   bookkeeping, feasible observed prerequisites, visible health and sampled
   outcomes. Only apply laws whose determinants are observed/identifiable there.
   A complete simulator state cannot be reconstructed from a percept by assumption.

Domain-specific conditional event curves are also useful: condition each domain
on its OWN situation, report support and hidden-state/cohort differences. Those
are distributional diagnostics, not isolated per-step model error.

The same issue affects N5. Do not label an imagined belief with the recorded
future's health, inventory or achievements. Its target must follow its own
generated observation/reward history; use real-percept replay as a separate
control. A probe trained on real beliefs need not calibrate on generated beliefs.

CPU counterexample: two independent correct Bernoulli states, with next reward
equal to each trajectory's own state. Both worlds have P(reward=1|own state=0)=0.
Conditioning the simulator reward on the MODEL's state=0 gives 0.5 and falsely
reports an error in a perfect model.

## 2. L3's full-state oracle is privileged, not the belief's noise ceiling (60-76)

The model predicts Q(history, action), integrating unobserved state uncertainty.
The replayed-state simulator estimates Q(hidden state, action). A correct model
need not match every hidden-state-specific ranking. Independent simulator draws
reduce environment sampling noise but not this information mismatch.

CPU counterexample, exact quantities: two equally likely hidden states share the
same observation/history. Action A pays only in state 0; B pays only in state 1.
The exact belief gives both actions Q=0.5, and either action is Bayes optimal.
Ranking against the privileged oracle is only 50%. The proposed 'above random'
blocker fails the exact model, even with infinite rollout samples.

Keep the privileged oracle as a labelled upper-bound/reference diagnostic.
The primary deployment-aligned reading should be actual expected simulator
return of the selected observable-history policy versus BC across held-out starts.
That comparison can be valid without recovering an exact hidden-state posterior.
Pair comparisons by parent episode/start and keep true evaluation draws independent
of any action selection based on noisy oracle estimates.

## 3. Four model / eight oracle samples need an evaluator-power qualification

The proposal correctly asks for corruptions, but must also make a correct
stochastic model pass. Analytic CPU check: a Bernoulli(0.1) reward action versus a
deterministic 0.05 action. Exact model and environment agree on all distributions.
With four model draws and eight simulator draws, independently estimated action
gap signs agree only **47.83%**. Two independent eight-draw oracle estimates agree
only **50.97%**. Rare outcomes are absent from 65.61% / 43.05% of those estimates.
Weighting agreement by the simulator-estimated absolute action gap, as proposed,
makes the first score **41.61%** in this example; it does not fix the problem.

Thus an 'above random by 3 SE' gate can fail a perfect model. Normalizing by the
oracle agreement does not repair that. Establish sample budgets on effect sizes
that matter, use independent selection/scoring draws, report unresolved gaps,
and use a fixed declared refinement/budget rule if additional samples are allowed.
Do not resolve uncertain action gaps by calling them wrong rankings.

## 4. The named exogenous bank is survival-censored (42-46)

Independently regenerated the exact S0 admission rule from current DEV labels:
**2,236 windows, 257 source episodes; 12 recorded terminations, all at step 16.**
There are zero recorded deaths at steps 1-15. This is not an early-death reference.
Fresh oracle branches may die earlier, which makes exchangeability with the
admission-conditioned recording problematic rather than repairing the recording.

Use the precommitted terminal-inclusive admission contract already prepared in
`20261102_p1f15_readiness/P2_DATA.md`, applied to DEV as well as TRAIN. Continue
precommitted actions if a generated branch outlives the recorded death; absorb
each trajectory on its own actual termination. Do not pad time truncation as death.
Retain the historical 2,236-window reading as a labelled legacy comparator.

Also, health 0 <=> termination is not the complete environment rule. The installed
Craftax predicate is health<=0 OR lava OR the environment time limit. Current DEV
labels contain no positive-health terminations, but the general gate must handle
the other causes and distinguish collection truncation. Health<=0 implies done;
the converse needs its stated domain restriction.

## 5. Align L3 with the actual P3 contract; keep its scope honest

- 'PMPO improves exactly where rankings agree' is too strong (13-17). PMPO uses
  sampled advantage signs, the critic/return estimator, regularization and policy
  optimization. Correct first-action ranking under BC is useful evidence, not an
  improvement theorem for the learned actor. Value equivalence concerns specified
  Bellman updates/policy/value classes, not this blanket claim.
- Argmax first action followed by BC is a **one-step planning stress test**. It is
  not the PMPO update itself. Prefer that honest name over 'exactly P3'. Preserve
  its real-return comparison: it is valuable even with this limitation.
- BC continuation is a sensible starting-policy reference, not coverage of every
  future actor. Expert-mixed starts expand coverage; they do not establish coverage
  of all competent-policy states. A later actor can exploit other regions.
- Settle the fixation contract. TEST_SPEC S3 says SAME controller in both arms,
  fixation learning later; the new proposal calls fixation part of the actor.
  Evaluate the controller P3 will actually use on both model and simulator
  observations. Random gaze is an additional control, not automatic certification
  of learned-gaze behavior. Declare gaze comparisons before inspecting failures.
- Use all 17 physical actions unless P3 is explicitly restricted to BC support.
  Dropping actions below BC probability 1% hides exactly the low-prior actions a
  model-exploiting actor might discover. A fixed restricted action panel is fine
  as a scoped diagnostic, not a full exploitability gate.
- Without a value function, a 16-step truncated return cannot certify delayed
  consequences or the future lambda-return bootstrap. Preserve that limitation.
- Oracle closed-loop BC requires rendering, encoding, belief updates and policy
  inference too. It is not just CPU simulator stepping. Measure the complete
  pipeline. All-17-action L3 costs 544k model frames and 1.088M oracle steps at the
  stated 500 starts, m=4/m'=8, H=16, before prefixes or policy evaluation overhead.

## 6. Thresholds and diagnostics need a limited, operational contract

- Ratios '<0.5 or >2' and 'twice true false-positive rate' need absolute error
  bounds, support and uncertainty. A finite oracle seeing zero events does not
  establish zero true probability; ratios to zero are undefined. Current danger
  ratio JSONs already demonstrate why epsilon denominators are misleading.
- Predeclare decision-critical families and population weights. Avoid turning
  every imperfect rare tool count into a universal veto regardless of actor use.
  Preserve failed scientific readings without demanding a perfect simulator.
- Require pass / fail / unmeasured or unresolved, with independent parent-episode
  uncertainty. Many per-family/depth/action tests need a declared primary hierarchy
  rather than interpreting every noisy extreme as a blocker.
- Keep the existing joint-trajectory proper-score / calibration diagnostics.
  Matching counts, persistence and marginal event rates does not establish the
  correct joint distribution. They need not become additional hard gates.
- Define generated-camera alignment for motion/revisits. The S0 oracle knows
  simulator positions; M0 does not expose a predicted world position. Do not align
  generated trajectories with the recorded future's player trajectory by default.
- F4 outcomes are already known. This is a post-result harness-design proposal,
  which is legitimate; do not call the resulting F4 reading a blind preregistered
  test. Freeze the repaired harness before judging later model changes.
- The additional L2/L3 vetoes amend TEST_SPEC's earlier two-blocker rule. Agree and
  document that amendment before applying it automatically. No P3 launch follows
  from this review.

## Recommended scope for the first implementation

Keep L1-L3, with corrected trajectory references and the production sensing/return
contract. First validate against a correct stochastic oracle, hidden-state toy
examples, survival-censored admission, wrong-action predictions and delayed/fake
consequences. Then read F4 as the known baseline. This gives a useful diagnostic
for choosing P2's objective without promising necessary-and-sufficient conditions
or using every S2 miss to name a unique defective component.

Sources checked: Grimm et al., https://arxiv.org/html/2011.03506 and
https://arxiv.org/html/2106.10316; Lambert et al.,
https://proceedings.mlr.press/v120/lambert20a.html; PMPO,
https://arxiv.org/html/2410.04166. The source code for Craftax's terminal predicate
is `.venv/lib/python3.12/site-packages/craftax/craftax_classic/game_logic.py:5`.
