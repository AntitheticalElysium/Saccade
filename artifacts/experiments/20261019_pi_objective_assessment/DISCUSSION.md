# Objective selection before another training campaign

2026-10-19. Discussion and source audit; **no new objective training or model results**.
The user asks for a cheap, general way to identify a better objective for WHITEBOARD
sections 8–9. The unstarted generator study is held; see
`../20261019_pi_memory/OBJECTIVE_SCOPE_CHANGE.md`.

## What the record supports

- E1/E1b/E1f: short-trained global-latent Mamba fails at much longer inference
  histories; long-history training with sufficient independent windows helps.
  L4→L64 continuation used 5,000 updates after pretraining, not the same total
  budget as scratch. H16 .400 versus the strong short-window reference .406
  establishes no clear imagination advantage. These are not spatial PI models.
- E17: Mamba's same-slot recall gain from window5→15 is .246902/.278756, moved-slot
  gain .009057/.009676. Fixed-clock replacement/SSM-reset controls support actual
  older-history use. Health catches29/337 and46/337 teacher-forced, zero aligned
  self-fed. The frequently quoted +.005314 H16 contrast is Mamba–attention; a
  separate long–short parent comparison at seed8 is +.005277[-.005532,.017497].
  Neither resolves. Context, extra training and recipe differ in the parent comparison.
- Current P1 is explicitly a matched 3,000-update **PI history continuation**,
  not a published LongMamba method. It retains native recent time rows and aliases
  older rows to0. It has a fixed short control and same-weights reset. A negative
  has narrow recipe/budget scope; it does not refute longer training or scratch.
- R55: 60.6% persistent/context-rendering,26.7% entering terrain,~9% consequential
  target-change energy under its labels and scroll-aligned-copy baseline. This is
  not a measurement of PI optimizer allocation or a proof of a particular remedy.
- The October10 program already measured class gradients, cross-batch consistency,
  loss swaps, AdamW-preconditioned projections and historical learning curves.
  Late D-scratch projection81.3% on never-seen terrain,1.3% own-state changes. Those
  estimates concern that checkpoint/data/objective, not current PI. The earlier
  "90% of every update is random" statement was explicitly withdrawn.
- E21: damage detection .733 teacher-forced versus .060 aligned self-fed (15/250),
  with a .5-unit threshold and the historical real-fit reader. This is evidence
  against promoting a loss from one-step damage gains alone, not a compatible
  numerical comparison against today's PI protocol.
- Current PI count-support control: eight samples at each3,200 real histories per
  seed have type-count span0 under both readers; exact H1 simulator fans vary at
  19/200 zombie,87/200 cow,14/200 skeleton roots. This supports a stochastic-output
  support limitation. A deterministic afterstate can still change counts/HUD;
  the limitation is conditional variation from the chance operator, not a claim
  that PI can never produce any arrival.

Sources: NOTEBOOK sections E1/E1f,E17 completed endpoint review/E17 H16,E21,
October10 gradient/currency results,R55; current failure-localization report and
`count_support_cpu.py`. No old metric is relabelled as a current controlled comparison.

## The scientific distinction

A useful objective must predict the intended object: expected consequences,
coherent sampled states, or a sufficient recurrent belief. Squared error is correct
for conditional expectations and can also be correct for a deterministic transition
given sufficient inferred chance. Applying a point prediction to an unconditioned
random successor produces means; this does not make all uses of squared error wrong.

An exact two-outcome example makes the difference explicit: if Y is equally likely
-1 or+1, predicting0 has expected squared error1; independently sampling the true
law has error2. Expected energy scores instead are1 for the point forecast0 and.5
for the true law (smaller is better). The mean is the correct expected value and an
incorrect sampled state. This is an analytic illustration, not a new model result.

A proper distributional transition objective addresses averaging and calibration;
it does not by itself identify nuisance. Predicting all current Raw latent variation
probabilistically can still waste capacity on rendering. Reward/continuation provide
generic task relevance, but sparse outcomes do not identify every useful distinction,
and policy-correlated data do not identify unobserved action consequences. More history
must both contain useful evidence and receive a learnable signal; an objective cannot
recover evidence absent from the inputs or create outcomes excluded by the operator.

"Not hardcoded to Craftax" can mean learning from observations, actions, rewards,
termination and temporal relationships only. Mob/HUD/timer/terrain labels can remain
evaluation instruments. It does **not** imply one environment proves generality.
Selecting a generic loss repeatedly on Craftax metrics can still overfit Craftax.
Without assumptions or a relevance signal, observations alone do not specify which
unpredictability matters to an agent. There is no established universal scalar winner.

## A bounded separating screen worth discussing

1. **Validate the candidate objective's incentives before optimizing it.** Reuse
   existing forecasts/forks and prior control results: conditional means/ghosts,
   preserved marginals with wrong temporal coupling, frozen copies omitting action
   effects, nuisance changes and old-history removal. Check analytically or on fixed
   forecast banks that the proposed criterion rewards the correct object. A point
   expectation loss preferring a mean is not a failure if expectation is its purpose.
   A denoising training loss cannot be compared numerically to an energy score as
   though both are forecast likelihoods; compare all trained models with common
   behavioral measures. Do not rerun R55, the old gradient census, or completed
   shuffle controls merely to rediscover the same result.
2. **Only then test a few actual updates on isolated copies**, if agreed as the next
   intervention: same parent, episodes, context, transition support, minibatches and
   optimizer state. Use a fixed time/update cap in minutes. Warm any auxiliary head
   on cached TRAIN features first; gradients from a random head do not diagnose
   belief relevance. Measure actual parameter/update movement and independent-batch
   H1/H4 behavior, rather than gradient magnitude alone. Such a trial tests local
   learning-signal usefulness, not convergence or the potential of slow mechanisms.
3. **Judge separately:** persistence, event/count calibration and temporal coupling,
   within-root action consequences, and recursive degradation. Use semantic labels
   only for scoring, not loss weighting. Existing DEV panels are opened; selecting
   objectives on them is exploratory even when episodes are training-held-out.
   Later confirmation needs an unused permitted panel and a locked recipe, not
   repeated peeking at sealed final sets.

The candidates describe complementary responsibilities, not three equivalent scalar
losses: a coherent conditional transition distribution; generic consequence/reward
and continuation sufficiency; and branch-aware multi-step prediction. Compare one
changed responsibility at a time. Unmatched self-fed MSE against a single independently
random future recreates averaging; richer sampled support plus a different head is
not a pure objective ablation. Fit-accessibility and gradient alignment are diagnostic
evidence, not proof of future imagination quality.

GradNorm adjusts task gradient scales and PCGrad handles conflicts **after tasks
have been defined**. Neither tells us which world distinctions matter. Energy scores
are proper joint scores, but practical correlation sensitivity can be weak; temporal
coupling controls remain necessary. Primary sources:
[GradNorm](https://proceedings.mlr.press/v80/chen18a.html),
[PCGrad](https://arxiv.org/abs/2001.06782),
[Scheuerer–Hamill](https://repository.library.noaa.gov/view/noaa/22327).

## Implication for WHITEBOARD

Row separation without semantic training labels is the main objective question.
Chance support/compactness, retention, spatial addressing and decision sample cost
remain separate requirements. A cheap screen can falsify a bad signal and identify
local promise; it cannot certify the best long-run objective or solve all five open
questions. Finish the near-complete matched memory study at its registered budget,
then interpret it at that scope. No automatic budget extension, new architecture,
actor or generator training follows from this discussion.
