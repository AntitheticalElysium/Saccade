# Relevance, precision and fixation: review of the proposed principle

2026-10-29. Read-only design/literature review at HEAD `3a552ce9`. No model calls, training, fixes, or changes to
canonical design. Relevant user turns were read separately in the rebuilt log: consequence/return preference
(10-23), no actor-shaped world objectives (10-24), and action discovery as possible warm-up (10-29).

## What the proposal gets right

The broader relevance criterion includes external causes of the agent's future, not only effects of its own
actions. A zombie that can damage the player belongs in that set. The endogenous/exogenous factorization in Efroni
et al. supports this interpretation. It does not itself assign priorities among relevant variables or teach a
generator to predict them. The measurement motivating a change remains the weak consequence predictions, not
merely their small fraction of G1.

Separating attention for learning the model from attention for choosing an action is coherent. A familiar stochastic
process may no longer teach much about its dynamics, while observing its current realization can still be useful
for action selection. This does not require two separate controller networks; that is an implementation choice.

## The source papers narrow the claims

Efroni et al. Definition 1 requires factored endogenous/exogenous dynamics and a block observation model. Its
guarantee assumes near-deterministic endogenous transitions. AC-State additionally uses deterministic endogenous
dynamics, full state decodability, coverage and bounded-diameter assumptions. Craftax's stochasticity, hidden state
and irreversible outcomes make direct transfer of these guarantees inappropriate.

AC-State Appendix E explicitly warns that its minimal control state need not preserve everything a task needs:
block colour can be irrelevant to physical control but essential to a red-block goal. Thus endogenous closure is
a useful default, not a complete task-universal preservation criterion.

Feldman and Friston model attention as inference about sensory precision (inverse variance), using neural
simulations. Reliability of evidence and importance for control are different quantities. A dangerous but poorly
visible object can have low sensory precision and high importance. The paper does not establish that one signal
must control both gaze and arbitrary semantic loss weighting.

The linked PMC3240232 is the 2011 conference contribution "Dopamine-mediated action discovery promotes optimal
behavior 'for free'", which discusses Redgrave and Gurney's 2006 proposal. It is not the original 2006 review.
These are motivations for action-discovery hypotheses, not validation of a fixation mechanism in M0.

## Input-dependent weighting: correct ideal result, with conditions

Let I be all information given to the denoiser, including the noise level, and Y its clean target. For a fixed
encoder/conditioning distribution and a strictly positive weight w(I) treated as fixed when optimizing the
denoiser, minimizing E[w(I) ||Y-D(I)||^2] still gives D*(I)=E[Y|I]. Conditioning on I makes w(I) a constant.
Coordinate-specific strictly positive weights have the same componentwise result.

Outcome weighting generally changes that target. For example, if Y is binary with P(Y=1|I)=0.1, weighting positives
by 9 and negatives by 1 moves the regression optimum to 0.5. This is a mathematical illustration, not an M0
experiment or a claim that any particular learned weight would work.

The qualifications matter:
- Zero weights leave parts of the prediction unconstrained.
- Jointly minimizing through an unconstrained learned weight can reduce the weight instead of improving prediction.
- Changes to the jointly learned representation are not covered by the fixed-encoder statement.
- Preserving the ideal denoiser target does not guarantee finite-capacity optimization or correct few-step sampling.
- Calling a weight "attention" does not by itself settle whether it respects the user's no-rebalancing constraint.
  The distinction is the actual information dependence and gradient graph, not the name.

## Surprise, progress and information value do not fade in the same way

A well-learned 10%-probability event remains surprising when it occurs: its log loss is -log(0.1), not zero.
Sensor noise also leaves irreducible residual error. A raw error signal therefore does not automatically fade when
the distribution has been learned. A mechanism must distinguish reducible model error from stochastic variability.

Decision-time information value concerns uncertainty about the current world. A perfectly learned zombie movement
distribution can still leave uncertainty about where this particular zombie is now. Looking can remain useful.
Learning-oriented information concerns uncertainty about model parameters/capabilities; these are distinct jobs.

The accounting's instantaneous derivative is not measured learning progress over an interval or a test of a gaze
policy. The statement that the consequences' "own drive" is reversed is also incorrect: own-gradient descent has
nonpositive local change by construction; at checkpoint 10 the recorded own-only drink slope is -8.50 in the
script's per-1000-step scale. It is some combined-gradient forecasts that reverse. The claim that a progress
criterion would classify drinking as noise has not been tested.

## Numerical and architectural claims needing qualification

1. The proposed 3-5x fixation lever is not established by counting 16 peripheral plus 64 foveal coordinates. The
   fovea contains convolutions across the crop, including a final 3x3 convolution over its 3x3 token grid
   (model.py:80-82). One cell can affect several glimpse tokens. Coordinate count does not measure semantic loss
   weight or bound the benefit of learned placement.
2. "Most G1 is scroll plus entering terrain" is not a measured decomposition. Moving-frame map cells contribute
   24.4%; all glimpse tokens 40.5%. Those categories do not isolate scroll or entering content.
3. Clipping is global over model.parameters() (train.py:299), including encoder, belief and auxiliary heads. The
   denoiser-only accounting does not identify which module/loss dominates the global clip norm.
4. Drink AP 0.90 establishes useful accessible cues for that task. It does not clear all representations, hidden
   state or entities as possible bottlenecks across the whole system.
5. The reward-head timing gap is real for a direct offline forecast proxy, but no extra forecast head is
   mathematically compulsory: the existing generator can sample future percepts and the outcome heads can read
   them to estimate a pre-outcome reward distribution. Its present consequence errors make that estimate
   unreliable. Forecasting through the chain and backpropagating a task loss through the generator are different.

## Timing and actor independence

The controller's inputs must be available when it chooses a fixation. Its training feedback can legitimately
use later errors or rewards; that is not itself outcome leakage. A hindsight oracle with access to the realized
successor is different from a causal policy trained with retrospective feedback.

DECISIONS.md:25 and the 10-24 discussion exclude a BC head and value-aware world losses. That is not automatically
a ban on every use of a frozen value estimate to evaluate a sensor policy. Conversely, a learning-oriented gaze
policy also changes which crops the world model receives. Gradient coupling, observation selection and action/data
collection should be stated separately before deciding whether a proposal respects the existing rule.

## Recommended scope of the next design discussion

Keep three questions separate: what must remain representable/predictable, where additional observations help a
decision, and which training examples/errors deserve more learning effort. Input-conditioned weighting and
action-discovery warm-up are candidates, not selected remedies. Specify the causal inputs, target, gradient paths,
nonzero coverage and stochastic-noise treatment before adopting one. Entities must remain representable even when
the controller does not fixate them (the standing user requirement).

Sources read:
- [Efroni et al., Definition 1 and assumptions](https://arxiv.org/html/2110.08847).
- [AC-State, sections 3 and 5, Appendix E](https://arxiv.org/html/2207.08229).
- [Feldman and Friston, abstract and introduction](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2010.00215/full).
- [Original Redgrave and Gurney review, bibliographic record/abstract](https://pubmed.ncbi.nlm.nih.gov/17115078/).
- [Linked action-discovery conference contribution](https://pmc.ncbi.nlm.nih.gov/articles/PMC3240232/).
- [Gottlieb and Oudeyer review, abstract](https://www.nature.com/articles/s41583-018-0078-0).
