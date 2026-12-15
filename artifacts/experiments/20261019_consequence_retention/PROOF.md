# What is proved, and what is only tested

All logarithms below are natural. Write h for binary entropy. The environment,
action randomization, observation schedule and one-bit state are fixed by PROTOCOL.

## Proper outcome prediction protects the distinguishing fact

For any neural encoder distribution Z|history and native outcome decoder q(Y|Z,a),
the population risk minus h(.1) is

    E_{history,Z,a} KL(Bernoulli(p(S,a)) || q(.|Z,a)).

Thus zero excess risk forces the decoder's two action probabilities to equal the
true (.9,.1) or (.1,.9) pair almost surely. They distinguish S. In particular, a
representation independent of S cannot attain the optimal risk. A sufficient
one-bit implementation Z=S exists; it need not retain N or transient noise.
This is a statement about the optimum, not neural convergence.

For the policy choosing the largest q(Y=1|Z,a), if it selects the wrong action for
a particular S,Z, then the *two-action average* KL is at least

    c = log(2) - h(.1) = .368064207... .

Proof: minimize the sum of the two Bernoulli divergences under the incorrect
ordering of their means. The optimum is the tie q0=q1=.5. Therefore

    expected regret <= (.8/c) * (population outcome risk - h(.1)).

The bound includes sampled encoder randomness. It requires the randomized,
uniform coverage of both query actions and this specified Bernoulli family. It
does not follow from one action's loss, a co-adapting latent target, an arbitrary
reward function, or a low average image error. A finite sampled TEST score is an
estimate, not the population inequality. Evaluator access to the controlled
environment's exact law is used to verify the bound, not to fit the learner.

## Why simply adding the outcome can still prefer nuisance

For deterministic one-bit encodings of (S,N1,N2), enumerate all 2^8=256 maps.
After dropping eight constant transient-noise entropy terms and two zero-valued
cue fields, the optimal fixed-evidence prediction score is

    H(N1|Z)+H(N2|Z).

The optimal native-outcome decoder adds H(Y|Z,A). Encoding S gives
2 log(2)+h(.1). Encoding either balanced nuisance bit gives
log(2)+h(.18), since S has prior .1. The latter is strictly smaller.
The separate executable enumerates every deterministic code, rather than assuming
these two candidates exhaust the possibilities. Randomized encoders cannot lower
the optimum of this unconstrained conditional-entropy sum: conditional entropy is
concave in the encoder channel, whose extreme points are deterministic channels.

For an outcome tolerance near h(.1), the constraints can reverse this preference.
The exact demonstration uses h(.1)+.01 only as a population illustration. The
neural study instead sets its thresholds from learned reference models on
training-only native fork outcomes. Those two threshold identities must not be
confused.

## Persistence, noise and limitations

S is persistent but unobserved after frame 0. A memoryless late-frame encoder sees
no S evidence, because all other input variables are independent of S. It cannot
improve on choosing action 0 (90% correct, expected reward .82). A sufficient
learned memory can achieve 100% correct choice and reward .9; individual outcomes
remain stochastic and cannot be forecast perfectly.

The delayed native query therefore identifies a distinction ordinary next-input
prediction does not reward. It does not identify every persistent physical fact.
In fact, a one-bit representation sufficient for S has no spare information for
the independent N bits. If a new task later rewards N, that abstraction fails.
This is an explicit counterexample to universal retention from one task's reward.

Neither this theorem nor a successful neural fit establishes coherent spatial
generation, unknown-content consistency, general long-context extrapolation,
counterfactual coverage in an observational dataset, or validity of visual
augmentations. Those remain additional WHITEBOARD requirements.
