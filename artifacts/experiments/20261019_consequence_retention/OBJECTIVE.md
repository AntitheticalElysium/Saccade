# Precise candidate: protect declared future capabilities under compression

Let H be an observation/action history, Z=F(H) its learned representation, and q a
declared future query: an action intervention/tape, horizon and outcome/evidence
family. Its target is a **distribution**, not an independent sampled latent with
a squared point target. Native rewards/continuation need no Craftax object names.
Additional fixed evidence queries are necessary if the desired world must retain
facts not relevant to the current reward task. Evidence targets need validated
invariances; the encoder cannot silently redefine every target and then certify
itself sufficient.

For a proper score S define R_q(F,P)=E[S(P(.|F(H),q),Y_q)]. A precise retention
specification is

    minimize representation/storage/compute cost
    subject to R_q(F,P) <= R_q(reference) + epsilon_q, for every protected query q.

The reference is a learned, higher-information predictor calibrated on training
data, not an exact inference oracle and not held-out evaluation frames. Its own
adequacy must be checked. Proper scoring makes risk differences meaningful; it
does not make a poor reference good. Satisfying an expected-risk constraint is
not a worst-history or rare-state guarantee.

For a fixed capacity test, impose competing prediction pressure and optimize the
Lagrangian with nonnegative learned multipliers. That is what the local experiment
tests. Its explicit observation decoder is only a controlled competitor for
capacity, **not a proposed image-reconstruction objective for D4MJ**.

The population KL identity says which distinctions a zero-excess-risk solution
must retain. It says nothing about SGD convergence. Our failed anonymous one-bit
codes are direct evidence against silently replacing that optimization question
with the existence proof. The successful continuous profile models show that
the native delayed targets are learnable; they do not remove the compression issue.

## What persists under this definition?

A historical distinction must survive for as long as it changes a protected future
law under a supported action. It need not have the same coordinate/value over time:
the representation may evolve while its future-query capability is preserved.
Independent transient noise does not change the law. A persistent but currently
irrelevant appearance bit need not survive this task abstraction. A genuinely
random consequential event changes the future *law* and must not be suppressed
merely because its realized sample is unpredictable.

This remains conditional on query coverage and relevance. It is impossible for a
small state to retain every distinction for every unknown future task. Our exact
two-nuisance-bit example is an explicit demonstration. Thus reward/continuation
alone is not proposed as the complete WHITEBOARD objective.

## What remains to define before D4MJ training

1. A protected query family broad enough for the desired imagination, with native
   outcomes plus evidence for history/unknown-content questions.
2. Action/horizon coverage and target adequacy, including rare contexts. A logged
   policy's future actions cannot automatically be interpreted as interventions.
3. Tolerances/exposure tight enough for the intended rare-event capability. At
   p=.001 in this controlled family, complete forgetting costs only .001754 nats;
   the toy's .01-nat allowance would permit it.
4. An optimization procedure that actually preserves the capabilities while
   compressing, and a recursively coherent generator using the state. Neither
   follows from static decoding or the current positive neural example.

The current results do not justify selecting a new scalarized loss, replacing an
encoder, or changing PI. They justify defining/test-fitting these anchored future
queries before spending a world-model training budget.
