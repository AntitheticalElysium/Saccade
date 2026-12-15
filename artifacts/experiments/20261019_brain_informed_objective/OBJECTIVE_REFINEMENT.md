# What the brain evidence adds to the objective contract

2026-10-19. Research proposal, not a selected loss or architecture. Read with
`REPORT.md`, `SOURCES.md`, and the earlier
`../20261019_persistence_objective_research/OBJECTIVE_CONTRACT.md`.

## A specific functional target

Learn an information state that predicts generic future evidence and native
outcomes under actions, remains usable after relevant evidence disappears, and
distinguishes uncertainty about persistent state from transient observation noise.
Preserve each imagined branch's shared assumptions until dynamics or new evidence
justify changing them. The brain evidence motivates these capabilities; it does
not establish an optimal scalar loss implementing them.

Three distinctions prevent a misleading implementation:

1. Learning a reusable regularity across episodes is different from retaining a
   particular newly observed fact inside one episode. A random room layout may be
   unlearnable before arrival but should become usable memory after observation.
2. Updating a persistent belief is different from processing the current event.
   An outlier may warrant little change to a persistent estimate while still
   requiring an immediate response. Do not mask out surprising consequences.
3. An attended/readable item is different from the total stored information.
   Memory must be tested by later use or retrieval, with appropriate controls.

## Generic query family

Use future feature evidence, reward and continuation, rather than semantic
Craftax classes. Add temporal demands through the examples/queries, not through
named timers, mob types or a semantic event weight table.

| Capability | Query / teaching obligation | Required check |
|---|---|---|
| Sensory tolerance | Predict compatible evidence across justified appearance changes | Preserve action/outcome distinctions; never assume arbitrary adjacent frames are invariant |
| Hidden state | Predict futures that differ despite identical recent observations | Remove or replace old evidence using matched controls; assess the effect on a future target |
| Delayed retention | Answer a future query after its informative observation is no longer visible | Training examples and credit paths span disappearance and later use |
| Episodic binding | Recover relationships among evidence from the same episode/context | Changed views/cues must retrieve the appropriate episode, not a common category or current pixel location |
| Consequences | Predict native outcome distributions under supported actions | Separate discrimination, calibration and within-root action comparisons |
| Coherent uncertainty | Predict joint paths, including revisitation of sampled facts | Correct marginals and persistence alone are insufficient; necessary changes must also occur |

A query can be an observed future patch/feature, a native outcome, or a sequence
of these. It need not be a natural-language question or an extra neural head.
Delayed querying is a teaching/exposure requirement, not an automatic recommendation
to increase sequence length or add a memory module.

## Retention value, rather than raw surprise

A normative definition of the usefulness of memory m for a query q is its expected
reduction in proper forecast error relative to the available belief b:

\[
V(m;b,q,\mathbf a)=\mathbb E\left[
\ell(p(Y\mid b,q,\mathbf a),Y)
-\ell(p(Y\mid b,m,q,\mathbf a),Y)\right].
\]

This is our computational definition, not a claim that a brain measures this
quantity. With true conditional distributions and log scoring it is a conditional
information quantity. Crucially Y is grounded in the declared future evidence and
outcomes: it is not mutual information between freely changing latent targets.
Importance depends on the query/action distribution. Unknown future tasks require
a broader retained evidence family or additional assumptions/capacity.

This definition also does not provide a ready-made sampling weight. Exact expected
gain can be costly and policy dependent. Finite probes and untrained/OOD history
erasure do not reliably estimate it. Before using a proxy to prioritize training,
check that it predicts independent held-out future improvement and does not
prefer irreducible visual corruption. Brain-inspired naming is not validation.

## What a practical objective must still specify

- A grounded evidence target and a justified way of reducing appearance nuisance.
  Frozen Raw features remain a reference, with their known geometry limitation.
  A better encoder/data recipe can be investigated separately. Joint targets must
  not improve their own score by discarding difficult consequential distinctions.
- A proper conditional/joint forecast criterion, or a realized-innovation-coupled
  deterministic conditional target. This does not select diffusion, a codebook or
  a particular number of chance variables.
- Histories and future-query lags that actually require the proposed memory;
  exact initialization, carry, truncation and read semantics at deployment.
- Coverage of action alternatives at comparable histories. An information-retention
  objective does not identify missing counterfactual outcomes from replay alone.
- Evaluation of perception, state updating, emitted transitions and feedback
  separately. Avoid rewarding a model for keeping everything unchanged.

The reference remains predictive adequacy subject to a compute/information cost.
Neuroscience does not supply universal coefficients or the final query family.
The evidence does support keeping sensory tolerance, future usefulness and
temporal retention as separately testable obligations, even if one network learns
all three.

## Narrow next empirical comparison

Use one factorial delayed-retrieval/forecast test before a long objective campaign:
cross appearance-only variation with persistent hidden change versus transient
corruption, while requiring a later future prediction after the informative cue
has disappeared. Keep cue availability and action/query plans matched, use unseen
episodes, test positive controls, and score persistent state, current event and
future observation separately. Hidden generative labels belong to evaluation,
not to the training objective. The present exact HMM diagnostic validates only the
noise-versus-state distinction within this design; it does not train a neural
memory or validate a natural-image encoder.

Existing PI memory native/belief/reset measurements supply complementary project
evidence and should finish at their original budget. No additional model training
or architecture change follows automatically from this document.
