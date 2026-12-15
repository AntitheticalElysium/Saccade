# Brain-informed retention and prediction: independent research plan

2026-10-19. Direct user request: investigate how biological learning selects,
retains and updates information, derive general principles for WHITEBOARD 8–9,
and assess whether a better encoder or broader experience can address nuisance.
This is separate from the running matched PI memory evaluations. The held
generator study, active sources, registered splits and checkpoints are untouched.

## Questions

1. Which findings distinguish sensory tolerance, learned task relevance, episodic
   binding/retrieval, and prediction of action consequences? Separate human/animal
   measurements, computational models, and our proposed engineering implications.
2. Does surprise identify what to retain? Check changepoint versus outlier evidence
   and genuinely contrary evidence about replay/planning and imagination.
3. What supports persistence across views and delays, and what does not establish
   a stable vector, unlimited context, or a particular recurrent architecture?
4. How do the findings constrain a generic objective, without Craftax semantic
   labels, an assumed universal neural loss, or premature architecture changes?

## Source and execution contract

Read primary papers' relevant methods/results/limitations, record URLs, retrieval
times and file hashes when obtainable. Do not treat reviews, search snippets or a
normative model as causal measurements. Retain unavailable-source limitations.
No new world/actor/generator training. The existing GPU evaluations continue;
research and any new exact diagnostics run on CPU in this directory only.

## Registered small logical diagnostic (before execution)

Question: can the magnitude of visual surprise alone select the correct persistent
state update? Use two generic binary hidden Markov processes with different ratios
of persistent physical change to transient observation corruption. No neural
network, Craftax data, labels, fitting, or hyperparameter search.

- Change-dominated context: hidden-state flip probability .08, observation-error
  probability .02. Noise-dominated context: flip .02, observation error .08.
- Exact first surprise given a known preceding state: both have probability .0968.
  Compute the posterior state and next-observation forecasts under each context.
- Fixed simulation: seed 2026101907, 8,192 independent episodes, 160 observations
  each, equiprobable regimes and initial hidden states. Evaluate the final next
  observation using causal histories of 1/15/63/159 observations. Exact Bayesian
  filters with a .5 regime prior; parameters supplied, never estimated. Compare
  unknown-regime mixture, known-regime oracle, and fair-coin baseline using Brier,
  log score and regime discrimination. Bootstrap 2,000 draws by episode, fixed seed.
- Distinguish the actual noisy observation target from the hidden-state target;
  no inference is scored against an unavailable future during conditioning.
- Report results as a controlled mathematical illustration of identifiability
  and memory, not neuroscience evidence, PI measurements, or a proposed repair.

Deliver a source ledger, an evidence-to-objective assessment with explicit gaps,
the saved diagnostic, and a concise report relating conclusions to all five
WHITEBOARD questions. No loss weights or architecture selected from analogy.
