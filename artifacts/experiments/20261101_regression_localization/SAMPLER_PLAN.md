# Sampler / objective separating test, declared before reading results

2026-11-01, follow-up to D1. Earlier sampler factorial measured entity counts and a movement functional, not the
reward/death chain. Test actual frozen models, complete histories and complete percepts; no cross-model swaps,
no synthetic hybrid token states, no optimization.

Worlds: P1-F and beta checkpoint 10 (matched full teacher comparison). Original P1 checkpoint 10 is a descriptive
reference, not a matched causal arm. Both S1 random and guided histories/queries. Exactly D1's frozen first-200-dev
panel/classes/rows. Four independent futures per prefix, common seeds and initial-random-draw procedure per
algorithm, with eight native context frames. Entire model and heads unchanged; only sampling steps/churn vary.

Primary algorithm remains production Euler-3/churn1. Factorial: Euler steps {3,8} x churn {0,1}. Secondary
convergence check: Euler-32/churn1. All arms reported, no best-of selection. The predeclared practical candidate is
Euler-8/churn0, since earlier count readings identified it; the other arms separate steps from churn and check
whether gains continue. A smoke (12 episodes / 8 rows per class, two algorithms only) is engineering validation.

Readouts use D1's native full reward distribution and exact reward-marginal death. Include random contexts (false
events/overall calibration), input-defined risky/adjacent/sapling classes, and outcome-selected achievement cohorts
(recall only). Report real-percept references and recorded outcomes; episode-cluster paired uncertainty on changes.
Reward event is net reward > .5, damage is reward < -.05; these are not identical to every achievement/health event.

Interpretations:
- Improved sampled event means toward recorded values **and** no worse input-defined Brier/false-event readings:
  evidence of a usable inference-level improvement, not proof the learned field or full recursive world is correct.
- Achievement recall rises while random-context false events/Brier worsen: tradeoff, not a repair.
- Entity counts improve but the reward/death chain does not: the count fix is insufficient at the actor interface.
- Increasing integration effort fails to recover an event: the tested sampler changes are insufficient; it does
  not uniquely establish encoder loss, because conditioning, learned dynamics, and output readout remain.
- Timing and GPU memory recorded. No change of default sampler or training launch based solely on these diagnostics.

No rollout-actor result or multi-step robustness claim from this one-step test. All arrays and source hashes saved.
