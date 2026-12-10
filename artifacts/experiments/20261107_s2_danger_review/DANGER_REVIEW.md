# Independent danger review, 2026-11-07

Read plans and code for K=8, M1/M2, C1-C3, D1-D2; inspected saved JSON results,
including newly completed C3 on F3, and ran CPU consistency/stratification checks.
No GPU work or changes to Claude's experiments.

Also reviewed the final written C1-C3/D1-D2 results and route map committed as
40c9a2a3 during this review. The source explicitly acknowledges the unmatched
health cohorts; retain that distinction in summaries.

## What is established

1. **Increasing trained sampler resolution from K=4 to K=8 does not repair
   danger.** Risky death 0.036 -> 0.043 versus recorded 0.128; ready-zombie damage
   0.082 -> 0.086 versus 0.321. This rejects the proposed simple step-count repair
   at those settings. Say 'not fixed by 4 -> 8', not 'all possible samplers ruled
   out'. K=8 also changes the shortcut step conditioning to its flow-trained code.
2. **The failure extends beyond combat/health to passive HUD evolution.** C1/C2
   use the same deterministic timer-cohort selection, including identical true
   rates. Point ratios generated/recorded:

   | timer | F3, 16 EDM steps | F4, 4 shortcut steps |
   |---|---:|---:|
   | food decreases, awake | 0.720 | 0.476 |
   | food decreases, asleep | 1.406 | 0.484 |
   | drink decreases, awake | 1.363 | 0.742 |
   | drink decreases, asleep | 1.613 | 0.588 |
   | energy decreases, awake | 1.026 | 0.539 |
   | energy increases, asleep | 1.005 | 0.275 |

   This is heterogeneous; neither 'every non-action timer <=0.5' nor a purely
   health-specific story fits all rows. F3 over-draws some changes, so higher is
   not invariably better. Sleeping energy increase is especially clear: true
   0.101, F3 0.1015, F4 0.02775 on these matched histories. Perfect energy-9 waking
   does not imply correct time to reach energy 9 during free running.
3. **M1 finds weak health transitions in both directions.** Examples: asleep
   adjacent-arrow damage 0.005 versus 0.318; awake need damage 0.010 versus 0.038;
   quiet awake/asleep health recovery ratios about 0.31/0.38. Some rare strata
   have broad intervals. These are cause-defined observational cohorts, not every
   cause independently intervened on.
4. **M2 localizes the broad input route, not the internal cause.** In 232
   nonterminal simulator pairs, both-zombie inputs wake 0.688 and damage 0.072;
   cache-only wakes 0.685 and damages 0.054; memory-only gives 0.014/0.006.
   This refutes the particular 'wake uses memory but damage does not' explanation.
   It does not prove the health query receives the full cause at usable strength.
   Attention/routing from a cached cause to the health output can still differ
   from routing to map/lighting. 'The broad cache path is active; the health
   response is weak' is supported. 'Not routing' is too strong.
5. **C3 finds a weak early health estimate, not a good estimate erased by the
   sampler.** F4 pure-noise health projection mean is 0.0289 [0.0254,0.0327]; final
   sample mean 0.0678 [0.0548,0.0826]. Wake projection is 0.564 then 0.656.
   F3's corresponding health means are 0.368 at sigma5, 0.159 at sigma20, 0.230
   after 16-step sampling. These are normalized latent-axis projections, **not
   event probabilities**. The final F4 projection exceeding 0.5 in 5.55% of samples
   is also not identical to the health reader's 'any decrement' event.

## Important limits / corrections

- **C2's health comparisons are not matched to F4 M1.** F4 M1 selects capped
  strata with RNG 2111; C2 includes timers then selects health with RNG 2112.
  The true rates differ (e.g. sleeping need damage 0.008 versus 0.021), confirming
  different cohorts. The timer comparison above is matched by construction, and
  the saved F3/F4 zombie-curve transition IDs match exactly (CPU assertion). Do
  not claim a clean paired F4-minus-F3 effect for every M1 health stratum.
- C3 first estimates and final samples use different random seeds (j versus j+7).
  Its aggregate comparison is valid descriptively, not a within-future mediation
  test. F3's sigma5 field is not its exact churned first evaluation (which is
  above 5). None of this invalidates F4's directly weak tau0 field estimate.
- D1's pooled exposure-success correlation 0.105 is not a proof that data cannot
  matter. Splitting the nine health bins gives F4 awake rho=0.636, asleep=-0.300.
  These are exploratory, small-cell descriptive correlations, not established
  effects. D1 also conditions on recorded hits and thresholds support by repeated
  futures rather than independent histories. Do not interpret it as calibration
  or a clean test of exposure causality.
- D2 shows substantial second-tool examples: per pass 1,296 for wood pickaxe,
  593 stone pickaxe, 310 iron pickaxe, 733 wood sword, 947 stone sword, 208 iron
  sword. Thus absence of examples is false; frequency/composition can still
  contribute. First-tool appearance and another unit of a held tool are different
  predictive tasks; successful first tools do not establish shared '+1' learning.
- The epsilon-denominator ratios in zero-truth cells are not meaningful. For
  false gains/drops report absolute rates and intervals. For example, a model
  false gain of 0.00475 against zero should be reported as 0.475%, not billions.
- Full-state ready/cooldown strata are privileged diagnostics: the model only
  sees a history. Their discrepancy can include uncertainty about hidden state.
  The deficit is nevertheless not solely a privileged-oracle artifact: risky
  histories defined by nearby danger/low health and the observable timer cohorts
  also show under-response. Require actual information accessibility before
  demanding each hidden-state-specific oracle rate.

## Interpretation for the broader system

The leading **description** is under-conditioned passive state evolution, not a
general inability to change digits. F4 learned action-driven resource increments
and the energy-to-wake relation, while health effects and several autonomous
timers remain weak. Output copying/low signal, routing to a particular output,
hidden timer inference, and objective allocation can all produce this pattern.
These experiments do not causally select one of them, and do not identify which
part of F4's combined recipe caused the regression.

The route map's 'every consequence' description is too broad: sapling, eating,
kills and repeated tool counts remain counterexamples to a universal
action-triggered-success rule. A proposed 'shared DO increment mechanism' is
also not established solely because multiple materials increment accurately.
Holding an action ID fixed does not demonstrate algorithmic transfer across
items. These are useful hypotheses about the pattern, not mechanisms proved by
the route swaps or the exposure table.

This matters directly for P2/S2: accurate conditional prerequisites are not enough
if trajectories reach them at the wrong speed. Test health, needs and recovery
timing together with danger, including false changes. More sampled steps alone
is not the demonstrated repair. A health-only reweighting or another fovea/mixer
change is not justified by these findings alone.

Readouts from healthy recorded prefixes already fail; this cannot all be called
P2 exposure bias. P2 may improve it with an appropriate trajectory objective, but
the objective and outcome-gradient contract must be demonstrated, not assumed.
