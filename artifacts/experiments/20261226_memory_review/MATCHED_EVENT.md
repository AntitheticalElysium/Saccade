# Is the first waking memorable simply because it earned a +1?

This follow-up is prompted by [the earlier row removal](EVENT.md). I know the 1,214-case result and the label counts. I have not run the controls here. The earlier experiment did not hold reward constant in the placebo. Almost every repeated waking after an unambiguous +1 first waking has another +1 available in that life.

Use the same 5,000-update Craftax checkpoint, same real histories, no supervision or refitting. Within a life locate an observed +1 on its first waking. Find the last exact +1 earned while awake before that event and the next such +1 after it. Require the prior and later control to be in the same life, nonterminal, and at least two rows away. Start all interventions together, only once **all three** are eligible direct reads in that life. Compare denying each event singly to the intact model. No outcome, action or belief in the recorded stream is changed. Score changes at a later waking and during other phases. Use real held-out world clusters, retain all observations and report support. 

A second control keeps every reward and error vector present **in the accessed store as a multiset**, but swaps the two explicit next-outcome fields of the relevant row with the ones on its last nearby unrewarded sleeping row in that life, otherwise leaves the keys and times intact. Both items have to be available before either is edited. This tests whether attaching the payoff to its original situation and time matters given correlated neighboring circumstances. The same swap with an unrewarded **awake** row (the last before sleep within that life) tests separation by context. The original recurrent state and all other rows still carry their own evidence. These are deliberately artificial, local interventions. No retrieved value is written back.

* Primary direction is a greater increase in the log odds of a further +1 versus the actual reward following removal of the earlier waking than following either equally rewarded event. Also report the actual log probability cost and the field exchanges. An increase in hypothetical odds alone does not establish improved calibrated accuracy.
* Verify equality up to intervention, consistency of the intact path with the earlier measurement and placebo coverage by world. The question of another life, event type or game is separate.

### Earlier design, same intervention

The first census showed 1,042 potentially eligible repeat wakings. Before running the matched removal, extend to AP1.5 on the same transitions at 5,000 updates. The older association stores its transition in the arrival row. Subtract exactly the rank-one write for the situation after the command and the corresponding incoming observation. Update the read only from the time when **both** designs can see all three events, including the older agent’s lag of five, and stop at the end of that life. Compare effective normalized attention to that single write and the changes in next-reward predictions. AP1.5 has no explicit residual field to exchange. A smaller direct effect can coexist with the event being remembered in the carried state, so compare the intact scores too. This is a check on reliance on a direct record. It is not a matched training attribution.

## Pilot result

429 lives from 143 worlds furnish matched entries. There are 1,042 later waking events in 142 of those worlds, with mean age of the relevant record 714 steps. At such a decision one head assigns **41.4% [38.3, 44.6]** of all weight to that one waking record. The other two exact +1 records receive 1.34% and 2.24%. On eligible awake observations the same head's weight at the original waking is 0.78%.

| Edit to records of that life | Multiplier on the odds of another payment | Increase in loss of the realized outcome, nats |
|---|---:|---:|
| Delete earlier waking from the available reads | 1.737 [1.651, 1.834] | +0.00874 [0.00306, 0.01477] |
| Delete earlier, awake +1 instead | 0.990 [0.987, 0.992] | −0.00027 [−0.00047, −0.00010] |
| Delete later, awake +1 instead | 0.981 [0.977, 0.985] | −0.00051 [−0.00116, 0.00003] |
| Exchange the two fields with a nearby sleeping row | 0.946 [0.932, 0.960] | +0.00059 [−0.00075, +0.00201] |
| Exchange them with an earlier awake row | 1.746 [1.659, 1.844] | +0.00877 [0.00307, 0.01479] |

The stricter removal contrast against the mean of the two other +1 removals is +0.00914 [0.00327, 0.01539] nats. This is evidence for using a previously rewarded **situation**, beyond sensitivity to arbitrary rewards. The exchange makes the analysis more specific. What matters looks closer to “a payment in sleep” than a rigid timestamp. Every nearby sleeping swap was with a row one or two steps earlier, while the awake swap was typically 12 steps earlier (range 11 to 100). Context and offset remain partially confounded, so this is evidence of a particular learned binding with some temporal tolerance. General-purpose episodic reasoning is a much larger claim.

At delays of at least 500 observations (503 repeats) the log-odds effect still gives a multiplier of 1.58, but the benefit in log loss on the realized outcome is unresolved (−0.00024 [−0.00505, 0.00415]). On 706 repeat wakings with no net reward the measured intervention increases log loss by only 0.00029 [−0.00070, 0.00124]. Separating causal use from forecast quality matters.

[Differences](paid_effect.json) · [Matching](paid_cases.py) · [Counterfactual stores](matched_event.py)

## Against AP1.5

AP1.5 uses the command-time third-layer state and the ensuing observation to update a running association. At each eligible read I subtracted only the corresponding contribution before normalizing the read. The intact old forecast had mean log loss 1.4278 on the same 1,042 events. The pilot scored 1.3980, a paired improvement of **0.02985 [0.00250, 0.05844] nats**. This is the improvement of the whole trained agent on that set. It is larger than the current pilot's direct dependence on this record alone.

Removing the earlier rewarded waking changed AP1.5's payout log odds by **0.00007 [0.00003, 0.00010]**. Its control-adjusted change in actual log loss was centered at zero [−0.00003, 0.00004]. The pilot's additional event-specific change in loss over AP1.5 was **0.00913 [0.00326, 0.01538] nats** versus the mean of the equally rewarded controls. The two architectures keep and access evidence differently. The experiment establishes selective dependence on an earlier encounter in this pilot. It cannot isolate which implementation change taught it. A fact could also be recovered through other paths in the old recurrent network.

The older CPU worker received SIGTERM after writing scores for 81 worlds. The service reported no reason. I resumed the remaining worlds from the completed files under the same settings. Every eligible world is included. The original GPU service was healthy with zero restarts during this incident.

![Removing a particular past reward in the pilot and AP1.5](event.png)
