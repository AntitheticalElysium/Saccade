# Can the agent distinguish two different unusual rules?

Exploratory follow-up. I have seen the 5,000-update directional damage and fatigue results. The corpus assigns default values **independently per law**. It does not draw one global standard-vs-unusual bit. However, 29 of 30 damage quartets and 24 of 26 fatigue quartets compared the default against another value. A model learning only that the usual setting is absent could do well in that contrast.

Repeat the comparison on the new 5,000-update agent, this time excluding the default setting of the tested law for recipient **and both donors**. All three pasts still have the same player-noise rate. Re-pair from scratch, without using the scores, using the original largest-bin strategy. The new condition has fewer worlds. Its purpose is to check specificity. Episodes are reused across the follow-ups. No changes to the plan's original decisions.

For damage, assess the donor-pair directional log odds of the recipient's nominal penalty versus the rival amount on the same stricter event definition. Also report the realized reward likelihood, the signed change in the conditional mean for the five damage bins, all eligible late steps and late nonattacks. For fatigue, compare the first sleep of each life across all worlds in the new pairing as well as late in life history. Report all quartets, bounds and leave-one-group sensitivity. Preserve the original result whatever happens. A null with a wide interval remains unresolved.

## Result

**Fatigue survives the challenge.** In 52 worlds, 13 disjoint quartets, using a donor that matches the recipient’s unusual fatigue period saves 0.03282 [0.01743, 0.04770] nats per transition during a first sleep (7,193 observations). Ten of thirteen groups favor the match. Leaving out one group at a time gives 0.02812 to 0.03562. The all-late advantage is 0.00238 [0.00065, 0.00429]. The all-late awake advantage is only 0.00013 [−0.00010, 0.00049]. The result supports a distinction between different worlds even without the default law. Behavior, bodily state and history remain different across donors.

**Precise damage matching does not.** Among 64 worlds and 16 disjoint quartets, the prespecified contrasting log odds on 458 stricter attacks shift by −0.00002 [−0.00259, 0.00372], compared with +0.0491 [0.0248, 0.0741] in the original pairing. The realized-score effect on those 458 cases is +0.00476 [−0.00097, 0.01260] nats. Across the broader 642 awake attacks it is +0.00376 [0.00116, 0.00701]. Some damage-related signal survives. Evidence that the agent identifies the requested specific nonstandard amount is lacking. Weak differences in the severity mixture and in the prevalence of danger could both contribute.

This is the reason I would **narrow** the interpretation of the first [attack result](HARM.md). That odds effect was real in its own comparison. These different comparisons do not imply that the model has a dedicated binary default detector. The data were generated with the settings crossed independently. The original pairing algorithm nevertheless compared the default with an alternative in almost every quartet. A future fit should report these two kinds of comparisons separately.

[No-default analysis](nonstandard.json) · [Code](nonstandard.py)
