# A particular event or a general feature of the world?

These are additional tests on the existing pilot. The question about sleep came from Claude's inspection of checkpoint 2. It was not a primary endpoint. No task indicator below goes to the agent. I used simulator records offline to identify when a property was true and to choose which stored row to edit.

## First establish what happened

Classic awards the wake achievement once per life. There are 738 first wakings in the 144 development worlds. Applying the pilot's net reward >0.5 rule detects 590. Taking damage can swallow the rest of the nominal payoff. I used the achievement transition, the death boundary, the row with the incoming consequence, and the time of the query that predicts it. A donor's record has to exist before the asking block. With the revised timing and event labels, foreign history still hurts the forecast far more when the donor has already woken in its life. See [the exact indexing](sleep_events.py) and [the saved native comparisons](native_sleep_2.json).

A swap by itself admits several explanations. Another world changes the situation, number of nights, survival, skew of the donor's earlier rewards and the available history. Blanking all memory actually *improves* the average score specifically at the first paid waking by 0.1002 nats, even though it worsens forecasts over the entire first sleep by 0.0291 nats per step. We need both panels. Overforecasting a rare event can improve the score on positives and damage calibration across all opportunities.

## Remove just one earlier row

Use the intact sensor sequence and the full original write tape. At each eligible query from the first block in which the achievement is readable, exclude the row containing that earlier waking's consequence. Replay the recurrent layers above the read. Keep the same evidence visible on screen, same observations, actions, history before the edit and every other memory. Repeat the test removing the row just before or after that event. Restrict the comparison to later wakings at which all three rows are already available.

On 1,214 repeat wakings in 143 worlds the result is selective. Head 1 gives the single earlier waking row **39.8% [37.0, 42.6]** of its mass here, compared with 0.75% on other awake steps after that record becomes available. It also attends strongly during the ongoing sleep. The intervention tests whether that observed attention influences the forecast.

| Direct intervention | Odds multiplier for a second payout | Increase in actual log loss, thousandths of a nat |
|---|---:|---:|
| Remove the event | **1.706 [1.629, 1.793]** | **8.62 [3.30, 14.18]** |
| Remove the previous row | 1.071 [1.058, 1.085] | 0.53 [−0.23, 1.26] |
| Remove the next row | 0.9995 [0.9988, 0.9999] | −0.01 [−0.03, 0.00] |
| Hide the event's outcome only | 1.610 [1.545, 1.682] | 7.25 [2.31, 12.37] |
| Hide its signed forecast error only | 1.247 [1.215, 1.281] | 2.43 [0.36, 4.55] |
| Hide both fields | 1.673 [1.600, 1.756] | 7.90 [2.67, 13.26] |

Odds compare the model's forecast probability of the bin containing the actual reward plus one to that of the actual reward. The multiplier is the exponential of the mean change of those log odds. This is neither a 71-point increase in probability nor a prediction that the player actually received more. Other consequences can be present. Among 802 later wakings with unchanged health, removing the event increased the log odds by 0.629 [0.566, 0.695], although the change in actual loss was small and unresolved.

The two explicit fields overlap. When the outcome was already absent, also removing the signed error cost another 0.65 [0.18, 1.26] thousandths of a nat. When the error was already absent, removing the outcome cost another 5.47 [1.61, 9.46]. The model uses both in this setting. It would be premature to infer that training with either one alone would fail.

**Duration matters.** Among 832 repeats at least 256 steps later, the earlier event still affected the payout odds (log change 0.493 [0.437, 0.549]). The improvement to the score of the actual reward there was 1.17 [−3.57, 5.91] thousandths. Over all 244,700 eligible steps together, the measured advantage of keeping the one row was only 0.097 [−0.029, 0.221] thousandths. A reliable influence can be tightly localized and have a small average utility.

The CPU score on the intact replay correlates at 0.99988 with the archived GPU score. The mean signed difference is 0.000015 nats. Before the intervention, maximum change in the paired scores was zero. [Design](EVENT.md) · [Code](event_probe.py) · [Numbers](event_effect.json)

## What varies between worlds

Independently of this event, compare two foreign pasts, one from a world with the same fatigue period as the recipient and one with another value. There are 26 disjoint groups of four, 104 of the 144 worlds, matching the player's random action rate. Each donor appears in both roles. In 12,954 steps of a life's first sleep the matched donor saves **22.6 [4.9, 45.9] thousandths of a nat**. Nineteen of 26 groups favor the match. On late awake steps it saves 0.04 [−0.12, 0.23]. On all late steps it saves 1.70 [0.37, 3.79].

This is consistent with useful evidence about a world's regularities as well as a particular waking. The parameter changes the clock when awake. The sleeping recovery threshold is fixed. Player behavior, weariness on arrival, how long earlier nights lasted, and what else happened in a donor can all mediate the result. I would avoid saying Saccade has identified the numerical law. The per-value and number-of-nights splits have wide intervals and use the same worlds. [Pairing](event_probe.py) · [Crossover scores](event_effect.json)

## Does this account for the whole improvement?

No. On the native 181,224 late transitions at 5,000 updates, the earlier predictor loses 0.17393 nats per step, the pilot 0.17094. The pilot advantage, 0.00299 [0.00184, 0.00415], is already present on first-block forecasts where the pilot has not read a single old row (0.00570 [0.00234, 0.00928]). The advantage over the earlier predictor on late **awake** steps is 0.00398 [0.00294, 0.00501]. On late sleeping steps the pilot is slightly worse, by 0.00110 [−0.00225, 0.00439], unresolved.

The marginal dependence on the right memory goes the other way. Exchanging the pilot's past costs 0.00943 nats during sleep, 0.00020 awake. Sleep accounts for 35,289 of 181,224 steps and about **92% of the pooled exchange cost**. Exchange cost rises from 0.00038 to 0.00200 between ages, a paired increase of 0.00162 [0.00077, 0.00264]. Continued training and the new fields both change during that interval.

In the matched CPU check, foreign history costs 0.00199 nats at 5,000 for the pilot and 0.00005 for AP1.5, a difference of 0.00194 [0.00095, 0.00312]. Access to earlier lives costs 0.00254 versus 0.00031 when removed. Both comparisons match age. Earlier specific results in December concerned different checkpoints, often with frozen encoders and supervised auxiliary fits. They should not be compared as if each were the same test.

[Both ages](COMPARISON.md#the-belief-and-next-reward-in-craftax) · [Same-value controls](MATCHED_EVENT.md) · [Specific damage check](HARM.md)
