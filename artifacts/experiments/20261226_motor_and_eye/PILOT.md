# What the 5,000-update maze motor actually changes after looking

At a natural change of instruction the pilot often changes its command after the look. Almost all those changes survive a reduction in the detail of that look. This is a comparison at the existing weights. The earlier and later hidden streams are coupled by the action loss, so taking the provisional logits alone also changes the classifier.

## Method

120 independent large probe mazes, each with 1,000 actions and redrawn goals under the recorded rule. Only 226 steps after the initial one received a new instruction. At 107 of these the teacher had previously noticed both the real and a legally possible alternate target, and its commands differed. They cover 73 mazes. Precisely one of those 107 had a visible target at the teacher's 25-pixel threshold. In 103, neither target occupied even one pixel. The controller can still need information about a junction or a nearby obstacle. [Census](opportunities.json)

I froze the physical state and all previous observations, actions, rewards, memory and fixations. For each site and each request I computed all 49 actual sharp looks and their 49 same-address degraded controls, redoing the new belief, the nine fine entries at every depth and the motor. The coarse counterpart downsamples each 7 × 7 cell to 3 × 3 and upsamples it again. The GPU and CPU replays use different random generators. Within the CPU experiment all branches use the same candidate offers and noise. The largest error reproducing a factual action logit through this decomposition was 0.000700. All original provisional logits were recovered exactly.

To test cases otherwise too rare I took two extra panels, one with at least one target visible, the other with both absent at the teacher threshold for 65 observations. Both keep the factual task as one of the two alternatives. The alternative changes the current request off schedule and should be treated as a stress case. Three of the 115 visible cases showed both targets at once. Of the 110 hidden cases, 87 also pass a strict check for zero pixels of either object. All 332 preselected observations are included, 65,072 trials of instruction, crop and resolution. The two cross-combinations of motor states are further readout interventions.

## Measured effects

| Mean over both instructions and uniform locations | Natural new goal | Visible stress | Strict hidden stress |
|---|---:|---:|---:|
| Final command differs from provisional | 34.75% | 19.23% | 23.27% |
| Final command changes when the sharp crop loses resolution | 0.24% | 0.19% | 0.21% |
| Sharp over degraded, correct-command log probability | −0.00009 | −0.00008 | −0.00006 |
| Policy switches its command with the request, before → after | 4.67 → 10.03% | 5.22 → 13.81% | 8.05 → 12.39% |
| Final command correct under **both** requests | 2.65% | 4.93% | 2.42% |
| Correct request over opposite request, nats | +0.0818 | +0.1498 | +0.0292 |
| Share via changing the first motor state, nats | +0.0159 | −0.0063 | +0.0007 |
| Share via changing the second motor state, nats | +0.0659 | +0.1561 | +0.0284 |

The two contributions average the two possible orders of interchanging the states. An instruction change affects both the motor's own display input and, after the observation, the corresponding belief. At natural changes the first state contributes +0.0159 [0.0074, 0.0248] and the second +0.0659 [0.0229, 0.1088]. This is useful evidence of task dependence in both states. It says nothing about what would happen if the motor learned with just one. Comparing correct to interchanged assignments by hard commands yields only +2.11 points [−2.16, +6.22]. Changing the selected command frequently and making useful changes are different criteria.

For natural switches, final over provisional gains +0.0230 nats [−0.0165, +0.0619], with 41.9% accuracy against 42.5%. The shadow eye's distribution over crops gains −0.00013 nats [−0.00312, +0.00250] over a uniform look. Fixed-location sharpness gains −0.00009 [−0.00021, +0.00002]. These measurements do not exclude a benefit for later retrieval, rare hazards, a stronger motor, other sensory regimes or a joint learner.

## The apparent value of a motor message can be misleading

An oracle with the teacher command can gain 0.05027 nats over a random location. If one location must suit both instructions while both utility curves are still known, the gain is 0.03428. Thus the informed oracle buys 0.01599 [0.01326, 0.01930] nats extra. Under hard action accuracy the extra is just 0.47 percentage points [0.00, 1.52]. An oracle can exploit accidental logit biases simply by picking from 49 options. These are hindsight opportunities, distinct from what is learnable before the crop.

In the [transfer check](location.json), selecting from the degraded crop and scoring the corresponding true one recovered 0.05009 nats. Using a network prediction averaged over *both* goals, still with the correct label to maximize, recovered 0.04836. Selecting the same teacher command under the *opposite* instruction recovered 0.03966. Across the common action coordinates, the location effects on centered logits have correlation 0.864 [0.833, 0.892] between goals and 0.997 [0.997, 0.998] between resolutions. The negative correlation between the two different **correct commands** is therefore a poor argument for a plan-dependent visual search on its own.

Maximizing confidence in the motor's own provisional command gains −0.0050 [−0.0153, +0.0044] nats on the actual demonstration. In the visible stress test it loses 0.0292 [0.0146, 0.0448]. The eye has to seek evidence that can change a mistaken decision, too. Do not teach it merely to confirm the first guess.

[Protocol](EYE.md) · [Raw paired summary](eye.json) · [Selection controls](transfer_location.py) · [Additional path tests](ROUTES.md)

## Which new signal earns the correction?

A further intervention re-ran the post-look calculation with its learned history intact. I either gave or withheld the updated belief and, independently, gave or withheld direct attention to the current nine fine entries. The no-input comparison still receives the present coarse world keys and the explicit task. The two-path attribution averages both orders of restoring these inputs. The 8,192 GPU samples at a site are common to all its variants. The factual chosen command from this decomposition matched the batched GPU command on 331 of 332 sites. It is a second numerical replay, separate from the CPU cohort above.

| Correct-command log probability, natural changes | Nats, 95% interval by maze |
|---|---:|
| New inputs over neither new input | +0.0818 [0.0444, 0.1211] |
| Attributed to the updated belief | **+0.0800 [0.0455, 0.1168]** |
| Attributed to direct fine entries | +0.0019 [−0.0038, 0.0078] |
| Apply the learned correction to the early state itself | −0.0351 [−0.0787, +0.0074] |
| Replace that state with a fresh computation using the other history, before either new input | −0.0154 [−0.0380, +0.0020] |
| Total final over provisional | +0.0313 [−0.0065, +0.0688] |

Most of the useful new input here travels through the corrected belief. It carries the current coarse image, selected crop, motion, incoming reward and request. Substituting the belief for the other goal while preserving the actual explicit cue costs +0.0113 nats [−0.0033, 0.0259] in this stratum. On the visible stress it costs +0.1863 [0.1354, 0.2448], and direct fine attention contributes +0.0063 [0.0017, 0.0112]. The direct input is conditionally useful. The two negative terms are artificial interventions on a jointly fitted readout. One cannot claim a new policy would gain their sum by omitting those parts.

With address and content artificially dissociated, changing the address at fixed crop flipped 3.31% of natural-switch decisions. Changing crop at fixed address flipped 2.69%. Changing both together to another real look flipped 2.71%. The address is an input in its own right, even though these inconsistent combinations could never arise in normal play. These percentages overlap and should not be added. Feeding all of the desired command back to gaze can therefore favor a choice through position effects alone. I would separately test whether the agent still gains when only the address is supplied, as well as the future benefit of what it actually saw, before interpreting an imitation gain as useful vision.

[Controls](ROUTES.md) · [Program](surgery.py) · [Summary](pathways.json)

## Is the requested thing in the provisional state?

On the primary 107 natural changes I fitted continuous color and command probes using only one factual request per TRAIN scene. Regularization was selected using grouped cross-validation on those training mazes. At each held-out scene I scored the closer of the two possible colors, first from each state individually. Then I asked whether, given **both** states, the change in the decoded color pointed toward the change in the real request.

| Provisional input | One state | Direction given both alternatives |
|---|---:|---:|
| Prior belief | 50.0% | 50.0% |
| Provisional action probabilities | 50.0% | 48.6% |
| First motor token | 60.3% [56.6, 64.2] | 99.1% |
| Average of eight tokens | 51.9% [50.4, 54.0] | 98.1% |
| All eight, concatenated | **71.5% [67.1, 75.9]** | 100% |
| Supplied request | 100% | 100% |

Both states are unavailable to a real agent. Their difference subtracts much of the current context. The observation does establish that the code changes systematically with the cue. The full-state readout has more coefficients than the first-token one. Its paired teacher-command accuracy was zero in this test. Information about the requested color is not sufficient to recover the two required commands. [Protocol](BOTTLENECK.md) · [Scores](decoded.json)
