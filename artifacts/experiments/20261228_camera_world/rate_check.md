# A lagged estimate has a latency

The simple [likelihood fit](CALIBRATION.md) reads the movement losses provided by AP1. They become available after the training chunk. In the first half of training that is 64 frames. In the second half AP1 performs one long teacher and learner call, with a 64-step memory refresh, on 256 frames. The movement scores of the first 64 are not yet available during that eye pass. Assuming they are would put future computation into an earlier question.

Check latency *before* promoting the proposal. Hold the weights, all random draws and existing 64-step replay constant. Publish the cue only after four completed segments. Use their mean as the input for the next four. A new world never borrows a previous summary. This produces the 256-step delay while excluding the three transition scores at 64-step boundaries in the physical trainer. It isolates delay and is not a full replay of the optimizer change. Also test abrupt changes in impairment with the original cadence. Retain the primary score against counting on the same cohort. A 5 point or larger price on the accurate path would argue against a fixed, long delay. Inspect near the first publication and switches. Reopening the scorer each time an observation arrives is a change to the algorithm and price, not an invisible speedup.

In a live agent a movement error becomes available more frequently if the full world is already being run for every frame. It would be misleading to assume live acting has the same movement score as the training-time noised pass. Use the true **context** hidden states of past observations in a separate monitor with the same policy and world before considering that route.

## The delay test

On 24 walks the confidence estimate with delayed publication still helped under drift, +3.63 points [2.24, 5.10] versus integrating movements. The difference from the ordinary 64-step publication was −0.24 [−1.25, +0.79]. With accurate movement it gave up **5.95 points** [3.65, 8.73] versus counting and 3.79 [1.04, 6.80] versus the shorter publication interval. The former crosses the five-point point-estimate warning. Two clean trajectories had an excursion above a metre. Picture loss was almost unchanged.

This is the individual scale intervention on the original world, without later movement weighting or signed adjustment. It leaves the position, uncertainty, ordinary read and map revisions running for each 64 steps. What is delayed is access to information from prior errors. The [comparison](pilotlong_paired.json) keeps the same film, model, sensor and randomness. Its [mechanism](latency.py) operates on single episodes in each lane, with no change of world inside the sixteen replayed chunks. It is not a multi-episode trainer. This result gives an additional reason for leaving the controller of the extra scale in shadow in the 256-step training pass.

## Change the sensor without a label

On the other 72 mazes I halved the original impairment by averaging each recorded displacement with the original erroneous one. On a separate replay I supplied precise readings through 249, strong drift at 250–499, accurate readings at 500–749 and drift again from 750. The estimator is never told which setting applies. Every scored transition is unchanged between the uncorrected and corrected trials, except for the model's treatment of its movement and old evidence.

| Movement instrument | Count | Same camera with calibrated uncertainty | Change in points | Position error |
|---|---:|---:|---:|---:|
| [Half the original impairment](pilotcueMid72_held.json) | 29.58% | 33.18% | +3.61 [2.56, 4.64] | 0.981 → 0.758 m |
| [Switch quality three times](pilotcueCh72_held.json) | 29.84% | 31.58% | +1.74 [0.45, 3.07] | 1.165 → 0.788 m |

At the change to drift the median uncertainty multiplier was 0.016. Six observations later the first partial packet barely raised it, to 0.023. After 70 steps it was 1.179. When reliable movement returned it fell from 1.186 to 0.576 after 12 steps and 0.017 after 76. At the last change to drift it rose from 0.017 to 1.134 after 82 steps. The [time course](switching.json) shows it can infer changes from errors. It also shows that recognizing a new error scale does not immediately put the already displaced map back. The multiplier reflects relative confidence. Its numerical value is not a measured drift distance. This test applies the earlier scalar only, so it cannot establish switch robustness for the combined signed response.
