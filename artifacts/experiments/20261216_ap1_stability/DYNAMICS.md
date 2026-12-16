# What disappears in AP1 world 1?

The first deficit is present at one step with a real history and sensed movement. It compounds during rollout. Camera drift and inability to recognize a prior animal cannot be the entire explanation.

## One-step localization

Use the 30,000 saved S1 draws. Require exactly one instance of that type in the preceding ground truth and the same unique location in the checkpoint-bound reader's output on that preceding real frame. Subtract the observed camera shift. Require the projected location to be at least one cell from the edge so every one-step successor is in view. A hit means at least one same-class detection there or in its four axial neighbours. Both after-images are decoded with the **same** reader. The player cell is excluded. Multiple queries in a game form one bootstrap unit.

| Type | Previous opportunities | Real after | Dream after | Difference, points (95%) | Dream with stationary camera |
|---|---:|---:|---:|---:|---:|
| Zombie | 4,928 | 97.0% | 88.8% | −8.2 [−9.3, −7.3] | 88.7% |
| Cow | 4,610 | 96.6% | 86.2% | −10.4 [−11.5, −9.4] | 84.9% |
| Skeleton | 1,892 | 95.3% | 73.0% | −22.4 [−24.3, −20.4] | 72.4% |
| Arrow | 1,774 | 77.7% | 20.9% | −56.8 [−59.9, −53.7] | 19.8% |

Darkness amplifies the deficit. Day/night hit rates are 93.6/82.3% for zombies and 81.0/60.1% for skeletons. In 1,425 opportunities where a real arrow reached a neighbouring cell, real-frame redetection in the neighbourhood was 96.7%, generated 24.6%. The gap persists using summed probabilities on all 1,774 arrow opportunities (0.780 vs 0.230 expected local detections). On the independent 192-start real sequences the reader's precision and recall both exceed 91% for every class. A generated observation is not labelled ground truth. A different register of the world could still encode an object's presence.

The surviving instance might be a replacement. This test cannot assign identity or infer the survival of an off-screen creature. Conversely an absent entity might have been killed, hit the player, or taken a different stochastic path. The matched comparison to real transitions controls the average cost of those events.

### Which inputs matter?

On the same criteria in the 4,096 S1 interventions, replace just the current store read by its prior or suppress just the current S4D read. All earlier history is retained. Percentages are local redetection.

| Type | Cases | Intact | Prior place reads | Zero current S4D read |
|---|---:|---:|---:|---:|
| Zombie | 693 | 90.0% | 89.9% | 66.2% |
| Cow | 640 | 86.9% | 87.2% | 40.3% |
| Skeleton | 231 | 69.7% | 69.3% | 42.4% |
| Arrow | 235 | 22.6% | 24.7% | 3.0% |

This is a functional dissociation from the earlier place memory result on old terrain. The record is an important recent source of evidence about dynamic entities. Disabling it creates an out-of-distribution state, so that intervention alone cannot establish a flaw in S4D. Removing the place read has little effect here. It does not establish that memory was irrelevant during training.

[Matched readout](matched.json) · [Current-path ablations](observed.json) · [Class counts](one_step.json) · [Independent reader controls](reader.json)

## Accumulation across fifteen steps

The original 192 real histories, 96 prior observations each. Run the same 15 commands and compare with 64 independent simulator replays from each initial state. Values below are mean detections per frame at steps 9–15. Model and simulator branches are scored through their respective terminal steps. The recorded replay column decodes real observations at the same indices as the sampled arm. Engine counts use actual entity slots. Minor differences in live samples, simultaneous occupancy and detection sensitivity are why the two reference columns differ.

| Type | Engine | Recorded, same reader | Sampled movement | Real displacement supplied | Sampled, prior reads |
|---|---:|---:|---:|---:|---:|
| Zombie | .505 | .432 | .227 | .215 | .241 |
| Cow | .639 | .540 | .329 | .314 | .344 |
| Skeleton | .237 | .206 | .066 | .073 | .088 |
| Arrow | .122 | .112 | .048 | .038 | .046 |

Zombie arrivals also suffer. Among trajectories starting with no visible zombie, steps 9–15 average .057 dream detections vs .300 in the simulator. In games with zombies visible initially the corresponding numbers are .715 vs 1.094. Earlier creature evidence helps, but both maintaining and introducing dynamic content are problems. Under the sampled approach the zombie gap is already .306 vs .384 at steps 2–4 and .261 vs .421 over 5–8. The exact density in generated features remains reader-dependent.

[Horizon and controls](dynamics.json)

## Which movement errors actually involve these losses?

The previous [integration study](../20261216_ap1_integration/RESULTS.md) found 86 first departures from the recorded movement path, 85 while live. I kept only simulator draws still alive with **the same preceding displacements**. Their observations and earlier rewards can differ. A departure is called unsupported if none of the remaining draws produced it. That does not rule out rare events.

Among 85 live first departures the preceding destination had a creature in reality but no decoded occupant in the dream on 22, and the reverse on nine. Only one of these 31 occurred among the 39 unsupported departures. Many creature-related differences represent genuinely possible futures, even though the average creature population is too small.

On those 39 departures, two included sleep. The other 37 were awake and unoccupied in the recorded and decoded scenes. I used the engine's ground permeability solely for scoring.

- On 14, decoded terrain disagreed with actual passability. Eleven of these were outside the observed 96-frame prefix. The mean probability the motion prior assigned to the actual outcome was .016. Swapping just the preceding destination with the real latent raised it to .923, and corrected 13 of 14 modal decisions.
- On the remaining 23 the decoded ground agreed with passability. Twelve had the right majority outcome but a draw from the minority, and 11 had the wrong majority. A ground-only explanation fails here. The same isolated substitution corrected just one of the 11 modal decisions.
- On 1,043 directional opportunities with at least 32 eligible simulator futures, virtually taking the mode increased expected overlap with a random simulator draw from 92.1% to 93.2%. Mean squared probability error against that empirical fraction rose from .0435 to .0482 and log loss rose from .459 to .922. Temperature 1.5 improved log loss to .349 but reduced overlap to 90.9%. These are fixed input comparisons. The empirical distribution is conditional on common displacements, while the motion predictor also sees a particular imagined view. No new temperature was selected.

[Destination occupancy](collisions.json) · [Unsupported case table](unmatched.json) · [Conditional movement sampler](sampling.json)

## Does better sampling fix these losses?

I selected 160 interior opportunities per type, visible through the checkpoint reader in the real preceding frame, plus 160 ordinary controls. These samples use a shorter 32-view history with the recorded S1 looks and two common draws per arm. The denoiser sees the sensed position. Real-frame local redetection on the balanced panel was 90.94%. Counts are intentionally balanced across the four types and should not be compared with population prevalence.

| Intervention | Nearby detection | Exact cell given real move | Stable ground |
|---|---:|---:|---:|
| Four passes, trained context | 67.58% | 25.21% | 97.65% |
| Two passes | 66.88% | 26.05% | 97.70% |
| Eight passes | 69.14% | 25.49% | 97.51% |
| Bypass current place injection | 67.34% | 25.35% | 97.50% |
| Suppress latest record | 38.28% | 6.58% | 97.56% |
| Clean last context view | 67.73% | 25.21% | 97.80% |
| Clean all eight context inputs | 67.66% | 25.49% | 97.88% |
| Halve context corruption | 67.66% | 25.35% | 97.82% |

The physical-only path matched the full sampler exactly for the first shared batch at two, four and eight steps. Cleaning changes temporal keys and values while leaving the conditioning code fixed, an inference stress test. All earlier place writes use the normal context pass. At eight steps the gain of 1.56 points [0.79, 2.37] is real on this panel, but only about 7% of the gap, and exact placement when the original moved gained 0.28 points [−0.57, 1.23]. That exact-cell target contains genuine randomness. Detections when the actual entity had vanished also rose, 10.7% to 13.1%. These data favor keeping four passes. No tested change repaired dynamic fidelity.

[All metrics, split by species](sampler.json) · [Sampler study](sweep.py)

The next diagnostic I would prioritize is a learned readout of the distribution of reachable occupancy from pre-sampling features and from successive denoising passes, matched to the simulator's stochastic futures. That would separate inaccessible content at the input, information lost during generation and an unreliable final measurement. The present tests show when the discrepancy appears and what changes do not fix it. They do not identify the training change needed to remedy it.
