# How much contradictory advice did the motor experience?

The distinction between **all labels one can compute**, **observations the motor watches**, and **the same trajectory actually watched with a different instruction** matters here. Only the last is a direct contrast on identical sensory history. Even then, uniform eye draws, other history, policy weights and timing can differ. A policy can in principle learn useful regularities without direct repeats.

I reconstructed the order of the 16 training streams and the redrawn goals from the training generators. The slot and step chronology reproduces the fixation tape through both permutations. The number of valid lessons matches every logged aggregate I checked and the 2,557,056 total exactly. The motor watches 8 streams. The 5.12M training frames contain 2.56M watched observations including reset/terminal frames, across 2,560 episode visits to 1,969 unique recorded mazes. This is different from 12,958,116 valid possible original training labels across all possible goals.

| Actual large-maze exposure | Count |
|---|---:|
| Valid imitation decisions | 1,271,239 |
| Both visits to the same recorded moment have valid labels | 277,722 |
| Different goals on these two visits | 213,381 |
| Different desired commands | 86,444 |
| Different commands and both objects already noticed | 43,546 |
| Same, with both completely out of view for 65 steps | 18,575 |
| Same, with identical past reward sequences through the decision | **1,785 from 27 mazes** |

The last count is highly restrictive. It includes adjacent, correlated decisions and does not require the entire instruction history to be identical. With just the preceding 64 rewards matched, there are 13,905. If the implicit goal histories are counted as two separate demonstrations, each qualifying pair involves two rows. The count is in **pairs**. The fraction of commands requiring recall remains unknown. All actual contrasting visits are in the second half of this pilot. The first 2,500 updates visit each of their trajectories at most once. For the three-goal mazes, there are 1,285,817 valid decisions, 68,680 with incompatible labels on a second exposure, 8,405 of those with both goals absent for at least 65 steps, and 696 on 41 mazes with the same reward history.

Goal redrawing was a principled response to a genuine shortcut, and it has a cost. On exactly the large-maze walks watched by the motor, the original requests would have produced 8,407 successful contacts. The new requests produce 2,486. Among valid decisions about previously noticed targets now below the teacher’s visibility threshold, 93,080 of 699,591 (13.30%) follow an actual success with that object. The recorded instruction stream would give 412,207 of 760,264 (54.22%). Those denominators change with the instruction. On small mazes the corresponding contact counts are 8,545 and 14,372.

This matters because a current instruction matching an old instruction can only point at a location reliably if that earlier request ended near the target. It does not automatically associate the instruction color with a particular small patch. Recovering the position before *any* success requires learning the connection or obtaining it from perception. The earlier representational experiment allowed such a cue, and the first trained motor started with one. In the new pilot that relation must emerge during imitation.

**My interpretation.** Keep the intervention on goals. The existing teacher can supply a second feasible action for the same history, and recorded trajectories can be replayed with both legal assignments. Preserve examples in which contact actually pays, and record the share of matched decisions and rare outcomes before comparing recipes. No simulator supervision is needed for the memory address, target location or internal question.

[Chronology](schedule.py) · [Exposure](exposure.json) · [Contrasting visits](contrast_support.py) · [Counts](contrast_support.json)

## What another fifth of training would actually test

I projected the schedule without training. I reproduced the maze agent’s 5,000-update ordering from the seed and verified both NumPy generator states, the queue of 640 remaining visits in the second permutation, all 16 active games, their current episode index 681 and all current goal and reward arrays against the closed checkpoint. The first 5,000 counts reproduce exactly. The following uses the unchanged 64-step schedule and currently watched half of the streams, with 1,024 frames per update. The switch to longer chunks would occur later.

| Large mazes only | Observed updates 1–5,000 | Projected 5,001–10,000 |
|---|---:|---:|
| Valid motor decisions | 1,271,239 | 1,315,314 |
| Successful contacts | 2,486 | 2,472 |
| Different desired command on a repeat | 86,444 | 350,860 |
| Same walk, different commands, both known and hidden for 65 steps | 18,575 | 84,864 |
| Same, with identical earlier rewards | **1,785 in 27 mazes** | **9,118 in 132 mazes** |
| A legal opposing request could be created on this recorded step | 198,305 | 203,877 |
| Same, with neither target previously rewarded on that history | 142,529 | 154,233 |

For a repeat I counted each later valid decision at most once, even if several earlier visits had a different command. The eligibility calculation for deliberate pairs asks if a second target, seen earlier and completely absent for 65 steps, could have been assigned at the last legitimate instruction boundary without yielding any intervening reward. I required a different valid command, using the teacher's stored advice. This follows the pilot's contact rule. It is an opportunity count. A batch of such decisions still costs two forward histories for each pair, and adjacent choices are correlated. Actual duplicate visits have the same recorded path, with possibly different fixations and weights.

**Implication.** A plain continuation is a valuable control, since the pilot is only now revisiting much of what it saw. The strict contrast opportunities rise 5.1-fold and the number of successes on its watched paths barely changes. An improvement under this schedule would be consistent with learning from more naturally contrasting requests as well as with more optimization. A failure would not identify initialization as the cause. One could deliberately expose much more relevant evidence from the existing labels without adding a retrieval loss. The execution and scoring cost of paired histories is still unmeasured.

[Forecasting code](future_support.py) · [Projected counts](future_counts.json) · [Saved clock check](schedule_identity.py) · [Verification](verified_schedule.json)
