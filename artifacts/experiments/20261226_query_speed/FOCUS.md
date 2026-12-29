# Depth, blending and retrieving more than one memory

**Keep the four learned reads and the option to blend.** The strongest evidence for depth is in the denoiser. Mamba's strongest evidence is that a broad cue can narrow sharply when the situation calls for it. The motor uses earlier answers to change later questions, with much weaker evidence that doing so improves the chosen command. These are three different findings.

The original [pilot plan](../20261225_grown_together/PLAN.md) left depth and focus open. [Claude's follow-up](../20261225_grown_together/anatomy.py) ran after the two pilots, on their 5,000-update checkpoints. At that time the teachers had been corrected. I recovered the six completed files, aligned the labels, recomputed the effects from paired samples and added tests. Results here refer only to these frozen weights. They do not anticipate the continuation. Intervals are 95% percentile intervals over complete worlds, and describe these training seeds. Subgroup and head comparisons are exploratory except where a separate check was fixed before measurement.

## What it means to chain

```text
ordinary        hidden state → request → recalled evidence → changed state → next request
cut             same network run with empty answers generates a tape of requests
                real evidence is then returned to the real consumer at every depth
                the next request comes from the tape
remove a round  only one set of answers is withheld, later requests can adapt
```

For the denoiser each request includes the desired field contents, relative weights, sharpness, recency, empty logit and viewpoint coefficients. Four rounds × four heads ask about a given spot. In the pilot the heads share some contents but have different field weights, clocks and view preferences. The four depths use different stored values. No change to the emitted question at the first round is possible in the cut test. Later requests include information from the earlier injections, subsequent attention and nonlinear processing. A successful cut test establishes the usefulness of this feedback under the intervention. It cannot identify a particular reasoning chain. The target's context is also recomputed. A geometric search for a spot might improve its estimate of that *same* spot in later rounds.

### Recount of Claude's intervention

| Target panel | Cells | Worlds | Added squared picture error when cut |
|---|---:|---:|---:|
| Craftax, hidden in this life | 1,846 | 48 | +113.2% [68.8, 166.7] |
| Craftax, revised | 479 | 48 | +25.8% [7.5, 60.4] |
| Craftax, earlier life | 2,121 | 37 | +3.5% [−0.8, 9.7] |
| Maze, long absence, similar direction | 1,967 | 48 | +11.7% [6.7, 17.3] |
| Maze, long absence, different direction | 1,276 | 48 | +8.0% [3.4, 14.6] |

These are deliberately return-heavy frames. Each draw starts from a real history. Eight levels are averaged. The trained decoder also receives the true current lighting code. The numbers do not establish autonomous rollout quality. [Craftax outputs](ablate_craftax.json) · [Maze outputs](ablate_maze.json) · [Recount](records.py)

The motor issues eight tokens × four questions × four rounds on both sides of the glimpse. One question's answer can change later questions, as in the earlier [causal replay](../20261226_memory_review/REENTRY.md). The cut operates on the requests while leaving each original motor block in the path. It can change which command wins without changing *how often* the command is right.

| Where the teacher needs old memory | Choices | Fraction switching on cut | Accuracy cost, points | Teacher loss cost, nats |
|---|---:|---:|---:|---:|
| Awake Craftax | 744 | 6.05% [3.69, 8.42] | −0.54 [−1.64, 0.55] | +0.0177 [0.0069, 0.0292] |
| Maze | 9,591 | 6.36% [5.70, 7.03] | −0.07 [−0.63, 0.46] | +0.0008 [−0.0060, 0.0065] |

The criterion uses the original teacher's change of command after forgetting evidence older than 64 steps. It is a measure of the teacher's dependence. In Craftax the extra log loss is evidence of learning a better distribution with feedback, even though the most probable action is no more often right. The follow-up covers half the Craftax worlds of the original motor exam.

In the maze, withholding the third set of answers alone costs 3.39 [1.75, 5.09] points across the 9,591. On the stricter subset whose target was last visible at least 65 steps before and had paid before, it costs **13.85 [6.30, 24.08] points** on 953 choices in ten mazes. It costs 3.35 points on 5,946 corresponding never-paid choices. The comparisons cited as “12.6 of 14” with a different visibility threshold and a foreign world are separate interventions. Costs are not additive shares. Such comparisons do not establish that a motor with only the third round could be trained just as well.

## The cost of turning a blend into one answer

In [anatomy.py](../20261225_grown_together/anatomy.py) the numeric value 50 is a temperature multiplier. It is finite, and in the visual case the stored quality term stays fixed. At 50×, the first Mamba head's largest probability is still below 90% on 15.0% of late steps. A hard selection that includes the empty option requires an actual argmax. Also, the reported number of blended items is exp(entropy) conditional on answering. It describes the spread of weights. A winner count still counts the best nonempty candidate when abstention beats it. Neither of those counts is a count of distinct useful facts.

### Mamba

I kept the trained cue, the recorded fields and the observations fixed. I replaced weights after scoring and reran the three upper mixers. Mamba asks four questions once per moment, before mixer 4. It has no second within-step query. Its lower-layer requests cannot receive feedback from the answer under a fixed input trajectory, though subsequent records or actual behavior can change. [How the previous pulse test worked](../20261226_memory_review/REENTRY.md)

| Intervention | Late steps, 90,612 | First waking award, 336 | Repeat waking with record available, 595 |
|---|---:|---:|---:|
| One winner per head, including null | +0.00032 [−0.00032, 0.00090] | **+0.2645 [0.1792, 0.3517]** | +0.0038 [−0.0039, 0.0104] |
| Keep best 8 per head | −0.00008 | +0.1014 [0.0717, 0.1330] | −0.0004 |
| Keep best 64 per head | −0.00004 | +0.0141 [0.0090, 0.0193] | +0.0003 |
| Give all heads one common blend | +0.00060 [0.00015, 0.00114] | −0.0772 [−0.1064, −0.0468] | +0.0067 [0.0004, 0.0134] |

Numbers are extra negative log likelihood of the actual next reward in nats. The first and last columns of events involve different subsets. The first awakening means earning the game's waking achievement after at least one complete block. Simultaneous events can change the net reward. The top-k and pooled variants preserve the original probability of abstaining. Choosing per-head top-k here still scores everything, so the diagnostic itself is not a speedup. This CPU replay uses 72 complete worlds and regenerates the observations with the same fixation tape as the original judge. The native GPU's 50× effect on the first-event subset is +0.2697 [0.1746, 0.3721] nats. [Responses and checks](belief.json) · [Code](focus_belief.py)

Head 1 is very broad in ordinary late waking play (about 714 effective records). At repeated awakenings it uses about nine effective records and its top choice is the specific earlier waking of that same life on 396 of 595 occasions. Hardening that head could also make a false match more damaging. On 110 of the 336 *first* awards its highest-ranked row was a paid awakening in another life. The loss from hardening all heads throughout these histories concentrated in those cases. [Exploratory split](waking.json)

### Check on the other 72 worlds

I fixed a separate [test](FIRST.md) before applying any of the hard choices to these worlds. There were 323 eligible first events in 64 worlds. On 84 of them in 32 worlds, head 1's strongest answer was a paid wake from an earlier life. Only the query at the decision was intervened on, once per life. All earlier predictions in the current life are unchanged. The score is for the actual next reward. All measurements are from the held observation stream, with external labels used only for selecting and scoring.

| At those 84 events | Added loss, nats |
|---|---:|
| Head 1 alone takes its winner | **+0.287 [0.224, 0.354]** |
| Other three alone take their winners | +0.016 [−0.009, 0.041] |
| All four take their winners | +0.301 [0.240, 0.364] |
| Remove that one highest-ranked record from head 1 and renormalize | **−0.111 [−0.155, −0.079]** |
| Remove its two neighbors on either side, keeping the record itself | −0.0001 [−0.0004, 0.0000] |

Forcing the match lowered the odds of +1 against zero reward by about 35% (log odds −0.423 [−0.517, −0.336]). The error increase remains on the 54 cases with an actual +1. The first head's intervention costs +0.050 [0.023, 0.078] nats across all 323 first events. On first events with a prior award but without such a winner the effect runs in the other direction. This is evidence that reading one convincing but misplaced memory can interfere with a useful world-level belief. It gives no license to erase earlier lives. Their clocks and world properties have demonstrated value. A boundary or elapsed-time signal should be judged against both roles if the representation is revisited.

The first attempt to localize this used a different chunk size in the CPU reference, and at world 65 its unchanged arm exceeded my 0.002 log-loss check. I discarded that partial comparison and repeated **every** case using each block's real incoming states and the original block length. I also cancelled two opposite terms before adding the diagonal in the CPU recurrence, as in the [earlier precision check](../20261226_memory_review/timing_precise.py). On this replay the factual post-action state had to agree bit-for-bit with the captured state and the maximum unchanged loss discrepancy was zero. These are distinct worlds from the first focus check, within a previously studied DEV split. [Check](first.py) · [Raw aggregate](first_effect.json)


## What the motor does with several answers at once

I drew two additional replays per maze with the same 8,192 offers within each comparison. These 5,376 usable decisions are the last 56 steps in each of 96 windows in the 48 large mazes. The CPU and GPU draw generators differ. The CPU reference agrees with 94.4% of the archived factual commands overall, and 94.0% where the teacher needed an old memory. The comparisons below are paired **within** the CPU replay. No training is involved. [Test](FOCUS_PLAN.md) · [Implementation](focus_motor.py) · [All subgroup scores](policy.json)

| Intervention, 2,427 decisions requiring old evidence | Commands that changed | Lost agreement with teacher, points | Extra teacher loss, nats |
|---|---:|---:|---:|
| Exact winner per question | 15.8% | +0.33 [−1.15, 1.86] | +0.023 [0.013, 0.035] |
| Top eight, retaining probability of answering | 10.8% | +0.37 [−0.80, 1.54] | +0.014 [0.006, 0.023] |
| Same blend for all heads in a token | 16.1% | +3.09 [0.51, 5.80] | +0.017 [−0.015, 0.050] |
| Same blend for all questions at this depth | 21.8% | **+5.32 [2.07, 8.62]** | +0.049 [0.009, 0.088] |
| Keep only the third round | 21.0% | **+5.15 [2.84, 7.44]** | +0.062 [0.025, 0.096] |
| Withhold only the third round | 17.1% | +4.00 [0.97, 7.04] | +0.045 [0.005, 0.085] |
| Withhold all rounds | 31.9% | +8.90 [4.67, 12.96] | +0.129 [0.065, 0.188] |

The pooled answer uses the sum of the heads' nonempty attention weights, renormalized. Each question keeps its own probability of abstention. The before-glimpse and after-glimpse streams remain separate. On 358 old-memory decisions for previously paid goals (eight mazes), replacing all 32 heads at a round by that common blend costs 21.2 [10.4, 33.7] points. This is a reliance test. A reader trained from the outset with a single shared blend might adapt differently. Conversely, keeping only each head's strongest item loses relatively little average accuracy here, while degrading the probabilities assigned to the teacher's commands. No one intervention provides a count of the useful memories.

Across the post-glimpse 128 questions a decision had on average 83.5 different best patches in this maze subset. Duplicate sample indices made essentially no difference to that count. Requiring the winning patch to beat the empty choice leaves 73.8. Requiring it to receive at least 10% of total probability as well leaves 27.9 patches from 22.0 distinct times. The last threshold is illustrative. Across the 2,427 old-memory decisions alone the corresponding figures were 82.9, 73.7, and 28.3 from 22.2 times. The 69 figure in the earlier discussion refers to Craftax.

## Independent GPU tests on the denoiser

I repeated the full intervention on the 5,000-update parents. Every selected cell, frame and game matched the earlier panel. For the unmodified readings, the original sharpened tests and the feedback intervention, the smallest correlation between the two executions' per-cell errors was 0.99996. A CPU–GPU difference in the historical motor replay cannot explain these measurements.

The new tests distinguish what happens if a head can still say “none” from what happens if it **must commit to its best individual alternative**. They also let the context choose its regular questions and substitute the no-feedback questions only on the target frame. All original contents, action and timing remain, and the same learned network consumes the answers.

| Increase in mean squared color error on matched cells | Craftax within-life returns | Craftax changed ground | Maze, similar angle | Maze, different angle |
|---|---:|---:|---:|---:|
| No place answers anywhere in this pass | 3,203% | 809% | 152.6% | 88.7% |
| Questions from a pass without prior answers | 113.2% | 25.8% | 11.7% | 8.1% |
| Same substitution only on the target frame | **116.0%** | **25.7%** | **11.8%** | **8.1%** |
| Substitute just question round 2 | 86.8% | 10.9% | 1.5% | 1.2% |
| Substitute just round 3 | −3.8% | 14.9% | 8.3% | 5.1% |
| Substitute just round 4 | 39.5% | 1.3% | 2.5% | 1.9% |
| Take the top item, including “none” as an option | **27.2%** | **16.0%** | **12.1%** | **9.6%** |
| Retain the total probability of a real answer, send all of it to one sighting | 16.6% | 1.3% | 1.8% | 1.5% |
| Share one blend at each depth, keeping each head's confidence | −0.76% | +0.43% | +0.63% | +0.55% |

Round 1's control reproduced the original answers bit for bit. The target-only increases were +116 [71, 171]% and +11.8 [6.8, 17.4]% on the first and third columns. So the feedback is useful *in the present draw*, even when the historical frames in the draw are free to form their normal requests. The individual effects are conditional on what the other rounds do and do not add. The most important depths differ between tasks and kinds of evidence. A round becoming less useful on one cohort cannot support deleting it.

On regular within-life returns in Craftax, a literal winner still hurts with real-answer probability retained, +16.6 [5.6, 34.1]%. On similar-angle maze returns the top nonempty item incurs +1.8 [−0.5, 4.2]%, compared with +12.1 [7.4, 16.7]% when certainty is forced. Much of the apparent value of blending in this second setting is the ability to express uncertainty. Note the very large ratios when all location evidence is removed in Craftax. The starting error on these highly regular cells is small. These are relative changes in return-cell error, not whole-frame accuracy, percentage points or play scores.

Across the sixteen heads and depths for a within-life or similar-angle return, how many **different** earlier observations were most favored?

| Test, only targets with multiple candidates | Craftax | Maze |
|---|---:|---:|
| Available on average | 64.9 | 176.3 |
| Different highest-ranked nonempty candidates | 7.30 | 7.19 |
| Also beat the empty choice | 4.51 | 5.66 |
| Also received at least 10% of the full probability | 3.18 | 5.14 |

Those are counts from the ordinary computation at two noise levels, not an estimate of how many separate episodes were necessary. The sharing intervention first makes all four requests, then gives each the **same mixture of the four answers** with its own amplitude. It can still convey evidence from multiple memories. It did very little damage here. It is different from answering just one question, is not evidence of a speedup, and had a different outcome in the motor. [Craftax](views_craftax.json) · [Maze](views_maze.json) · [Actual interventions](visual_focus.py)

## The motor on the full GPU panel

Same 48 probe mazes and 48 Craftax DEV worlds as in the earlier full anatomy checks. Eight windows per game. Each has 56 scored steps after warmup. In the table the teacher would change its command if forced to forget old observations. Craftax scores exclude sleep.

| What is withheld or replaced | Maze accuracy cost, percentage points | Craftax accuracy cost, points |
|---|---:|---:|
| All the motor’s own reads | +7.64 [5.12, 10.28] | +4.17 [1.33, 7.47] |
| Only the winning item per individual question remains | +0.02 [−0.67, 0.68] | −0.40 [−1.66, 0.87] |
| Same blend for the four heads of one token | +2.55 [1.18, 4.02] | +0.54 [−1.15, 2.42] |
| Same blend for all 32 questions in each stage and depth | **+4.11 [2.31, 5.95]** | +1.21 [−0.84, 3.51] |
| Keep only round 3 | **+3.96 [2.42, 5.45]** | +3.23 [0.40, 6.41] |
| Withhold round 3 alone | +3.38 [1.73, 5.09] | +0.13 [−0.71, 1.05] |
| Reset the field projections for old addresses only | −0.18 [−1.06, 0.66] | 0.00 [−0.65, 0.65] |
| Reset them for the initial motor state only | +0.05 [−0.04, 0.15] | 0.00 [−0.41, 0.40] |
| Reset them at all three sites in the motor | −0.03 [−0.85, 0.76] | −0.40 [−1.02, 0.14] |

There were 9,591 eligible maze decisions and 744 eligible awake Craftax decisions. On the former the winning-item intervention changed 14.4% of commands and added 0.0239 [0.0150, 0.0328] nats even though its accuracy cost is tiny. Sharing one blend raised the loss by 0.0321 [0.0057, 0.0565] nats in the maze and 0.0490 [0.0165, 0.0853] in Craftax. Earlier findings about limited feedback benefit do **not** support removing the first, second and fourth answers. The third is important in the maze and insufficient alone in either setting.

There is a sharper split by task. When the instructor’s change was due to forgetting the target alone, sharing one blend cost 6.1 [3.9, 8.4] points in 6,192 cases on 44 maps. On 2,715 decisions sensitive only to forgetting the layout, the same cost was −0.7 [−2.6, 1.5] points. For a previously paid, hidden goal it cost 12.6 [6.1, 21.8] points in 953 cases concentrated on ten maps. These are exploratory cuts. The motor holding the same mixture everywhere is a more limiting intervention than the denoiser holding a common mixture across the heads asking about one spot.

Using the initial instead of the learned comparison matrices where the actor matches past evidence changed 7.1% of its choices in the maze without an average penalty. Little net benefit from a changed representation at this age is plausible. It still does not test whether **training** with these parameters fixed is as good. In particular, changing a key also changes how the initial input to a subsequent layer is encoded, and the sensor and channel statistics keep changing.

### Reproduction limits

The first replay stopped because the initially projected condition on one 56-step window of maze 50 missed a strict 97% archival agreement check. I re-ran all windows with a stronger local check. Before using the variants, call the pilot motor directly in the same state and compare *every logit* in the factual, initial-key and omitted-round-3 cases. Caching and separating the addresses had to match those direct calls exactly. They did on both bodies. I retained every historical mismatch. The new execution had three differences in that particular window, with margins of 0, 0 and 0.0078. Of 21,504 decisions per condition, new versus archived differences numbered 48, 57 and 43 in the maze and 60, 55 and 46 in Craftax. The paired tests above use the contemporaneous controls. The earlier archive need not reproduce bit for bit between processes. This matters especially for marginal effects.

[Original-state checks in the maze](alignment_maze.json) · [Craftax checks](alignment_craftax.json) · [Implementation](basis.py) · [Maze scores](basis_maze.json) · [Craftax scores](basis_craftax.json)
