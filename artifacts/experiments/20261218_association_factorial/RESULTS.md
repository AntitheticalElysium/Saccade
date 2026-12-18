# Can Saccade form an association and then revise it?

18 December 2026 · base 52a0f67e · [Question](PLAN.md) · [Budget](LOCK.md) · [Scoring](SCORING.md) · [Implementation and reproduction](METHODS.md) · [All estimates](results.json)

**Both mechanisms enabled inference. None passed the complete revision test.** With independent encounters, a second request informed by the first was sufficient to recover a useful connection. Letting the earlier experience shape the later address also worked, and gave the strongest initial inference. When the second relation changed, repeated retrieval from independent records was the strongest of the four unmodified readers. Its absolute success remained low. The model usually preserved the original and updated facts on direct questioning. It often applied the older fact when it had to reach it via another cue.

This is a controlled sensory association experiment using AP1 world 1. We trained access paths, then transferred their reads through the actual frozen AP1 physical sampler. These are not policy decisions, a jointly retrained world, self-chosen questions or continuous gameplay. The study does not establish which architecture would win after full AP1 training.

![Association and revision](comparison.png)

## What the world experienced

A is one outer strip of a real view and B the other. The player later sees B at the opposite edge of the view with C on the far side. The two outer landmarks A and C are too far apart ever to share a frame. On a later visit only A is supplied as the cue, with B and C outside the field of view. A subsequent actual observation of the far side provides the prediction target. The access path learns from visual prediction and direct visual rehearsal, without being told the correct memory index, terrain type or A-to-C relationship. It knows the direction convention, sensory grouping, requested displacement horizon and which period is requested. The controller, action history, coordinates, HUD and global world identity are unavailable to the query.

![Example from the fresh worlds](sequence.png)

The example is the first rightward, well-lit case with a single confirmed changed cell, selected without consulting model outputs. A tree becomes grass. Region B is the same physical place in both observations. A is outside the field of view throughout the change interval. In the query, A is centered and partly obscured by the avatar. The displayed surrounding pixels are for explanation only. D denotes the updated observation of the same region as C.

## Four arms and common budget

- **I1**, independent records. Two parallel requests, neither using the other's answer. One retrieval stage.
- **I2**, independent records. The second query can use the result of the first.
- **K1**, contextual keys. While forming a new address, attend to earlier observations. One retrieval stage at test.
- **K2**, contextual keys and query refinement.

Each arm has 93,117 parameter slots, 2,000 updates, three matched seeds and identical fitting batches. The two switches substitute local processing when cross-event dependencies are disabled. Effective functional capacity differs, as intended. No optimizer step occurs at test. The architecture uses an ordered two-field observation, shared sensory projection, the same access and value machinery, a null option and coarse period cues. This is more structured than unrestricted attention over raw video. It does not prespecify which row matches a cue. See [access.py](access.py) and [fit.py](fit.py).

We used 336 fitting worlds and 48 validation worlds. The test consists of 512 freshly generated standard-law worlds, 5,000 actions apiece. The sampler found 50,087 eligible forecast cases after the fixed cap. We balanced the main comparison at 32 queries per world, yielding 16,384 observations, 15,916 unique. There were 13,090 whose original BC encounter and query were in different lives. The three distractors are deliberately interleaved from other, independently generated worlds within the same player stratum. Each fixed bundle of four worlds is kept together for resampling. No distractor is made accessible across factual lives in the project. This is a controlled memory load.

## Natural future prediction and actual AP1 transfer

Lower error is better. First rows use the first later observation as the target, including natural changes, different light, occlusion and distracting content. Last rows evaluate the AP1 denoiser with the learned attention delivering projected values at the four existing interfaces. AP1 uses neutral short-term inputs common to the arms. It draws the physical observation from noise, with no information from the later target. The sensory and physical losses are on different predictions.

| Measure | I1 | I2 | K1 | K2 |
|---|---:|---:|---:|---:|
| Future AP1 peripheral-token MSE | .30339 | .26125 | .26079 | **.25820** |
| Across lives | .30356 | .26350 | .26251 | **.26047** |
| Same life | .30274 | .25232 | .25396 | **.24920** |
| After removal of the queried context's rows from both test lookups | .41364 | .44168 | .44813 | .44166 |
| Frozen AP1 sampled MSE | .51118 | .41031 | .40662 | **.40478** |
| Frozen AP1 clear terrain correct | 62.89% | 74.08% | 74.19% | **74.80%** |

The primary MSE improvements over I1 were .04214 [.03727, .04733] for I2, .04261 [.03755, .04797] for K1 and .04519 [.04028, .05042] for K2. These intervals use Bonferroni adjustment over both primary metrics and all three comparisons to I1. K2 improves over I2 by .00305 [.00237, .00375] on the sensory metric. Its .00553 improvement in sampled MSE has an interval of [−.00136, .01268]. The last difference through the physical world is unresolved. The more expensive combination cannot claim a demonstrated physical advantage over I2 here.

The physical panel was one case per world with two common noise draws. Empty evidence produced .63758 MSE and 46.51% terrain accuracy. Supplying another context gave .68836 and 42.74%. Supplying the latest relevant earlier evidence directly gave .26250 and 89.67%. The latter is a privileged sensitivity control, not a competing learner. Each model's weights were applied to the source observations' actual AP1 projected values, without training a decoder for the task.

## Did they really use the two paths?

For this control we independently swapped the A–B and B–C pairings, retaining both sets of endpoint observations. The correct prediction must switch with either exchange and stay unchanged with both. Scores compare distances **after prediction** to the two possible endpoints. No offered outcomes enter the model.

| Before any revaluation | I1 | I2 | K1 | K2 |
|---|---:|---:|---:|---:|
| Correct across the four combinations, average | 50.04% | 81.69% | **84.83%** | 82.99% |
| Correct on all four for a given cue | 0.00% | 52.57% | **61.33%** | 56.11% |
| Intact indirect answer, nearest of four endpoints | 32.91% | 69.74% | **73.00%** | 70.90% |
| Cut both cross-event dependencies | 32.91% | 30.15% | 30.73% | 30.58% |
| Direct A–B with both paths cut | 88.30% | 89.26% | 89.25% | 88.94% |
| Direct B–C with both paths cut | 98.51% | 98.12% | 98.22% | 98.22% |

- Swapping the first retrieval's contribution to the second for I2 gave **10.31%** versus **70.13%** for an unrelated exchange. Denying just the relevant AB entry on the first lookup gave 16.89%, versus 71.15% denying an irrelevant entry.
- In K1, exchanging just the derived later address gave **9.64%** versus **73.47%** with an irrelevant exchange. The underlying observations and the query state were fixed. The same interventions were inert in arms lacking the relevant path.
- In K2, disabling contextual encoding reduced four-way accuracy to 65.60%, disabling refinement to 38.37%, and disabling both to 30.58%. That fit relied more on repeated retrieval. These are interventions on frozen representations. They do not constrain which roles a jointly trained agent would learn.

## Decisive failure under counterbalanced revaluation

Append one later observation of each B. Exchange two outcomes in the new group, leaving the rest unchanged. Reverse which outcome is initially correct and average over both orientations. A never reappears in the update. The older observation remains available. Measure the old, current and retrospective questions separately.

| Correct answer | I1 | I2 | K1 | K2 |
|---|---:|---:|---:|---:|
| From A before update | 57.86% | 82.67% | 85.57% | 84.19% |
| From A after update | 45.27% | 30.45% | 21.38% | 26.30% |
| **From A correct both before and after** | 6.42% | **14.72%** | 7.97% | 11.89% |
| Also old answer from A when asked retrospectively | 5.19% | **12.25%** | 7.34% | 8.57% |
| From B directly, old before, new now and old retrospectively | 97.17% | 96.67% | 94.63% | 94.96% |
| Unchanged contexts correct from A both times | 55.88% | 80.59% | 83.83% | 81.63% |
| Duplicate the initial endpoint in another context, keep that answer right | 84.34% | 93.01% | 95.87% | 94.30% |
| Duplicate control and changed context both right after update | 8.57% | **11.02%** | 6.83% | 8.92% |

The less competent baseline can guess the new answer while missing the original one. The paired requirement is essential. On the adjusted primary comparison, I2 gained 8.29 [7.60, 8.99] points versus I1, K1 gained 1.54 [0.84, 2.26] and K2 gained 5.47 [4.74, 6.19]. I2 beat K2 by 2.82 [2.42, 3.23] points (pointwise 95%). Across three fits I2's absolute paired success ranged from 14.20% to 15.31%. Requiring a correct switch in **both orientations for the same cue** leaves every arm below 0.1%. This is incompatible with dependable revision.

There is a corresponding failure through the actual AP1 sampler. Correct old and changed answers on the same paired draw were 2.96%, 12.79%, 8.82% and 11.72%. That test used all four cues switched in pairs and the original orientation, so its denominator differs from the two-treated, two-control access panel.

## Real changes, using the game exactly as it unfolded

In 752 sequences from 344 fresh worlds the middle strip B remained identical at the clear terrain level, and at least one previously clear endpoint location changed and remained changed on the later scored observation. There were 1,317 such locations. No A could enter the view in the interval between BC and its update. The original and revised predictions use the same later A query with the new observation denied or allowed. Each sequence has equal weight after averaging its changed locations. These are natural histories, not matched interventions on the game itself. The evaluator knows which locations changed. The models do not.

| Correct at the changed locations | I1 | I2 | K1 | K2 |
|---|---:|---:|---:|---:|
| Sensory output nearer the correct old and then the new observation | 9.53% | **29.19%** | 18.15% | 25.02% |
| Also nearer the old one retrospectively | 8.48% | **25.37%** | 17.33% | 18.76% |
| Actual AP1 terrain correct now | 38.79% | **43.91%** | 40.50% | 42.85% |
| Actual AP1 terrain correct on both sides of the update | 1.17% | **10.39%** | 8.37% | 9.61% |
| Also correct retrospectively in AP1 | 1.02% | **8.80%** | 7.86% | 6.32% |

I2's lead over K2 in paired sensory switching was 4.17 [2.17, 6.19] points. Its physical joint-success lead was 0.78 [0.15, 1.43] points. These secondary intervals condition on the sampled distractors. AP1 on the changed cells had 32.49% current accuracy with no memory, 14.65% with the old evidence directly, 76.14% with the updated evidence directly. Two common draws per site were matched across before, current and retrospective. The original and new answers have to be correct on the very same draw. Light, body and other visual details differ between recorded visits. The actual terrain score is valuable because a latent output can resemble the right observation for reasons other than the changed content.

## Why did the indirect prediction go stale?

These are **post hoc path interventions** on the same fits. [Scope](LOCALIZE.md). No labels are used as training targets or to select a new fit. Changes in time preference alone can reverse much of the failure.

For I2 the original and updated entries received 31.0% and 63.0% of the direct question's total returned weight, averaged across observations. The indirect question assigned 29.5% and 18.7% to those entries. The remaining mass includes the bridge and distractors. Even when the corresponding direct current and past answers were both correct, indirect current accuracy was just 30.39%.

Substitute only the two learned time terms for old and new BC in the indirect request with the fitted direct-current terms. Keep both query projections, cue, values, contextual encoding, and model weights elsewhere fixed. Apply the intervention across old and current evidence sets. A separate stress test interchanges the two indirect time terms. Neither intervention is trained.

| Measure for I2 | Original | Borrow direct time terms |
|---|---:|---:|
| Counterbalanced correct both sides | 14.72% | **47.07%** |
| Also answer the earlier question retrospectively | 12.25% | 44.24% |
| Unchanged contexts right on both sides | 80.59% | 78.07% |
| Real changed locations, correct both sides by latent distance | 29.19% | **49.24%** |
| Real changed locations, AP1 current terrain | 43.91% | **48.86%** |
| Ordinary natural forecast MSE, lower better | **.26125** | .26624 |

The paired gain in counterbalanced switches was 32.36 [30.27, 34.47] points. The gain on real altered cells was 20.05 [16.70, 23.42] points by latent distance, 4.95 [3.01, 6.01] points on AP1's current terrain classification. Ordinary error increased .00499 [.00433, .00562]. Simply interchanging the indirect time terms gave 54.52% counterbalanced switching in I2, also costing ordinary MSE. An evaluator denying just the earlier conflicting row on the final request gave 68.85%. That diagnostic requires knowing which row is obsolete. Do not use it as a policy.

The intervention identifies **a cause within this trained access interface**, not the root cause of learning that preference. In 33,532 fitting sequences only 6,440 have an eligible refreshed observation. Of 131,408 endpoint cells clear at both exposures, 2,006 (1.53%) changed. Just 490 sequences meet the strict real-change condition. Across all refreshed strips including noise, the earlier observation actually predicts the later target with less squared error on average (.2990 vs .3112). The target strip also has many unchanged locations. The task provides a strong incentive to learn initial association. Evidence that indirect answers need revision is much sparser. Our explicit coarse period inputs, the omission of other trajectory information, and the training mix are all plausible contributors. No learning-cause intervention was run.

## Implications for Saccade

1. Keep distinct recoverable experiences. A second request informed by an earlier lookup is the best first contender when flexibility matters. Learned contextual addresses are a real competing mechanism for initial inference. The full combination bought little extra ordinary accuracy and was less reliable at revision.
2. Preserve context as an optional, derived address. These fits do not justify permanently strengthening inferred A–C links. Once B is retrieved, the direct and indirect routes should be tested for consistent interpretation of the *same* B history, including its valid exceptions. An attractive next comparison would share that operation across depths while allowing the request to change, and measure whether disagreement and stale answers fall. Keep a separate test for historical questions. No such model has been fit.
3. Keep natural and changed controls together. Forcing recency would discard the measured value of older evidence. Measure no-match behavior too. On ordinary trials, removing all candidate rows corresponding to the cue at query time raised I2's error from .2613 to .4417 but null mass rose only from 3.3% to 7.3%. This manipulation can leave information in derived addresses. There was no explicit missing-source training target.
4. These findings resolve whether **both mechanisms can work**, not whether ordinary Saccade discovers them on its own. The next architecture decision remains for discussion. The checks do not select a canonical recipe, prove policy benefit, or validate a full Phase 2 world.

[Full scores](results.json) · [Natural data coverage](opportunity.json) · [Portable verification](verify.py) · [Paired sufficient statistics](paired.npz) · [Reproduction](METHODS.md)
