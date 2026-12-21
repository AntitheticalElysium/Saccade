# What the shared memory must preserve

21 December 2026 · Experiments on frozen AP1 derivatives · [Design review](DESIGN.md) · [Biological and computational evidence](BIOLOGY.md) · [Methods](METHODS.md) · [Verification](verified.json)

**I recommend testing retrieval on the percept token immediately before Mamba mixer four, using a learned projection of the state that followed an earlier command.** The second state is already a multimodal record. It contains the then-observed reward and termination through the normal percept input. The new reader does not need an extra reward field to beat the no-history control in each of four fresh environmental conditions. Explicit outcome codes remain a useful reference and have the highest overall score.

The shared property should be the experience and its timing. A projection useful for one question need not preserve another answer. In our measurements a predictive gain came from both a learned interface and a population of worlds where previous lives carry information. A faster storage layout by itself cannot explain it.

## 1. What actually failed in Phase 3?

I replayed the actual earlier Phase 3 checkpoint using its original 96 worlds and scored **all 480,000 transitions** on the same joint forecast metric used here. Removing the entire read cost 0.000017 nats [−0.000028, +0.000062]. Removing just previous lives cost 0.000049 [0.000026, 0.000073]. That is a detectable but tiny effect. The original failure was not simply a visual grading mistake. [Archived checkpoint](historical.json)

Then I trained the new pre-command categorical reader on the same older 192 TRAIN worlds. Relative to its matched no-history calibration, it changed forecast log score by −0.000015 [−0.000128, +0.000103] on AP1 world 1 and by −0.000368 [−0.000458, −0.000279] on the newer law-control backbone. On the latter backbone, the same design trained and tested on the richer clock-and-damage population improved it by +0.01170 [0.00401, 0.01724] over three fits. This comparison changes training and test population, and the original population has fewer worlds. It shows that the successful mechanism had little useful work in that original experiment. [Population bridge](old.json) · [Three-fit repeat](repeat.json)

The older architecture also failed when the useful predictive job was present. I fitted its original four heads under the same unprivileged outcomes, upper Mamba layers, three training passes and optimizer as the newer read. In the original phase, a conventional 3,877-component bundle was projected into four 64-channel answers. It mixed two frames, one action, reward and termination. The raw reader's average softmax empty mass was 0.849 and the ordered heads' empty mass was 0.9999. Adding the categorical reward to the same bundle did not rescue older-life use. Returning the categorical outcome alone opened the heads but still failed to beat no history.

![Matched reader comparison](readers.png)

| Single-fit comparison, pre-command | Joint loss ↓ | Gain from previous lives at test ↑ |
|---|---:|---:|
| Matched no history | 0.14137 | 0 |
| Original mixed head, raw values | 0.15657 | −0.00410 |
| Same plus categorical outcome | 0.15016 | ≈ 0 |
| Same, categorical outcome only | 0.14387 | −0.00033 |
| Old-style sensory pair and action key, new read, categorical value | 0.13047 | +0.01095 |
| New read, context key, explicit row softmax | 0.13039 | +0.00991 |
| New read, positive kernel, categorical value | 0.12921 | +0.01096 |
| New read, positive kernel, learned successor | 0.13171 | +0.01182 |

The old module tries to learn which rows matter and how to decode a broad answer at the same time. Changing only its value from raw to categorical-only improved log score by 0.01270 [0.01000, 0.01552]. With the sensory pair and action still available to the address, even the new linear response alone beat the old categorical-only reader by 0.01036 [0.00631, 0.01425]. The nonlinear state-dependent response helped a pooled read, but its incremental benefit over a linear response with the well-conditioned learned address was unresolved. Empty attention, the address and the response are coupled. No single defective gate has been uniquely identified. [Matched screen](screen.json) · [Raw head activity](usage_legacy.json) · [Categorical-only activity](usage_legacy+only.json) · [Combined activity](usage_legacy+bin.json)

## 2. Information at a single occurrence and after aggregation

The historical value projection did respond to outcome inputs. Its direct outcome-related contribution had just 0.52% of the projected vector's RMS magnitude on nonzero outcomes. This is a scale measurement, not a percentage of information. Two diagnostic classifiers recovered exact negative reward bins on approximately 13.5% of cases from that projection. From the depth-three state after observing the consequence, they recovered **94.1%** of negative and **97.4%** of positive bins. A sensor-only code had much lower coverage. The actual reader never got this classification objective. [Projection](projection.json) · [State decoding](decodability.json) · [Independent earlier column readings](../20261221_memory_readings/readings.json)

A running mean of two scalar fields scored 0.1393. Standardizing their means from TRAIN alone scored about 0.1412. Preserving distinctions across outcomes in sixteen bins, a smooth population code or a continuous frequency code gave 0.1295, 0.1301 and 0.1298. The comparison did not resolve a need for exactly 256 categories. The learned next-state reader reached 0.1317 without an explicit reward-bin write. Allowing gradients back to all earlier projected writes moved that result by +0.00008 [−0.00623, +0.00490]. Extra historical credit alone did not close the remaining gap.

For the original post-command fit, adding a successor channel alongside the outcome statistic gave +0.00034 [−0.00100, +0.00170]. Removing the outcome channel from that fitted pair hurt far more than removing the successor channel. A well-trained alternative learned independently can work even when it goes unused in a redundant pair. This is why we fitted the general reader separately. [Credit and value controls](screen.json)

## 3. Is the table the cause?

No. For the same positive query, key and normalized value, the matrix read and explicit scan are the same operation. The maximum output difference was 7.45e−9, and gradient differences through the normalized write, query and key were below 1.2e−7 in the reference test. The original and new implementations replayed identical scores on the same activation tape. A fresh export did not reproduce earlier cached activations bit for bit. The average signed forecast difference was about −0.000003. The comparisons use identical saved inputs. [Parity](parity.json) · [Numerical caveat](PARITY.md)

The learned dot-product softmax over explicit rows also worked. Its difference from the positive kernel was unresolved. General softmax over arbitrary logits cannot be represented exactly by this particular 8 × 256 table. The fast form is efficient specifically because it preserves a sufficient statistic for one family of questions. Reversing the order of writes without changing their key/value pairs would leave the sum unchanged.

On **576 changed places** in the spatial evaluation, 566 have different first and last clear sightings. I reconstructed those histories and regraded the actual spatial intervention. Reversing chronology at the relevant location reduced terrain accuracy from 79.47% to 23.78%. Reversing a neighboring location left 79.36%. The control-minus-reversal effect was +55.58 points [51.26, 59.92]. The same unordered contents can support incompatible answers about the present. Time-aware keys, an ordered accumulator or access to the individual measurements can resolve this. The experiment does not rule out all fast weights. [Regraded chronology](chronology.json)

## 4. Does access at the percept work?

The historical reader asked after the glimpse, before the action. That timing works. The first-fit categorical loss was 0.12921 before the action and 0.13354 on the action token. Their no-history comparators also differ, so this is not proof that earlier access is universally superior. A key derived from the percept rather than the executed action also worked. The pre-command location makes the reply available to the corrected belief that can inform the current decision.

| Pre-command, three fits | Law population, 96 worlds | Transfer, 96 worlds |
|---|---:|---:|
| Matched no-history loss | 0.14105 | 0.10779 |
| Pooled categorical | 0.12965 | 0.09483 |
| Learned address, categorical | 0.12935 | 0.09209 |
| Learned address, post-observation state | 0.13206 | 0.09784 |

On the law population, categorical association versus pooling improved score by +0.00030 [−0.00402, +0.00349] overall and +0.324 [0.257, 0.402] on 1,255 first changed hits with earlier-life evidence. The transfer population showed +0.00274 [0.00238, 0.00309] overall. Almost all the average improvement on the first panel is attainable with a mean. This is different from saying the fitted address is unused. [Repeat](repeat.json) · [Transfer](transfer.json)

The original [forecast-side reference](../20261221_ap1_decision/RESULTS.md) achieved a loss of 0.12755 with explicit outcomes against 0.14600 for its fitted no-history comparator on these 96 law worlds. Its numerical lead over the three pre-command categorical fits above is 0.00180. The forecast reader also has access to the selected action, uses later features and cannot correct the current pre-action belief. The two experiments used separate feature exports. I would use the intermediate read for the shared agent and retain the forecast arm as an accuracy reference. The evidence gives no basis for claiming the intermediate location is more accurate.

In the first categorical fit, continuous access to older lives gained 0.01096 nats. A single read after respawn retained 0.00024, about 2.2% of that effect. One in eight retained 0.00212. Shifting the association by one command in either direction within completed lives cost 0.00326–0.00416. A random reassignment within those lives cost 0.00686. These are interventions on a learner trained with normal availability. Repeated access is useful. An arbitrary one-time cue at respawn was inadequate. They do not show that a read at a strategically chosen moment could never persist. [Pulse study](timing.json)

## 5. An apparent architectural failure that depended on the data

Five poor worlds shared changed body clocks and standard damage. I crossed the four clocks with damage on 24 fresh maps. In the first panel, the learned successor helped by 0.00803 nats at standard settings but hurt by 0.03199 under changed clocks alone. The explicit version hurt by 0.07303 there. The interaction in the general reader was +0.04355 [0.0265, 0.0624]. Quiet rewards carried most of the regression. The effect replicated on a second independently generated 24-map panel with the original readers. [Outliers](exceptions.json) · [First paired maps](fresh_scores.json)

In training, default clocks had always coincided with ordinary damage. This permitted an unreliable shortcut. I reassigned damage on 86 of the original 216 maps. The four clock values, map IDs, controller mix, simulator random tape, damage histogram within player group, optimizer, model and objective were unchanged. Sixty-five maps had both defaults, 66 had different clocks alone, 43 had different damage alone, 42 had both changed. Real consequences and behavior could change. This establishes a data-distribution contribution without claiming to know the exact computation that had failed.

![Effect on the independent clock and damage test](paired.png)

| Independent 24 maps × 4, gain over the corresponding no-history fit | Original training, successor | Balanced, successor | Balanced, categorical |
|---|---:|---:|---:|
| Standard | +0.00812 | +0.00318 | +0.00800 |
| Changed clocks | −0.04304 | **+0.00291** | +0.00276 |
| Changed damage | +0.00554 | +0.00944 | +0.01913 |
| Both | +0.01130 | +0.01211 | +0.01506 |
| All | −0.00452 | **+0.00691** | **+0.01124** |

For the learned successor the clock-only gain changed by +0.04596 [0.02581, 0.07028], positive on every paired map after averaging the three fits. The balanced reader had positive lower bounds in all four conditions. Its average joint loss was 0.14794 vs 0.15485 for its matched no-history fit, about 4.5% lower. The categorical variant was more accurate overall, but its own clock-only interval [−0.00096, +0.00709] crossed zero. The two clock-only effects are close. Passing one threshold and missing the other does not establish a significant difference between them.

Against matched controls, the balanced successor also gained +0.00799 [0.00663, 0.00944] on the original 96 evaluation worlds and +0.00400 [0.00321, 0.00481] on the transfer population. Balancing has a trade-off. On standard fresh maps the successor's gain over its control fell by 0.00494. Relative to its own original fit it lost 0.00589 nats on those maps. This is a robustness choice, not a free improvement.

Removing older-life evidence under the balanced successor costs 0.0072 [0.00549, 0.00913] across the fresh combinations. Flattening its query costs 0.0028 [0.00181, 0.00381]. All such read interventions were evaluation only. [Counterbalance](balance.json) · [Availability](access.json) · [Law worlds](confirmation_dev.json) · [Transfer](confirmation_alt.json) · [Rules and hashes](balanced_manifest.json)

Across these four combinations the improvement of 0.00691 nats [0.00514, 0.00898] divides into 0.00647 [0.00471, 0.00840] for reward and 0.00044 [0.00025, 0.00067] for continuation given reward. Approximately 94% of the improvement is in the former. For changed clocks alone the continuation component is unresolved. The average across all four per map improves for all 24 maps and for all three fits overall. [Target breakdown](target_split.json)

## 6. Strength, forgetting and side effects

In the first explicit softmax test I used a write strength from the observed post-step state and a retention scalar from each pre-action percept state. With initial strength 0.99 and initial retention exp(−0.01/5000), the oldest row is initially worth 99% over a whole world. Simply setting per-step retention to 0.99 would leave about 1.5 × 10⁻²² of a row after 5,000 steps. Normalized attention does not resolve that relative-age bias.

The learned median write strength was 0.00108. Its **mean** was 0.156, including 0.997 at terminal observations, 0.740 at other negative outcomes and 0.138 at quiet steps. Retention at the median world was about 99.5% over 5,000 steps. The version starting at 0.99 per step learned to retain about 12.8% over the whole world. The neutral version's gain over matched plain softmax was +0.00009 [−0.00152, +0.00165]. That is insufficient to establish either a benefit or a tight noninferiority claim. [Gate fits](gates.json)

There is no evidence yet that the denoiser would want the same writing priority. Transferring the measured belief-side strengths onto the same real spatial histories with equal content logits increased weight on correct clear sightings after updates from 64.7% to 66.6%. It lowered that weight from 89.2% to 86.2% at returns after obstruction. These are attention masses with labels used only for the audit. The fixed-geometry age experiment shows the trade-off even more directly. Moving from no decay to 0.90 retention raises current evidence mass on 576 updated locations from 34.7% to 81.6%, while real clear evidence behind an obstruction falls from 92.9% to 67.1%. This does not exclude a benefit after joint learning. [Salience](salience.json) · [Age](age.json)

### The revised proposal after removing the explicit outcome field

I tested the memory design updated during this study. The reader asks before the current action. The value and the write strength come from the Mamba percept after the historical outcome. I compared the proposed attention with a normalized positive-kernel implementation. Both used the same eligibility and learned a 256-channel value. The kernels also differ in address width and projection. All four use identical histories within each comparison and three seeds. The new gate combinations are follow-ups on inspected maps.

| Learned successor | 96 original test worlds, joint loss ↓ | Second set of 24 maps × 4, joint loss ↓ | Gain over no history on those maps ↑ |
|---|---:|---:|---:|
| No-history comparator | 0.14137 | 0.15485 | — |
| Dot-product softmax | 0.13830 | 0.15371 | +0.00114 |
| Dot-product softmax with strength and retention | 0.13586 | 0.15258 | +0.00227 |
| Positive kernel | 0.13339 | 0.14794 | +0.00691 |
| Positive kernel with strength and retention | **0.13223** | **0.14687** | **+0.00798** |

The best state-based reader improved by 5.15% over no history, a gain of 0.00798 nats [0.00581, 0.01075]. Standard, clocks only, damage only and both gained 0.00430, 0.00356, 0.01005 and 0.01399. Every interval excluded zero and all three fits were positive in each condition. Taking away older lives cost 0.00664 [0.00462, 0.00900]. The categorical comparator without learned gates still had the lowest aggregate loss across all candidates at 0.14361.

The gates added 0.00106 [0.00027, 0.00213] to the positive kernel and 0.00113 [0.00025, 0.00200] to dot-product softmax. Their difference was unresolved. With gates, the positive kernel gained 0.00571 [0.00350, 0.00885] over the proposed softmax. The extra gain from the gates themselves was modest. The three positive-kernel fits changed by −0.00054, +0.00225 and +0.00148. Each of the four map conditions improved on average, but only the standard-condition interval excluded zero for this contrast. These map-level intervals condition on the three fits. They cannot quantify uncertainty over a new training initialization.

A fixed-weight positive-kernel replay with gates disabled agreed with the fast version to a mean absolute difference of 7.61 × 10⁻⁷ in the injected message across a complete tape of 12 worlds. The reduced-precision stack amplifies some differences. The corresponding mean signed difference of individual log terms on all 96 worlds was −0.00000338, mean absolute 0.000399 and maximum absolute 0.154. The small implementation difference and different initialization details mean the ablation is between implementable variants, without an exact guarantee on each prediction. [Revised softmax](revised_test.json) · [Gate comparison](factor_test.json) · [Original worlds](factor.json) · [Implementation check](off_reference.json)

**A global definition of importance remains unjustified.** I replayed the learned strength terms for all six gated state readers on 480,000 actual observations. The three positive-kernel fits retained 7.6%, 16.7% and 79.9% of the initial influence over the median 5,000-step world. Their median write strengths were 0.999, 0.947 and 0.103. With equal content scores and the same archive, transferring only the write strengths to the spatial reader gave 64.69%, 64.86% and 65.28% correct mass on changes, versus 64.65% at equal weights. Correct mass on occluded returns was 89.18%, 89.04% and 87.84%, versus 89.18%. That is a much smaller trade-off than with the explicit categorical writer, and still no guarantee about joint use. All numerical strengths refer to influence, never the probability of safely deleting an entry. [Measurements](priorities.json) · [Retention](retention.json)

### Seven-way visual check

The balanced pre-command general reader increased the denoiser's periphery error by 0.056% [−0.020%, +0.135%] and its fine-view error by 0.199% [+0.106%, +0.294%] relative to the frozen control. Against the matched no-history fit the fine difference was +0.081%. All were inside the provisional 1% safety tolerance. This is one fit with the existing ordered spatial reader, five recorded windows per world over 96 worlds, two paired draws. It is not a from-scratch or jointly optimized writer. [Visual checks](safety.json)

The revised belief can affect an action before the command is chosen. On 24,000 logged decisions the balanced general reader changed a frozen policy's top decision in 3.24% versus the equally adapted no-history control. Its log score gain was +0.00136 [−0.00457, +0.00805]. We verified that manipulating a present command and every subsequent input cannot change that current pre-action state. The policy was not trained on these states. An improvement in playing the game has not been established. [Action check](motor_transfer.json)

## Decision

The successful mechanism is accessible to an intermediate Mamba layer with the normal observed inputs and prediction losses. I would carry the **learned successor with positive affinity** into a joint test, comparing equal writes with the gate pair. The gated follow-up is the strongest outcome candidate without the extra reward field. The visual and action checks above apply to the ungated candidate only. Preserve separate ordered measurements, including pre-action context, executed command and the next actual observation. Let the model learn which associations to compress.

The outstanding question is whether one live writer can serve the two losses simultaneously. The spatial and belief consumers have not learned together here. A common strength, separate forgetting rates, causal delayed access, frozen versus changing representations and the compatibility of losses all need a joint test. No agent has earned extra reward because of these changes yet. [Proposed integration](DESIGN.md)
