# Can the scored pass write the memory?

Yes, with an architectural qualification. The scored pass can produce a **derived view** for the spatial reader in one pass. Earlier retrieval affects the representation. The original periphery, sharp crop, fixation and other sensory evidence must remain independently accessible.

## Old and new operations

The [November one-pass T3 result](../20261130_t3_one_pass/RESULTS.md) scaled the learned least-squares update by the physical ramp. A strength in a recursive least-squares objective changes the precision assigned to that example. There is no corresponding update to a row of the new history. The test here records the observation once, keeps the input's physical signal, and gives the visual reader the log of 0.1 + 0.9 × signal as an additional term in its logit. For softmax that multiplies unnormalized mass. For stick breaking it multiplies the acceptance odds. Neither Mamba nor the factual entries inherit that priority. When the signal is always 7/8, the factor is 0.8875. A common factor still affects the empty answer and the stick-breaking probabilities.

The shortcut student computes the projection from the current layer after attention and before that layer's memory injection, at layers 1, 3, 5 and 7. A hook records each projection exactly once. Source hidden states are detached. The visual projection and retrieval both learn. Checkpoint recomputation and both bootstrap teachers reuse the student's evidence. No operation reads the current measurement to predict itself.

## Frozen screen

Joint endpoint, 24 registered held worlds, 768 observations each, three corruption tapes. The original independent 7/8 measurement used no incoming retrieval, belief or action. The screen measures ramp-weighted prediction against actual observations even on the shortcut rows. It is not the bootstrap training loss. The same steps, target corruptions and observed commands were used throughout.

| Stored feature | Periphery error change | Glimpse error change |
|---|---:|---:|
| No place read | +23.66% | +9.28% |
| Ordinary noisy student, no weight | +1.80% | +1.76% |
| Ordinary noisy student, ramp | +1.39% | +1.42% |
| Ramp times old learned write head | +2.02% | +1.79% |
| Noisy student without incoming spatial reads while encoding | +1.82% | +1.75% |
| Context-level signal for deposit, ordinary noisy target | +0.47% | +0.66% |

The ramp helped, but its periphery interval [+1.20%, +1.61%] was outside the 1% warning level. At the changed sites the ramp cost +13.13% of **cell error**, with a much wider interval [+1.25%, +22.57%]. The old write head was applied as found. A newly fitted reliability model could behave differently. [Scores](writer_scores.json) · [Raw totals](writer_pairs.npz).

## Matched updates and deployment

Two additional 411-update continuations from the same joint checkpoint on all 216 prefixes, each 165,888 observations. They used the same optimizer state, quarter-rate schedule, physical injection, already trained eye tape, old checkpoint configuration, exact historical order and no simulator anchor test. Both used the faster non-interpolated spatial operator. The earlier continuation model had no movement head. The full runtime benchmark separately trains that head, the perception model and the eye. The scored arm took 337.45 seconds vs 402.06 seconds for the independent measurement, about 16% less wall time. Its training G1 averaged .001188 vs .001179.

At test, the one-pass arm writes from the normal context-level stream at 7/8, with factual inputs. The screen's reference retains a separate isolated measurement per frame. We restored each model from the final checkpoint and replayed the complete histories, including the temporal context required to compute the stored features. The original target sampler, assessment decoder, request cases and paired draws are reused. No registration information is supplied to the tested readers.

| Held-out measurement | Independent | One pass | Paired difference, 95% world interval |
|---|---:|---:|---:|
| Changed terrain, 576 cases | 82.38% | 82.94% | +0.56 pp [−0.35, +1.56] |
| Behind obstruction, 192 | 98.96% | 98.96% | 0.00 pp [−0.39, +0.39] |
| Stable, 192 | 98.57% | 98.70% | +0.13 pp [0.00, +0.39] |
| Ordinary periphery MSE, original 192 | .015635 | .015995 | +2.30% [+0.14%, +5.46%] |
| Sleep-onset MSE, 380 | .009015 | .009390 | +4.16% [−0.36%, +10.48%] |
| Ordinary periphery MSE, extra 3,072 | .016530 | .016500 | −0.18% [−0.39%, +0.03%] |

The original ordinary test failed the warning. The larger check was declared after seeing it. It samples other moments of the same 96 held worlds, without the original true-origin filter. It supports broad ordinary compatibility, not a claim of equivalence on all cohorts. The sleep tail warrants continued monitoring. The two models share several earlier pretraining stages. No autonomous dream or new seed comparison is implied. [Learning plan](ADAPT.md) · [Matched scores](adapted.json) · [Extra case plan](ORDINARY.md).

## How much information gets copied?

An early reporting helper sampled the latent change at time zero only, where there is nothing to recall. Those entries are explicitly marked as first-frame-only. The following full-history comparison replaces that diagnostic.

At the same weights and with identical observations, disabling the incoming spatial reads **while encoding the sources only** changes the four projection groups by 0%, 5.83%, 7.91% and 8.59% of their isolated RMS magnitude in the context replay. Under random training levels at the reference endpoint the corresponding figures were 0%, 8.57%, 9.54% and 13.41%. This is a perturbation measure, not a fraction of the information.

The causal test kept retrieval intact at the real target. Removing prior replies while the source views were encoded **improved** changed-place accuracy by 1.09 points [0.65, 1.61]. It made the expanded ordinary sample 0.16% worse [0.08%, 0.24%]. With deliberately wrong spatial replies during writing, changed-place accuracy rose 0.78 point while ordinary error rose 0.24%. Relaying the previous answer helps predict continuity and can obstruct revision. It remains unclear how much comes from residual addition, nonlinear transformations and attention to earlier tokens.

Holding only the visual age input fixed while leaving order and match alone cost 2.69 points [1.61, 3.86] on revision and raised changed-cell error by 33.1%. Do not apply the Mamba clock result to this reader. [Interventions](trace.json) · [Resampled observations](trace.npz) · [Feedback plan](TRACE.md).

## Decision

A ramp-conditioned view is a promising fast read representation with its own identifiable bias. Use the sensory record as the authoritative observation. Avoid updating it with the derived feature. If the design rules out any spatial feedback in the derived features too, preserve the isolated path. A clean acquisition basis, memory-dependent context feature and original T3 weighted regression have different semantics. The older head is not a supported shortcut here.
