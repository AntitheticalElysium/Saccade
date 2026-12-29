# How far does the smallest observer go?

This is a follow-up with fixed, existing weights, motivated by the two [delayed credit](DELAY.md) studies and the [unchanged-world transfer](PROTECT.md). No changes to the acceptance criteria or further training of the observers. The first integrated local transfer has been read, as has seed 1381 for movement-only training. The second movement-only transfer is still being replayed. These are DEV decisions. Every inspected variant and failed condition remains in the record.

**Reason for the check.** The motion-trained 48-coordinate state gave a 4.99% [1.99,8.95] increase in clean long-return error without changing a single reward forecast. Its upper bound fails the 5% margin. The combined world already demonstrated that delayed learning can reduce that particular error. In the local movement-only fits we already have, passing old confidence credit lowered the clean scale on both training starts to about 2 cm. It also hurt the empirical coverage of the impaired instrument on training examples, especially at seed 1381. Which one matters more at the real visual read is unanswered.

Test the **same two** local movement fits with delayed credit, received by the unmodified AP1.6 without a new input to Mamba. Demand exactly identical reward scores and the same primary benefit and protections for each initialization as for the integrated model. Compare them with the no-extra-credit observers, seed by seed. No new temperature, trust gate, movement-error threshold, age parameter or choice of checkpoint. If the ordinary or delayed movement-only observer appears promising, apply both fixed fits of that family under *both* additional faults (gain and yaw) with no selection on those scores. They lack the independent-jitter cue of the training instruments. Report the change relative to raw positions and over simple confidence weighting in each case.

A gain short of these protections remains useful mechanically but cannot be treated as a passing result. Whether these compact observers behave as an agent's internal geometry remains the point to discuss. Neither gets the general neural context. They are a learner's control, not a substitute test of the Mamba hypothesis.

## Observed results on DEV

Keep AP1.6 unchanged. A 48-number spatial update and the uncertainty of each interval change its spatial read on **every** real step. The comparison listener into Mamba is zero. Its earlier measured views, gaze, neural weight tensors and other training results stay intact. Its reward forecast matched the parent's result for every actual step under all five instruments. [Deployment check](small29.py) · [Numerical check](historical_check.json).

### Neither a new reward teacher nor a direct map in the neural output was necessary here

Paired changes in long-return error from the unmodified world. Negative means the temporary reinterpretation helped. The table spans three training approaches with no inference-time input to the Mamba core beyond those in plain AP1.6. Disk files retain the per-maze paired comparisons. The original unmodified visual baseline is 0.164966 / 0.084681 / 0.014328. Measurements are on the same 6,928 questions per condition across 96 DEV walks.

| Fixed recipient, source of its spatial estimate | Severe | Mild | Accurate, with 95% interval | Pass |
|---|---:|---:|---:|---|
| [From the integrated local fit](guard_silent-integrated.json) | −67.19% | −54.67% | +18.73% [12.60,26.18] | No |
| [Movement / 1381](guard_silent-period1.json) | −67.16% | −55.39% | +4.99% [1.99,8.95] | No |
| [Movement / 2227](guard_silent-period2.json) | −66.99% | −55.65% | +3.14% [1.18,5.66] | No |
| [Longer credit / 1381](guard_historical-period1.json) | −67.38% | −54.05% | +1.88% [0.59,3.51] | Yes |
| [Longer credit / 2227](guard_historical-period2.json) | −67.07% | −55.45% | +1.70% [0.45,3.29] | Yes |

The actual change in placement with longer credit is modest on severe drift. Of 9,944 old rays, the original address hits 17.99%, the two fits 22.80% and 22.29%. On mild, 44.86% becomes 53.47% and 53.90%. On accurate movement 99.95% becomes 99.25% and 99.22%. There is a small genuine cost, even where it passes the design tolerance. On severe drift, moving the addresses at constant estimated dispersion reduces error 3.29% [1.27,5.30] and 2.60% [1.58,3.67]. Against no spatial read the reductions are 12.05% and 11.13%. Under mild drift placement adds much more, 22.07% [16.51,27.57] and 14.32% [10.60,18.15] over discounting at the original coordinates.

**Delayed credit is one part of this result.** At the fixed recipient its clean benefit over ordinary credit is 2.96% [1.22,5.18] and 1.39% [0.27,2.72]. It did not improve the impairment cases consistently. In fact the first fit lost 14.38 points of coverage under mild drift, at the 256-step lag. Changes in grip on the physical uncertainty and in the usefulness to vision have to be measured separately. [Paired effects](small_credit.json) · [Calculation](compare_small29.py)

### Two harder conditions

| Fault without ordinary random displacement jitter | Error change vs unmodified AP1.6 | vs weighting without shifting | vs denying spatial retrieval |
|---|---:|---:|---:|
| Gain, 1381 | −54.15% | −20.40% | +9.17% [−0.89,20.20] |
| Gain, 2227 | −42.58% | −16.80% | +36.01% [21.73,51.74] |
| Heading, 1381 | −20.56% | −12.45% | +36.98% [22.73,52.77] |
| Heading, 2227 | −15.41% | −11.68% | +45.49% [29.78,62.50] |

An improvement over the old system can still leave the new answer worse than declining retrieval. These are changes of the spatial read at the scored moment on a real history in which earlier interpretations were active. They do not remove all prior effects of memory. The system can shift evidence in a useful direction, yet trust the result too much. It cannot rotate old views independently. See the [experience test](UNPAIR.md). The positive result above is a follow-up after observing earlier failures. The [independent replication](CONFIRM.md) sets the standard for the recommendation.
