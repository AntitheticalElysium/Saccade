# Frozen teacher, gaze authority, and the HUD

## What the documented ramp controls

The AP1 joint-learning controller collects bootstrap labels while the published gaze is uniform. The optional recipe starts that collection after 786,432 frames, and allows release from 1,024,000 frames after the bootstrap and an independent qualified read. `publish` validates the exact version, uses the visual and rare-outcome bounds, and advances the learned share by one rung through 0, 20, 40, 60 and 80 percent. The remaining gaze is uniform. The checkpoint-time evaluator is a callback and defaults to `None` in the trainer. A run with the optional controller and no supplied evaluator stays uniform. None of the mixture fractions reduces the number of counterfactual teacher looks on a labeled scene. The existing controller uses 49 alternatives at bootstrap and four later. The frozen CPU rehearsal uses the staged 49-reward/four-visual budget with the world fixed.

For a frozen head fit, there is no need to ramp the teacher. A fixed V3 can score every reward alternative on the same causal state. When the eye actually chooses a crop, it changes what goes into belief and committed history, even if the world weights are frozen. Different acquisition fractions therefore still change the diagnostic and the data for later teaching. A deliberate replay from the target policy tests that distribution without changing training authority. The live AP1 ramp remains an independent release mechanism with guard checks.

## Fit on actual frozen v3 weights

The world is checkpoint 08 at 10.24M frames. The wider 512-episode TRAIN set beats its nested 176-episode subset on both reward and visual log score on the 44-episode CAL set and was selected there. The 64 paired DEV episodes were scored with all 49 visual alternatives, in addition to the exact reward matrices. Both fits use the same head, the same optimizer budget, and 49 reward/four visual teacher scores per TRAIN anchor. A current Craftax head and two comparison Craftax heads were read without adapting their weights. The sealed right-angle steering panel was excluded.

| Policy vs uniform, same acquired history | Next-reward change (nats) | Future visual change (nats per RGB value) |
|---|---:|---:|
| V3 refit, 80% learned mixture | +0.01665 [+0.00363, +0.03302] | +0.000025 [−0.000062, +0.000109] |
| CAL-selected fixed look, same uniform share | +0.01746 [+0.00245, +0.03859] | +0.000144 [+0.000081, +0.000218] |
| Conservative Craftax head transferred directly | −0.00062 [−0.01019, +0.01467] | −0.000023 [−0.000057, +0.000009] |

The paired V3 refit minus fixed contrast is −0.00081 [−0.01696, +0.01427] for reward and −0.000119 [−0.000227, −0.000025] for visual score. The V3 refit puts the visible player in the crop on 29.0% of opportunities (uniform 13.9%), a visible nearby ghost on 46.1% (uniform 17.0%), and the scoreboard on 3.1% (uniform 4.1%). The entity labels describe the policy and never enter training. The refit gains 15.9 and 31.6 points of player and nearby-ghost coverage over its own static marginal fixation profile. This is state-dependent entity coverage; the learned head's control and visual benefit remain separate questions.

[Common histories](run/v3_08/common_history.json) · [Paired fixed-window contrast](run/v3_08/common_paired_fixed.json) · [Fixation distributions](run/v3_08/fixations.png) · [Native V3 routing parity](run/v3_08/wiring.json).

## Acquired-history dose check

Use the same 48 factual roots and action tapes for every mixture, with twelve acquired crops before the scoring anchor. Gaze controls which real patch enters the native history and Mamba. For the final reward and continuation scores, integrate all 49 possible last looks. The final visual score uses one common random draw through each mixture and the same independent future visual target. These are paired factual acquisitions, with no dream frames fed back.

| Learned gaze share | Reward change (nats) | Visual change (nats per RGB value) |
|---|---:|---:|
| 20% | −0.00073 [−0.01660, +0.01299] | +0.000256 [−0.000066, +0.000552] |
| 40% | +0.01681 [−0.01741, +0.06366] | +0.000163 [−0.000216, +0.000512] |
| 60% | +0.02848 [−0.01234, +0.08445] | +0.000643 [+0.000260, +0.001099] |
| 80% | +0.02438 [−0.02576, +0.09823] | +0.000434 [+0.000015, +0.000884] |
| CAL-fixed window, 80% share | +0.03492 [−0.00844, +0.10608] | +0.000449 [−0.000040, +0.000981] |
| CAL marginal frequencies | −0.00796 [−0.02679, +0.00852] | +0.000162 [−0.000288, +0.000539] |

All rows are relative to uniform. Intervals are paired by episode and nominal for each individual contrast. Both higher mixtures improve the sampled visual score against uniform. Every reward and continuation interval includes zero. This panel provides no reason to hold the frozen eye at 20% and does not pick an optimal mix or validate play. [Dose grid](run/v3_08/rate_grid.json).

A matched replay reproduced all shared rows exactly and formed direct paired static-policy contrasts. At 60%, the learned eye gains +0.000481 [+0.000025, +0.001045] visual nats/RGB over its CAL marginal fixation distribution. Against the CAL-selected fixed window, its visual contrast is +0.000194 [−0.000227, +0.000677] and continuation is −0.01102 [−0.02288, −0.00132]. At 80%, all three paired intervals against both static controls include zero. The static look is a qualification control. It supplies no fixation rule for general training. [Paired static-policy contrasts](run/v3_08/rate_focus.json).

## Matched adaptation of the frozen head

The same bootstrap head received 120 AdamW updates in each arm, with half the examples drawn from its retained archive. The other half came from 64 fresh TRAIN episodes, on matched factual actions and noise. One tape was taught after twelve uniform looks and the other after twelve 80%-learned looks. Both used 49 exact reward labels and four visual comparisons. All three learned heads then acquired their own looks at 80% on 36 new FINAL episodes. The archived held-key panel remained excluded.

| Paired contrast | Reward change (nats) | Visual change (nats per RGB value) |
|---|---:|---:|
| Bootstrap eye vs uniform gaze | +0.01433 [−0.01878, +0.06304] | +0.000184 [−0.000198, +0.000518] |
| Learned-history update vs uniform gaze | +0.02194 [−0.01001, +0.07387] | +0.000105 [−0.000275, +0.000439] |
| Uniform-history update vs uniform gaze | +0.02072 [−0.01148, +0.07203] | +0.000134 [−0.000234, +0.000455] |
| Learned-history update vs bootstrap | +0.00761 [+0.00077, +0.01633] | −0.000079 [−0.000279, +0.000131] |
| Learned-history update vs matched uniform-history update | +0.00122 [−0.00082, +0.00370] | −0.000030 [−0.000116, +0.000045] |

Both updates have almost the same reward point estimate and similar continuation. The experiment supports retaining the broad bootstrap and treating fresh labelled examples as a useful continuation to test. It gives no clear benefit from deliberately using the eye to acquire the teaching tape. The final held-out panel has a third of its anchors each from ordinary, changed-reward, and terminal events. Its estimates are not natural play frequencies. Keep both update arms as controls; an incremental own-history gain over the bootstrap alone is insufficient to establish the value of on-policy collection. The first acquisition-teaching attempt encountered a negative episode time at a site with under 60 preceding frames. The successful replay required the full factual prefix in both arms. [Paired adaptation results](run/v3_08/acquisition_adapt.json).

## Score-counter diagnosis

Matched factual CPU probes compare a same-row sharp score-window look, a sharp upper-window look outside the score, and the score window with only the digit rectangle blurred. All arms follow the same real prior, current action, independent future target and noise. The future fine target is intentionally the scoreboard for this investigation, with the same next-frame coarse signal present in each branch as in the eye's visual teaching probe. Factual digit recognition matches the logged score on all 64 reference observations. The panel is balanced by outcome type, with 35 changed-score and 29 unchanged-score anchors.

| Reading | Native v2 | V3 checkpoint 08 |
|---|---:|---:|
| Exact next score decoded after looking at the counters | 1/64 | 1/64 |
| Exact next score decoded after looking elsewhere | 1/64 | 1/64 |
| Exact score from the factual sharp crop through the published pixel decoder | 2/64 | 2/64 |
| Sharp HUD minus control, next-score pixel log likelihood | −0.000176 [−0.000257, −0.000098] | +0.000977 [+0.000408, +0.001617] |
| Sharp HUD minus control, next reward log likelihood | −0.0237 [−0.0506, −0.0019] | −0.0471 [−0.0950, −0.0108] |

Copying the previous true digits is exact on 29/64, all unchanged cases. The native renderer's score output is difficult even with factual sharp evidence. Yet a separate direct digit probe, trained on 1,920 nonzero-score TRAIN frames and applied to 1,024 nonzero-score DEV frames from 64 distinct games, gets **93.2%** exact from V3's factual sharp tokens and **30.7%** from same-footprint coarse tokens. On score magnitudes absent from the fit, the scores are **94/117** and **15/117** respectively. Thus the glimpse carries legible score information even though the native pixel decoder rarely produces exact digits. The separate probe is a diagnostic and supplies no gaze labels.

Under the uniform future-crop target used for eye teaching, score pixels provide only 0.24% of the expected RGB pixel weight. The reward term grades the next reward increment, and the observed visual term grades an independent image crop. Neither directly rewards exact cumulative score transcription. V3's HUD look has some visual value when the future target explicitly probes those pixels, especially when the score stays fixed. It also loses reward evidence to the selected control. The blur comparison does not show a next-score visual gain from the extra digit detail. These observations explain why a head can overlook the scoreboard while rendering it poorly. The two different sharp locations also differ in scene content, so the reward contrast is not an isolated causal effect of knowing the digits.

[V2 paired HUD results](run/v2_hud.json) · [V3 paired HUD results](run/v3_08_hud.json) · [Factual-token digit probe](run/v3_08_digits.json).
