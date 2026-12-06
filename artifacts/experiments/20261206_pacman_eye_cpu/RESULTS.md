# Frozen Pac-Man v2 eye qualification on CPU

The prior tested candidates were fitted on Craftax. The three tested transfers are the original eight-block head, the conservative reward release candidate, and the 700-step snapshot of the longer 49-reward/four-visual continuation. The same 96-hidden-unit shared architecture was also fitted on Pac-Man. It uses pre-look physical features and the existing likelihood improvements for future visual prediction and observed reward. The fit uses no arcade-specific masks, entities, or regions. The frozen v2 checkpoint is pinned by SHA-256. The current v3 trainer ran separately without edits or CUDA competition from this experiment.

Training used 176 and 512 nested TRAIN anchors from independent episodes, 49 exact reward labels and four visual labels per anchor. Both fits used the same 700-step head optimizer schedule. CAL had 44 episodes. It selected the 512-site head before DEV scoring. DEV had 64 episodes with all 49 credit evaluations, including 16 each with ordinary sampling, changed rewards, uncommon rewards and terminal events. It excludes episodes used in the new v3 steering panel. A future crop independent of the actual fixation was sampled once per scene. The exercise controls the same history, command tape and noise across candidate looks.

## What the eye looks at

| Policy | Visible player inside the look | Nearby visible ghost inside the look | Score counters inside the look |
|---|---:|---:|---:|
| Uniform | 13.9% | 17.0% | 4.1% |
| Transferred conservative Craftax head | 12.5% | 12.2% | 4.4% |
| Transferred long 49/4 Craftax head | 10.7% | 10.1% | 4.0% |
| Same recipe refit on Pac-Man | 22.0% | 26.8% | 2.6% |

The refit’s local adaptation contributes +7.6 points of player coverage and +10.5 points of nearby-ghost coverage against its own marginal fixation frequencies. This rules out an explanation based on the refit’s fixed hot spots alone. Coverage is conditioned on the relevant recorded entity being visible. Label-derived coverage is a readout only. The borrowed heads concentrate around several outer tiles and leave less nearby-ghost coverage than uniform. The Pac-Man refit instead concentrates around row 3, column 2, with additional looks at the right-side interior. It shows greater state-dependent coverage but does not establish tracking in long dreams.

[Fixation distributions](run/fixations.png) · [Common-history values and coverage](run/common_history.json).

## What those looks accomplish

All differences are paired natural-log scores versus uniform, with scene-level bootstrap intervals. No points or gameplay success were inferred from these scores.

| Check | Reward change | Future visual change |
|---|---:|---:|
| Borrowed conservative head, common history | +0.002904 [−0.004523, +0.011769] | −0.0000080 [−0.0000278, +0.0000109] |
| Borrowed long 49/4 head, common history | +0.002831 [−0.004526, +0.011570] | +0.0000041 [−0.0000124, +0.0000213] |
| Pac-Man refit, common history | +0.004824 [−0.000627, +0.012217] | +0.0000200 [+0.0000053, +0.0000343] |
| Pac-Man refit, own acquired history | −0.009455 [−0.028219, +0.003644] | +0.0001510 [+0.0000322, +0.0002648] |

The Pac-Man refit's common-history reward change is +0.0220 [+0.0016, +0.0485] at uncommon rewards and −0.00156 [−0.00336, −0.00017] on ordinary cases. The terminal continuation score falls by −0.00107 [−0.00214, −0.00008] on 16 terminal cases. There is no monotonic outcome gain. The common-history visual difference versus the refit’s own marginal fixation profile is −0.0000092 [−0.0000220, +0.0000025]. Its positive visual result against uniform on this panel can arise through changed spatial frequencies.

The own-history replay has 48 episode-disjoint held-out starts, twelve acquired factual looks, the same action tape and one matched scored anchor. Crossing final gaze distributions gives +0.00390 [−0.00120, +0.01076] reward nats for the adapted final choice on uniform histories and +0.00442 [−0.00107, +0.01189] on adapted histories. Earlier acquired history changes reward by −0.01388 [−0.03688, +0.00192] with a common uniform final look. The negative point estimate thus enters through the acquired history. The uncertainty permits a smaller or neutral acquisition effect. The separate visual measure uses one shared seeded draw from each policy at the final look and an independent future crop.

The twenty-percent learned-gaze sensitivity test reuses those 48 starts and the frozen refit. Its own-history reward change is +0.00843 [−0.00189, +0.02059] and its visual change +0.000030 [−0.000055, +0.000114]. This offers a practical first rung to test on v3. It is an exploratory result on an opened panel with wide intervals, so it does not qualify the eye for use in training.

[Own-history estimates](run/own_history.json) · [Crossed final-look audit](run/own_cross.json) · [Twenty-percent sensitivity](run/own_20.json) · [Selection before DEV](run/head_selection.json).

## Preparation for v3

The final fixture verified that turning on the v3-style synthetic record changes the direct denoiser record, preserves the raw record and Mamba belief exactly, and leaves the look scorer invariant to the current hidden sharp crop. The narrow empty-history feature path agrees with the full physical feature to 2.38e-6 and the factual visual and reward path agree with the separate CPU reward evaluator on exact DEV panels with the same branch packing. This uses native v2 weights with v3's inference routing enabled. It does not assess trained v3 representations.

Measured CPU teacher cost for the first 176-site tape is 117.5 seconds, including warm factual history, and the extra 336 teacher sites take 250.5 seconds on the same code at low priority. CAL takes 41.6 seconds, all-look DEV takes 131.8 seconds, and the three-arm 48-clip factual replay takes 99.2 seconds. Hardware and load affect these readings. There is no measured tomorrow GPU world-fine-tune overhead here.

The CPU dream adapter matches the native session exactly with the same fixation and seed, including the sampled outcome and RNG. It can fork one warmed state into independent control arms. Four eight-step v2 rollouts exercise the uniform eye, the local refit, and the transferred head. CPU median step time is 143.6 ms for uniform and 158.1 ms for the refit. All three are within 8 px on three of four first frames. The small panel is an integration check and does not qualify steering or event reliability.

Fit the head again on the actual v3 snapshot when it is available. Use separate common and acquired replay metrics before letting it change the world's observations during training. Maintain the ordinary reward and continuation guard and check the sealed steering panel. A possible follow-up is fresh acquired histories mixed with the old archive. Reusing a general learning method is supported, while dropping the learned Craftax weights into Pac-Man is unqualified.

[CPU wiring checks](run/wiring.json) · [Short CPU dream check](run/dream_gate.json) · [Repeatable v3 procedure](HANDOFF.md).
