# Craftax eye-only test

**The look-token recipe transferred visual benefits. It did not establish that changed-reward forecasts stay as good as uniform gaze at any tested share.** The same aperture tends toward the lower HUD on ordinary scenes and toward the map near the player on terminal scenes. The visual improvement is real on the ordinary DEV cohort. The weaker outcome evidence still matters for releasing this eye in AP1.

## What ran

- A fresh head, the joint next-reward and continuation objective, the visual objective, and the exact Pac-Man sampler and head optimizer. The model used Craftax P1.5 with the separately trained past-glimpse route. All frames were from the Craftax corpus. The world used its native clean spatial record. Only the eye learned.
- 5,000 updates, 5,120,000 emitted TRAIN frames, 20,000 labelled sites, and 5,548 head optimizer steps. Bootstrap used 608 sites with all 49 looks and 700 steps. Online learning used 19,392 four-look sites and retained bootstrap replay. Training took 43 min 25 s from the timed loop; peak CUDA allocation was 1.10 GiB.
- The acquisition trace has 1,536,000 uniform frames, 1,024,000 frames each at 20%, 40%, and 60%, and 512,000 at 80%. These are scheduled research exposures. The 80% snapshot is version 1,088 from update 4,500. The final candidate is version 1,213 at update 5,000.
- The recipe replayed all 5.12 million stream identities and timestamps exactly. It drew 7,108 nonzero nonterminal reward sites and 2,241 terminal sites, including 75 terminal bootstrap sites. Native trainer parity matched all seven captured inputs, 24 tensors of Mamba carry, the cached beliefs and the spatial record bit for bit. The smoke run resumed at update 12 and completed update 16. The full run retained the exact world fingerprint at every save. The final candidate optimizer and bootstrap replay were present, and the served head matched the update 4,500 candidate bit for bit.
- Held-out grading used 432 targets from 133 distinct episodes. Cohorts deliberately share episodes. Each DEV cohort contains 100 distinct episodes, and the terminal monitor contains 32. We paired two draws after 96 warmup and 24 independently acquired looks. Actions, real frames, outcomes, the visual probe and the prediction noise were identical across arms. The intervals resample episodes within each cohort. This was a single training seed and frozen world.

## Independently acquired histories

Mean log-likelihood delta versus uniform with a 95% episode interval. Visual is nats per RGB value. Reward and continuation are nats per target. Higher is better. The last row scores the policy that actually served the 80% training stage.

| Eye share | Ordinary DEV visual | Nonzero nonterminal DEV reward | DEV terminal continuation | Monitor terminal continuation |
|---|---:|---:|---:|---:|
| 20% | +0.00017 [−0.00115, +0.00147] | −0.00629 [−0.01905, +0.00621] | +0.00681 [−0.00191, +0.01770] | +0.00551 [−0.00907, +0.02362] |
| 40% | +0.00186 [+0.00011, +0.00369] | −0.01453 [−0.03256, +0.00251] | +0.00767 [−0.00304, +0.01920] | +0.00839 [−0.01111, +0.02941] |
| 60% | +0.00307 [+0.00104, +0.00510] | −0.01661 [−0.04348, +0.00803] | +0.01044 [−0.00522, +0.02789] | +0.02813 [−0.00096, +0.06363] |
| 80% final | +0.00290 [+0.00055, +0.00540] | −0.01459 [−0.05384, +0.02750] | +0.01688 [−0.00051, +0.03758] | +0.01001 [−0.01434, +0.03733] |
| 80% served | +0.00283 [+0.00074, +0.00498] | −0.00166 [−0.03603, +0.03773] | +0.02999 [+0.00830, +0.05573] | −0.01342 [−0.05016, +0.02049] |

- The changed-reward one-sided lower bounds at 20/40/60/80% were −0.01691/−0.02958/−0.03851/−0.04686 nats. The served 80% snapshot reached −0.03051. All are below the earlier 1% likelihood tolerance of −0.01005 nats. All the two-sided changed-reward intervals include zero. This panel establishes insufficient evidence for release and leaves the true size of the reward effect uncertain.
- On shared histories, evaluating all 49 looks showed that the eye's preferred looks already improve ordinary visual prediction by +0.00293 [+0.00159, +0.00444]. On DEV terminal histories the same test gave +0.03717 [+0.00469, +0.07653] for reward and +0.02288 [+0.00701, +0.04416] for continuation. For nonzero nonterminal rewards, its immediate reward delta was −0.00359 [−0.01651, +0.00898]. The reward weakness therefore also appears without accumulating a different gaze history. The counterfactual look with the best joint outcome score has +0.1111 nats of headroom there on average. That is a retrospective upper bound on this draw.
- The final 80% candidate differs from the paired uniform gaze on 77–79% of looks. Its modal centre is row 7, column 3 on ordinary and nonzero-reward scenes, accounting for 9.1% and 8.7% of all looks in those cohorts. The centre at row 3, column 4 takes 9.9% on DEV terminal scenes. Coordinates are zero-based on the 9×9 screen. Centres on the bottom two valid rows rose from 27.8% to 42.9% on ordinary DEV targets, and from 28.3% to 33.3% on terminal DEV targets. The served snapshot was less concentrated on the bottom rows. This spatial reading measures aperture choice.

The test supports training the eye in shadow on Craftax and retaining a reward qualification check before active release. It measures forecast quality under paired factual actions in a frozen P1.5 world. Joint AP1 world training and returns under a learned actor were outside the experiment.

[Protocol](PLAN.md) · [Exact paired results](run/eval/results.json) · [Per-target data](run/eval/paired_rows.json) · [Teaching-site audit](run/label_audit.json)

## What the eye sees around mobs

Joined the recorded paired gaze traces to the simulator labels at 6,204 distinct DEV observations in 101 episodes. Visibility here means the entity's simulator tile is on screen. The analysis keeps one tape per observation and averages its two draws. The exact uniform reference counts which of the 49 crops contain that same entity. A second reference permutes the candidate's own crop positions within episode and light band, preserving its usual position bias. Intervals resample episodes.

| Entity on a night observation | 80% learned mixture | Exact uniform | Same-episode position reference |
|---|---:|---:|---:|
| Zombie within two tiles, 945 observations | 45.8% | 19.8% | 29.4% |
| Skeleton, 586 observations | 19.0% | 12.9% | 14.0% |
| Arrow, 315 observations | 21.9% | 16.6% | 18.0% |

For the nearby zombie, the gain over the position reference is +16.4 points [13.3, 19.8]. The first on-screen zombie observation at night is harder. Coverage is 11.9% versus 8.1% with uniform, a +3.9-point difference [−0.1, +8.4]. Across all deduplicated observations the most common crop accounts for 7.6% of choices.

An independent same-history probe sampled 48 DEV episodes per cohort, with calm and nearby-zombie cohorts in daylight and at night. In calm daylight, the pure learned policy puts 13.8% probability on the lower HUD crop. It falls to 1.8% in nearby-zombie scenes at night. The head's visual score favors the HUD over the player crop on calm daytime scenes, by +0.302 in the normalized training units [0.193, 0.422]. Its learned outcome score favors the zombie crop over the HUD at night, by +0.284 [0.226, 0.348]. The probe measures the preference of each score output.

The same-location intervention keeps history, crop location, and scoring noise fixed and feeds the fine encoder either the sharp crop or an upsampled crop at peripheral acuity. On the 48 nearby-zombie night cases, a sharp crop's advantage on the following zombie window is −0.00177 visual nats per RGB value [−0.00371, +0.00005]. Next-reward log likelihood changes by +0.01554 nats [−0.00428, +0.04148]. The allocation effect is clear. The additional benefit of fine detail on these outcomes remains uncertain. The probe did not stratify by whether an independent reader could identify the zombie from coarse evidence alone.

[Entity coverage](run/eval/mob_coverage.json) · [Acuity intervention](run/eval/gaze_value.json) · [Recorded zombie examples](run/eval/zombie_gaze.png)

## Historically fine-only mobs and inventory changes

Replayed seven night cases that qualified under all four F1.5 reader pairs, three saved P1.6 cases, and all eight strong two-reader ambiguity cases from December 3. The eight December cases were reconstructed from the original bank, checkpoint and reader seeds, reproducing eight qualifiers and two cases with immediate damage. The IDs, source tiles and qualifying windows are retained with the paired predictions.

The world was the same frozen past-glimpse-route checkpoint used above, with the new eye and the coarse spatial record. On matched factual histories the experiment varied the source crop and its acuity, then generated the next observation with the native sampler. It paired twelve draws per mob case. The target crop, action, prior history and noise were shared. Small TRAIN-only readers checked the generated entity at the factual successor tile and the generated inventory digit; the readers read all factual successor targets correctly. A single source crop changes both the Mamba input and the denoiser's past glimpse context.

- Across the 18 historical cases the eye's 80% mixture assigned 4.39% probability to the original qualifying windows, compared with 4.08% for uniform. Three cases still qualified in the current local probe: the current coarse reader missed the entity, the sharp reader named it, and sending the low-acuity crop to the fine reader erased that success.
- The learned mixture changed next-frame generated mob classification by +0.46 points against uniform, a single draw out of 216. At the forced qualifying crop, sharp detail changed no generated classifications relative to the coarse version of that same crop, including the three currently fine-only cases. The pooled eye-versus-uniform change in the generated entity's log score was −0.0036 nats [−0.0116, +0.0046].
- On the eight December cases the forced sharp crop improved next-reward log likelihood by +0.0303 nats [about +0.0002, +0.075]. The learned mixture's effect there was +0.0071 nats, with an interval spanning zero. Across all 18 cases the forced effect was +0.0007 [−0.0363, +0.0321]. Useful fine evidence on some histories is compatible with the aggregate null.

Inventory reuses the existing DEV bank for wood/coal/iron 0→1, stone 1→2 and 2→3, coal 1→2, and the unchanged coal and stone controls. There are 48 histories and four paired draws per cohort. Early pickups use the available factual context. The first attempt stopped at early wood because it required all eight historical frames. The completed version uses the actual shorter history and validates its saved cohort IDs before resuming.

The usual lower-HUD crop centred at row 7, column 3 spans columns 2–4. The four tested inventory digits occupy columns 5–8. Across 288 increment histories in 234 episodes, the learned mixture put the relevant inventory digit inside the source crop 8.72% of the time in expectation versus 9.52% for uniform. Correct next-digit predictions were 63.89% versus 64.32%, a paired difference of −0.43 points [−1.22, +0.35]. Forcing a sharp crop over the digit gave a −0.26-point difference [−0.79, +0.26] versus the same crop at peripheral acuity. On 96 unchanged controls, false changes were 3.39% for the eye and 3.13% for uniform. The evidence gives no inventory increment benefit from this gaze policy.

[Recovered December cases](run/eval/near_recovered.json) · [Cohort summaries](run/eval/targeted_eye.json) · [Paired predictions and source IDs](run/eval/targeted_eye_rows.json)
