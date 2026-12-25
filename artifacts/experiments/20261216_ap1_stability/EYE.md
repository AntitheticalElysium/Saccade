# Eye stability · AP1 world 1

## Requalifying the incumbent

The monitor in the training run checked each new head against uniform. v3521 passed at 60% and served to the end. For the first time here both it and the final candidate were evaluated on the actual final world with the same six-draw release conditions. Both improve nonzero reward and termination forecasts. Neither has sufficient evidence to clear the visual non-inferiority bound. A miss is not proof of harm.

Likelihood change relative to uniform, positive is better. The visual measure is per RGB value, the other rows per event. 362 interior windows and 358 ending windows, three reciprocal tape pairs. Each arm uses its own history for 32 looks after the same 32-look warm-up. Ending visual likelihood is a separate diagnostic. The last column uses a paired bootstrap across games, subtracting the two heads on identical random inputs.

| Guard | Incumbent v3521 | Candidate v6021 | Candidate minus incumbent [95%] |
|---|---:|---:|---:|
| Interior visual | +.000113 | +.000595 | +.000482 [−.00068, +.00161] |
| Ordinary reward | +.000946 | +.001012 | +.000066 [−.00424, +.00410] |
| Nonzero reward while alive | +.16501 | +.14841 | −.01660 [−.03400, −.00111] |
| Continued play | −.003306 | −.003266 | +.00004 [−.00019, +.00029] |
| Termination | +.60641 | +.56884 | −.03757 [−.06144, −.01508] |

The official one-sided visual lower bounds are −.000953 and −.000286, threshold −.000200. Both pass the other guards. The candidate's five mean differences from the official log are all exactly zero. The earlier, smaller independent DEV study reached the same preference on nonzero rewards and termination. The paired joint difference on monitor is −.00257 [−.00686, +.00155]. These outcomes do not justify forcing an update or claiming that the deployed head is certified for the final world.

### A numerical pitfall

A standalone eval-mode measurement on frozen parameters disagreed with training by .000575 on the visual mean. It failed the reproduction assertion. I recovered training parity and crossed the settings on shorter panels to localize the discrepancy.

- With normal parameter flags I reproduced all 6,144 reward log likelihoods and all 192 visual comparisons with either a graph prewarmed on training-shaped inputs or a fresh graph. Intentionally casting both last-state tensors to BF16 is a positive control and changes many results.
- On a separate 64-comparison check I varied train/eval mode and the parameter flag while always using no_grad. Mode alone changed **zero** reward or visual scores. Disabling parameter gradients changed 427/2,048 reward values and 23/64 visual values in **both** modes. This is a forward numerical sensitivity. No weights were updated in any of these tests. I did not isolate a particular CUDA instruction. Keep the normal parameter flags for exact release reproduction.
- The scores that matter for publication are from the original contract, not from the discarded run. No training monitor or release rule was modified. The earlier test's numerical mismatch isn't evidence that AP1 training was corrupted.

[Full v3521](monitor_published.json) · [Full v6021](monitor_candidate.json) · [Paired differences](candidate_vs_published.json) · [Capture](capture_check.json) · [Flag test](flag_check.json)

## Is the replay still relevant?

At every eye fit, half the minibatch comes from the first 608 real teaching examples. I recovered exactly which 49 windows were scored in which order by re-running the UID queue, original site ordering and credit RNG. The same TRAIN frames, commands, saved gaze histories and original future probe windows were reevaluated with the 60% teacher. The eye saw at most 31 previous observations. Updated labels use the high-signal context writer. Diffusion noise, precision and teacher context differ from the original training packets. They are recomputed training targets, not the original training loss.

| Original to checkpoint 6 | Outcome | Visual |
|---|---:|---:|
| Credit RMS ratio, all 49 windows | 9.16× | 4.09× |
| Mean cosine of centred credit across looks | −.014 | −.078 |
| Same best window | 2.63% | 1.81% |
| Chance agreement | 2.04% | 2.04% |

On a four-window subset, two rescorings by the **same** checkpoint 6 at different noise and probe windows agreed on 99.7% of outcome winners and 36.5% of visual winners. With identical probe choices, checkpoint 6 and checkpoint 10 still agreed on 56.6% and 63.2%. Staleness is particularly clear on outcomes. The visual target is also intrinsically variable when sampling a single future probe.

At the last published parameters, compare 160 incoming packets against 160 paired rehearsal minibatches. The **median paired gradient norm ratio** (old divided by incoming) is .068 with the original 49-window bank. The combined gradient's median cosine with the incoming gradient is .998. The two halves are nominally equal, but the new samples largely determine the raw direction at that snapshot. Refreshing the original scenes with 49 new labels brings the median ratio to 1.145 and the cosine to .633. These are gradients before optimizer moments. They cannot recover AP1's entire realized trajectory.

One reconstructed example occupied 99.27% of the checkpoint 8 panel's visual target energy. Repeating the fits with only that example's visual differences zeroed moved the final fixed-bank policy by .031–.052 in total variation, versus .004–.015 with the refreshed bank. A median-residual example in the same packet barely moved either policy. The outlier mattered but is insufficient to explain the whole drift.

[Sampling map](align.py) · [Teacher comparison](relabel.json) · [Gradient measurement](gradients.json) · [Outlier intervention](sensitivity.json)

## Which changes work in a matched pilot?

Initialize the head and AdamW moments from v3521. For each of the four later world snapshots, take 40 original teaching packets outside all anchor episodes, pick the four counterfactuals and score them under that snapshot. All arms receive the same packets in the same order and matched minibatch draws. 2,560 new sites and 640 optimizer updates per arm, three optimizer seeds, 12 treatments. This is a downsampled experiment on frozen world snapshots. It tests individual interventions, not full joint retraining. Report trajectory movement between successive 40-update blocks, average total variation between optimizer seeds at the end, and the exact current-crop expectation on prior DEV panels. The 512 contexts include fork and terminal enrichment. Visual columns use the 128 ordinary probes with memory. Their point estimates are too noisy to serve as release decisions.

| Replay and update | Drift | Between seeds | Zombie coverage | Visual gain | Termination gain |
|---|---:|---:|---:|---:|---:|
| v3521, unchanged | — | — | 81.7% | −.00020 | +.357 |
| Fixed 49, matched control | .188 | .325 | 73.0% | −.00027 | +.308 |
| Fixed four | .185 | .317 | 74.3% | −.00018 | +.311 |
| Updated features only, four | .211 | .271 | 44.7% | −.00139 | +.272 |
| Updated labels only, four | .154 | .280 | 78.4% | −.00057 | +.330 |
| Refreshed four | .175 | .169 | 81.2% | −.00068 | +.347 |
| Refreshed 49 | .207 | .221 | 85.3% | +.00012 | +.349 |
| Current packet alone | .212 | .285 | 71.7% | −.00070 | +.302 |
| Last 608 sites, rolling | .204 | .378 | 76.1% | −.00121 | +.333 |
| Fixed 49, recalibrated loss | .041 | .097 | 81.0% | −.00035 | +.346 |
| Refreshed 49, recalibrated loss | .078 | .093 | 84.6% | −.00038 | +.342 |
| Refreshed 49, preserve raw outputs | .082 | .078 | 59.1% | +.00010 | +.311 |
| Refreshed 49, weight average | .072 | .166 | 85.4% | +.00004 | +.348 |

Recalibrating the loss keeps the eye's inference units and divides raw residuals by the checkpoint 6 credit scales. This changes each drive's relative gradient weight and their overall size. Rescaling the output layer to preserve raw predictions changes the acquisition distribution immediately, because the eye samples normalized scores. That arm resets the last layer's moments. The weight average uses an exploratory 0.01 interpolation per update. The rolling arm replaces 16 old sites per packet.

**The controls give a warning.** Refreshing representations without their labels is actively counterproductive here. Refreshing both helps between-seed consistency and tracking, yet alone does not slow within-seed changes. The loss rescaling is the largest stability effect, but an inert policy would also appear stable. Check own-gaze likelihoods before adopting any change. The forecast-based action regrets in these panels are close and do not show a clear motor gain.

[Look policies and seed results](local.json) · [Trajectory summaries](fit.json) · [Training implementation](fit.py)

### Did rescaling teach a better balance, or simply slow learning?

I split the loss-only scale change into a common multiplier (geometric mean of the two scale changes) and a relative change at constant geometric mean. A separate control reduced the update rate to 0.00005 with no other changes. All started from the same optimizer state. This is a post-hoc stress test after the frozen panel above.

| Control with fixed rehearsal | Temporal change | Between seeds |
|---|---:|---:|
| Original | .188 | .325 |
| Relative change alone | .160 | .306 |
| Common shrinkage | .055 | .120 |
| Recalibrated loss | .041 | .097 |
| Quarter learning rate | .048 | .095 |

Most of the apparent stabilization can be obtained without changing the relative weight of the two channels. This rules against treating lower drift as proof of a better objective. Neither an exactly frozen eye nor a nearly frozen one is guaranteed to generalize better.

[Controls](scale_check.json) · [Outlier test](sensitivity.py)

## Did the pilot heads qualify?

No. Each row uses the exact final AP1 world, the original 720 monitor windows × six draws, and a fresh 32-step gaze history after the shared warm-up. These four pilots use the first optimizer seed 13519, fixed before the monitor test. Quarter rate was added after the local controls. Positive mean gain is insufficient. All four pass the four outcome guards. None reaches the −.000200 lower-bound requirement for visual safety.

| Pilot | Mean visual | Lower 95% | Nonzero reward gain | Termination gain |
|---|---:|---:|---:|---:|
| Original rehearsal | −.000637 | −.001612 | +.17046 | +.54930 |
| Recomputed 49 | +.000223 | −.000919 | +.17339 | +.61419 |
| Recalibrate loss only | +.000186 | −.000880 | +.16482 | +.59850 |
| Quarter rate only | −.000094 | −.001198 | +.16625 | +.60234 |

Relative to the fixed pilot the refreshed head gained +.0649 [.0367, .1001] on termination. Its visual difference was +.00086 [−.00002, +.00175]. Compared to the incumbent, termination was +.0078 [−.0069,+.0236] and nonzero rewards +.0084 [+.0018,+.0150]. In the smaller CPU replay of the independent 192 DEV episodes, the refreshed versus fixed termination difference was +.0578 [−.0014,+.1366]. Nonzero reward gain over the incumbent did not replicate there. Quarter rate improved termination versus the matched control +.0530 [.0292,+.0824] but left its joint difference against the incumbent unresolved.

The visual measurement is imprecise at the chosen margin. The three random-pair visual means for v3521 were −.001757, +.001311 and +.000785. For v6021 they were −.000035, +.001169 and +.000650. An approximate variance decomposition uses the within-game variance across the three paired draws divided by three, relative to variance of game means. For v3521 and v6021 this accounts for about 76% and 93% respectively. These estimates from only three pairs are noisy. The estimated standard errors across games (.00065 and .00052) exceed the margin. The guard is doing the predeclared statistical job but an inconclusive result is common even for a near-neutral eye.

**For review.** Keep the current weights. Score the incumbent on the current world and compare challengers directly against it as well as uniform. Predeclare a second independent confirmation panel or a sequentially valid uncertainty procedure with a fixed maximum budget for borderline cases. Avoid repeatedly trying more random draws until one passes. Reducing eye update size is the simplest next stability control. Reusing old labels unchanged is a poor rehearsal strategy, but refreshing every anchor is not yet justified by these qualification results alone.

[Fixed](monitor_fixed_13519.json) · [Refresh](monitor_new_13519.json) · [Scale](monitor_scale_13519.json) · [Slower](monitor_slow_13519.json) · [Refresh minus fixed](new_13519_vs_fixed_13519.json) · [Independent DEV](dev.json) · [Monitor noise](precision.json)
