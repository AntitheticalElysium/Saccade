# Canonical AP1 review of 7acef7bf

The reviewed commit was the checkout HEAD. The canonical world configuration matched the staged four-store configuration field for field except for the output directory and the intentional eye release settings. The look-token head, joint reward-plus-continuation and future-visual targets, ongoing shadow teaching, and real 80% training acquisition are present. Bootstrap scores both teaching targets at 49 locations, and online updates score both at four. A generic temperature-controlled categorical distribution supplies learned looks.

## Launch and checkpoint recovery

I ran the Saccade suite with the GPU enabled. All 95 collected tests passed in 187.55 s. I exercised the proposed systemd invocation with a configuration-only payload. Its interpreter, working directory, and output configuration were correct. The production unit was inactive. Git ignores the sites tree and tracks no files within it. The nested repository I found was sites/saccade-journal.

On the canonical production configuration in a new temporary directory, I took one real optimizer update (1,024 frames), exited and invoked the trainer again on the same directory. The first call exited successfully. The second failed during controller construction because the gaze trace existed without latest.pt. The first durable checkpoint is after the first qualification at 2.56M frames. A service restarted on failure encounters the same guard. Write an atomic startup recovery point before writing the first trace, and separate recovery saves from the release schedule. Preserve the trace offsets and a pending-release marker at release boundaries. The trace guard protects existing data and should stay effective for genuinely unrelated runs.

I also restored the saved update-24 checkpoint into independent objects and copied the longer gaze files into a temporary directory. Configuration and source identity passed validation. Model, Adam state, both eye heads, eye optimizer, scaling, retained examples, counters, and the truncated trace/log prefixes matched the saved state exactly. This checks restoration of those objects; the separately launched original smoke runs were not bitwise identical. Its compare command records equality indicators without asserting numerical or structural acceptance thresholds. [Restore check](checkpoint_restore.json) · [First attempt](early_first.log) · [Restart error](early_retry.log)

## Release population and estimator

The configured monitor split contains 397 episodes and 394 recorded terminations. Of 735 eligible roots, whole-batch truncation retained 720, including 362 interior and 358 ending windows. All 28 episodes too short for the configured warmup and scoring window terminated. The grader uses one visual prediction per window at its last timestep. Therefore 358 of 720 visual targets are terminal frames. The returned visual field pools them with ordinary frames. Near-end windows also provide 1,024 of the 1,863 distinct nonzero nonterminal reward targets. Six draws repeat those targets. The bootstrap resamples episodes, while the reported event count includes the repeats. Score the ordinary visual guard on interior roots and show ending visuals separately. Keep early deaths and any padding exclusions visible in the census. [Panel census](panel.json)

In the committed six-draw neutral control at release seed 1210, the lower bounds were −0.001091 on visual (margin −0.0002) and −0.011576 on changed reward (margin −0.01005). Both fail. At seed 1211 the control passes. Changing the seed also changes interior roots and bootstrap resampling, as well as gaze and diffusion draws. Failing to demonstrate noninferiority under the first seed is consistent with a genuinely neutral policy. Applying that fixed test at every checkpoint can withhold useful or equivalent eyes.

I tested six comparisons using three pairs. Each pair samples two independent gaze tapes and evaluates both assignments to the candidate and uniform arms, with root, warmup, diffusion noise and visual probe held fixed within the pair. Costs six comparisons and yields three distinct probe/noise settings per root in this implementation. This estimator is for a difference of means. Keep independent complete trajectories for tail-frequency audits. The neutral control's five lower bounds were zero. The 5,000-update trained candidate passed all five; lower bounds for visual, changed rewards and termination were +0.000398, +0.003210, and +0.014556, respectively. The neutral run took 178 s and the trained run 177 s. The legacy checkpoint here has no place stores. [Neutral control](legacy_null_397_6_1_0.json) · [Trained control and cohort details](legacy_trained_397_6_1_0.json)

For that trained eye the ordinary visual difference was +0.00564 nats/RGB [95% interval +0.00407,+0.00720], ending visuals −0.00162 [−0.00541,+0.00137], and the pooled difference +0.00203. On positive nonterminal rewards in ending windows, an environment-independent slice, the one-sided lower bound was −0.01862; the two-sided interval includes zero. This is a distinct question from the pooled changed-reward guard. Recovery semantics can remain in offline Craftax diagnosis, and generic signed or TRAIN-frequency reward bins can be logged without new world forward passes. These descriptive slices should not all become gates without power checks.

## Provenance and inference

The source hash includes the new kernels and eye files. The canonical place store reads its frozen location checkpoint and its motion sensor's episode/position tables separately. The provenance dictionary lacks content identities for these new required data dependencies. I changed one position in synthetic sidecars at a fixed path. The integrated displacement changed from one to two cells while run_provenance returned the identical dictionary and validate_resume accepted it. The saved location buffers restore correctly through the model state, but motion input on subsequent training is reloaded from the external files. Pin the location initialization and motion episode/position inputs. [Regression reproduction](sensor_identity.json)

The standard inference-share setting is exercised in the release grader. The stock S1 encoder defaults to uniform gaze unless supplied locations. A complete AP1 S1/deployment path must load the published version and evaluate it with the real record, archive and its own sampled looks. Motor imitation and dreams are subsequent stages.


## What the missing archive changes

The live eye chooses a crop from its physical pre-look pass without a direct archive input; the world teacher constructing the visual label during training uses the eligible reads in the historical cache and current/following prediction. qualify passes None to the historical cache and omits both reads at the target. This bypasses the injection entirely. Reward and continuation forecasting use the acquired Mamba state, so they need no archive patch in this test.

I compared both visual scoring paths inside the same grader call using previously trained four-store weights and their corresponding update-60 candidate. I requested the first 128 monitor episodes in manifest order. After eligibility/batch trimming there were 113 interior and 111 ending windows (1,344 total matched scores over six comparisons). For each candidate and baseline tape the reference filled the stores from that arm’s real acquired fixations, motor inputs and sensed positions in the 65-frame window. The paired comparisons used the identical probe and diffusion noise. The probe begins with empty stores at the start of the window, so it measures dependence on local history. A full-episode carry can contain earlier evidence.

| Candidate minus uniform, nats/RGB | Canonical bypass | With four stores |
|---|---:|---:|
| Interior | −0.00177 | −0.00264 |
| Ending | −0.00200 | −0.00240 |
| Pooled | −0.00188 | −0.00252 |

The change in the pooled score was −0.00064 [−0.00234,+0.00099], compared with a configured margin of 0.0002. The visual guard failed both ways on this panel. This example establishes a different evaluated computation and a changed point estimate; it does not establish a systematic penalty or a reversed verdict. It took 141 s to evaluate both paths jointly on the subset. Grade with each policy’s causal archive or retain the bypass as a separately labelled diagnostic. [Paired archive results](four_trained_128_6_1_1.json) · [Grader instrumentation](grade.py)

## Configuration choices

A checkpoint-only refresh gives a clear decision cadence. There can be 625 teaching packets, or 2,500 candidate optimizer steps, between checks. A failed candidate currently leaves the previous serving head active at 80% even if the new world has changed. This is the documented retention rule; the previous release certifies that head against the previous world. If the desired guarantee is non-harm on the current world, score the incumbent on failure before deciding which head to serve.

In the saved smoke, the first update number whose gradient norm differs between the two first-pass logs is 28 (4.32e−6 relative), before the intentional stop at 30. Keeping only the **last** row per update replaces the first segment's rows 25–30 with the resumed segment's replay. The direct restoration checks above are a better test of the serialization contract; attribution of every later numerical difference to a particular PyTorch kernel requires a separate controlled comparison.

## Adverse control and timing

I negated the trained look head’s two output scores in a diagnostic copy. On the first 96 monitor episodes at six reciprocal comparisons per root, the release rejected this inverted policy on visual, nonzero reward and termination. The one-sided lower bounds were −0.00558, −0.02798 and −0.02372, respectively. The exactly neutral head cancels by design; this adverse control and the genuine trained head verify that the estimator can differentiate unequal policies. They are three calibration points, and do not establish power for every approximately neutral or harmful head. [Adverse control](legacy_inverted_96_6_1_0.json)

With a previously trained four-store world and active 80% eye, I ran the canonical production configuration across its 64→256 chunk transition twice, toggling the optional detached eye weight cache. The two timings started from the same staged weights, RNG, data, and eye state. Each timed arm had eight short and five long updates. The first update at each shape was excluded, leaving seven and four samples. Cadence, losses, normalizations and label budget matched the canonical trainer; release and monitor time were excluded. Peak allocation was 3.59 GiB for canonical and 3.62 GiB with the optional cache.

| Per update | Canonical | With optional cache |
|---|---:|---:|
| 16 × 64 | 2.237 s | 2.181 s |
| 16 × 256 | 8.726 s | 8.654 s |
| Projection across 25.6M frames | 15.34 h | 15.09 h |

At these means the cache saves about 15 minutes. Its precise effect is uncertain with one timing pair. Adding ten releases at 173 s and ten previously measured monitors at 170 s gives roughly 16 h 18 min for the current canonical path, before startup, qualification changes and ordinary runtime variation. The number is a projection, not an end-to-end timed AP1 run. The choice to omit the cache is reasonable. [Canonical timing](timing_canonical.json) · [Cached timing](timing_cached.json) · [GPU test suite](test_suite.log)

All production code remained at the reviewed commit. The GPU jobs were restricted to the test suite, review measurements, and temporary training directories. The first archive diagnostic attempt used a zero-length carry prefix and failed; the completed test pads eight invalid context slots and uses the supported eight-step carry contract. The first synthetic timing fixture advertised earlier monitor checkpoints without their files; the completed timing fixture disables monitoring and advertises no prior checkpoints.
