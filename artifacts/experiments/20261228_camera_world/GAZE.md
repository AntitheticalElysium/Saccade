# Active sensor price

The first sensor experiment used a fixed look tape. This extension asks what it costs to run the same movement and moment queries in the causal acquisition pass. Include 16 streams, 12 current surfaces, 2,048 samples from the shared store and all three Mamba reads. Keep a live 80% mixture for costing even if the real run might stay in shadow. Per-layer probe inputs are a diagnostic, not a closed-loop active eye.

One detail matters. The batched location estimator linearizes round k about the trajectory found by round k−1. A live agent therefore has to advance **each** of those trajectories from the estimate it held at the previous time, up to the 64-step publication. Advancing all iterations from the same just-updated posterior can give a different answer from training.

- Verify each sequential read against the full block for real surface observations, with and without resets and with varying activation. Compare the literal and fused inference code using the same data and poses. Keep the actual movement sensor and the visible view distinct.
- Exercise acquisition on actual streams at real hidden states. Compare observed gaze, movement estimates, and committed posterior for repeated acquisition on the same model. Use an independent controller and disposable graph, never a production tape.
- The output of the visibility comparison is available after the observation. Retain the forecast uncertainty separately. Exclude a version that mixes worlds or allows future changes to move the old forecast.
- Do not apply a discount for skipping the candidate release, a teacher path, or cheaper pressure on the network. Price any remaining integration gaps separately. The live estimate should refine the extra cost, not be counted a second time on top of the existing active-eye charge.

## From isolated price to the whole clock

Use the full 16 streams. Price five parts separately. 768 short updates wait for teaching, 1,732 short updates in shadow teach from a uniform tape, 2,500 later short updates use active acquisition, and 7,500 short plus 3,125 long updates train also with the bootstrap terms. Include ten 48-maze policy comparisons with an incumbent, six draws each, ten full monitors, checkpoints, initialization and the 49-alternative warm fit. These are operating estimates for an 80% served eye from the first release. Do not rely on failed promotions.

Compare a faster RGB input and scheduling independent memory requests in decreasing list size. Compare the optional retained MLP result, keeping it only if the memory and time are acceptable. Report active times including a second sample from a different portion of the corpus and whether a 5% slowdown fits. Keep the result of a slower variant. Always distinguish measured-geometry staging, estimated-geometry test, release method, and any additional calibration or learning steps.

The input test compares every field and the random stream through 26 chunks of different lengths, deliberately forcing a reshuffle and a restore. The initial implementation used the wrong padding episode id. The equality check rejected it, and now passes after restoring that field's original zero. The spatial scheduling screen considered 16 positions together, single-position priorities and two discretizations. Select by total forward and derivative time on the dense case. Validate on full updates and numerics before adopting.

### Recovery with a camera

As a separate release prerequisite, exercise an interruption of the **same** process trajectory. Save the learned pose, covariance, measured reference, publication history, unsmoothed observations, stored positions and all eye state in addition to the usual learner, carry, data queues and random generators. Resume in a new process with independent CUDA graphs. Check hashes on load before doing another update. Include the real step from 64 to 256 observations, a world reset, eye traces, the optimizer and the following compaction. Compare the resulting state including both policy networks against the uninterrupted branch. If they differ, inspect differences before judging. Do this on the camera that has both a learner and an active eye, with 16 actual streams, inside a private directory. This cannot qualify a different confidence controller.

### Did the two calls experience the same place?

A fused one-observation operator agreeing with another step operator does not test equivalence with the training path. Compare pose, covariance, forecast pose and uncertainty through the real active acquisition on all 16 lanes, with the same sample indices used by each microbatch. Use a trained camera, a served head for coverage, learning and actual memory turnover. Include both lengths, resets and 64-step publication boundaries. Inspect any systematic drift, maximum position differences larger than 2 cm and mismatch in available sources. The current estimate can depend on a learned cue but it cannot be allowed to use another Mamba round as an additional independent observation.
