# Dream motion on the frozen Stage B checkpoint

The Stage B dream sampler assigns probability to displacements absent from the motion-sense data. Learning the probabilities of the observed outcomes directly improves held-out motion and free dreams. The experiment keeps the existing location code, memory read, denoiser and eye fixed.

## Method

- The source is `20261124_learned_location/run/location_v9b.pt` with the memory read and calibration from `denoiser_2000.pt`. The motion weights match `location_v8b.pt` exactly. Stage A picked seed 2 by validation continuous negative log likelihood.
- Fit an action-conditioned categorical head with the same input and hidden dimensions as the MDN, on TRAIN episodes 0–169. For each command, its possible displacements are the distinct two-axis increments in the motion sense on those episodes. Cross-entropy learns the outcome probabilities. One of eight epochs is selected using the likelihood on episodes 170–199, restricted to commands with more than one observed outcome. Sensor labels are used for supervision and for the oracle arm.
- On 120 DEV episodes, evaluate 49,338 one-step transitions and overlapping 16-step paths with real inputs throughout. No DEV transition had a command-displacement pair absent from the fitted support.
- For the matched dream replay, use 24 episodes evenly spaced across those 120, two randomly chosen starts per episode, four draws per start, and 16 steps per draw. Arms share starts, recorded commands and fixations, and random draws for motion, rendering, reward and termination. Motion probabilities can differ between arms. The order of planes and memory operations follows Stage B reading 4. The current action was checked against the next frame’s recorded previous action. Pose error is max-axis distance from the recorded displacement since the start, with a tolerance of 0.495 cells. Terrain agreement uses the 2,080 eligible short-gap cell/draw pairs per arm, pooled across all motion outcomes.

## What fails

The saved dream path samples a mixture component and a continuous offset within it. The validation rule selected seed 2 over seed 1. The selected seed has a better continuous likelihood (−3.71 vs −3.35), but worse sampled 16-step displacement (1.37 versus 0.94 cells, median on the Stage A validation diagnostic).

On DEV real inputs, 13.8% of movement draws land outside both half-cell neighborhoods of the observed command outcomes. The separate shared-draw intervention finds 13.65% outside when sampling the mixture and 13.38% outside when using the sampled component's center, so most invalid draws are already present in the centers. Removing Gaussian spread from the sampled components improves the 16-step pose hit rate from 19.7% to 22.1%. Snapping the original continuous draws to observed outcomes improves it to 27.3% on that same comparison. Snapping does not re-estimate the probability of a blocked move.

## Held-out real inputs

| Motion source | Movement step right | Blocked step right | Pose right at step 16 |
|---|---:|---:|---:|
| Saved Gaussian mixture | 71.3% | 69.6% | 19.8% |
| Snap the same draw to observed support | 73.8% | 79.9% | 28.1% |
| Saved mixture's highest-density component mean | 91.4% | 71.0% | 41.4% |
| Learned categorical sample | 97.6% | 93.9% | 85.4% |
| Learned categorical mode | 98.4% | 95.2% | 90.5% |
| Always move if the command ever moves | 79.4% | 0.0% | 35.7% |

## Matched 16-step dreams

| Motion source | Movement step right | Pose right at step 16 | Short-gap terrain agreement |
|---|---:|---:|---:|
| Saved Gaussian mixture | 64.6% | 10.4% | 75.3% |
| Same mixture with the preceding real view | 68.3% | 16.7% | 76.0% |
| Snap the same Gaussian draw on the dreamed view | 66.6% | 14.6% | 77.5% |
| Learned categorical sample | 87.2% | 59.4% | 88.2% |
| Learned categorical mode | 87.0% | 59.9% | 88.3% |
| Recorded motion oracle | 100.0% | 100.0% | 91.7% |
| Empty memory and saved mixture | 65.1% | 12.0% | 69.4% |

Categorical sample minus saved Gaussian mixture is +49.0 percentage points for step-16 pose (paired episode bootstrap 95% interval +36.5 to +61.5) and +12.9 points for short-gap terrain (+7.8 to +18.3). The sample preserves outcome uncertainty and is the working candidate for dreams. The mode is a diagnostic. These are matches to the recorded trajectory, under fixed commands. A stochastic branch can also produce a valid alternative trajectory.

The per-step movement hit rate must be distinguished from agreement of the integrated pose at a particular horizon. The original reading's reported 37.2% was the latter, pooled over horizons and two experiment pairs. Here the raw mixture's pool is 31.4% in the free-motion memory arm of a smaller panel.

## What still fails after changing the sampler

A second replay uses the first 16 of the same 24 episodes, with 32 starts, 128 draws, and 1,024 movement steps per arm (216 blocked). The full categorical model sampling from its generated prior frame gets 87.0% of movement steps, 72.7% of blocked steps, 53.9% of the step-16 poses, and 87.9% short-gap terrain. Feeding that same head the preceding real view gets 97.3%, 93.5%, 78.9%, and 91.4%, respectively. The rest of that branch still runs free. This isolates a residual caused by the input handed to the motion head.

The same head assigns the correct blocked outcome a mean probability of 93.2% from real inputs and 72.9% from generated inputs even under oracle displacements. Corresponding probabilities for successful moves are 98.3% and 92.0%. Drift therefore explains only part of the missing collision evidence. A candidate trained with additive noise and only the 24 central cells selected by the learned camera had better real-input validation likelihood (0.045 vs 0.061) but essentially unchanged dream movement and terrain accuracy (86.9% and 88.0%). It scored 57.0% at step 16 on this smaller replay, against 53.9% for the full categorical head.

There is also evidence that the generated frame can disagree with the displacement used to read and write memory. A verifier compares the two feasible camera shifts using only adjacent visual tokens and the learned camera alignment. It reads the recorded shift correctly for 99.6% of the corresponding real pairs. On dreams with oracle motion, it agrees with the forced shift on 89.1% of movement steps and 79.2% of blocked steps. On dreams with the categorical head free, it agrees with that head’s chosen displacement on 97.9% of movement steps. Visual verification on generated inputs can itself fail, so these are agreement measurements and do not assign every mismatch to the renderer.

## Decision

Use the categorical sample in Classic dreams. This estimates outcomes from the same sensor already used for the old head, and retains blocking uncertainty. The prototype scopes the finite support to the current embodiment. It is not a universal discretization for robots. Select a motion model on held-out outcome probabilities and cumulative pose under the actual dream sampler.

For the remaining error, test conditioning the physical prediction explicitly on the same sampled displacement used by the location update, scene read and branch write. The command stays a separate input because a blocked command can still turn the body. Treat this as a proposal for a controlled world-model experiment. The current denoiser receives the displacement only indirectly in the addresses passed to the memory read. The confirmed fix above used frozen world weights, did not change the world’s normal entry points, and did not train the awake tracking or relocalization gates against the new prior.

## Reproducing the diagnostics

The archive contains the exact probe programs and the per-draw summary inputs. From the repository root, unpack the archive under a scratch directory. Run the following on the saved checkpoints. Both dream probes use the same GPU and were run serially for the final results.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu
export PYTHONDONTWRITEBYTECODE=1 MAMBA_DETERMINISTIC=1
export LOC_PARTS="$PWD/artifacts/experiments/20261124_learned_location/run/location_v9b.pt"
LOC_DEVICE=cuda .venv/bin/python "$probe_dir/saccade_motion_probe.py"
LOC_DEVICE=cpu .venv/bin/python "$probe_dir/saccade_mdn_mechanism.py"
LOC_DEVICE=cuda .venv/bin/python "$probe_dir/saccade_dream_probe.py"
.venv/bin/python "$probe_dir/saccade_motion_summary.py"
LOC_DEVICE=cpu .venv/bin/python "$probe_dir/saccade_motion_local.py"
LOC_DEVICE=cuda .venv/bin/python "$probe_dir/saccade_dream_collision.py"
.venv/bin/python "$probe_dir/saccade_collision_summary.py"
```

Set `probe_dir` to the directory containing the extracted programs. Probe output goes to `/tmp/saccade_motion_audit`. The real-token probe's global support count was independently checked against command-conditioned support by the mechanism probe. The first rollout smoke needed a diagnostic conversion fix, and the collision probe ran out of GPU memory when attempted alongside the main replay. The reported runs completed after those corrections.
