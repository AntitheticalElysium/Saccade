# Pac-Man rollout failure: causal state split

## Where the error is amplified

Forty new DEV games, excluding the prior horizon panel, with valid visible player trajectories. Each condition emits and scores its own sampled view. It intervenes only on the input committed after that emission. Commands, crop coordinates, seed and archived initial state are common. The unmodified trajectory was bit-equal across repeated harnesses.

| Carried intervention | Within 8 px at 30 game updates | At 60 updates |
|---|---:|---:|
| Native self-feeding | 62.5% | 30.0% |
| Real reward and termination | 65.0% | 30.0% |
| Expected outcome embedding | 62.5% | 30.0% |
| Real fine crop only | 62.5% | 27.5% |
| Real temporal cache payload only | 62.5% | 30.0% |
| Real coarse input to belief and record | 85.0% | 90.0% |
| Real coarse input to the spatial record alone | 85.0% | 90.0% |
| Real coarse input to belief alone | 65.0% | 30.0% |
| Give the real record only to the denoiser | 85.0% | 90.0% |
| Give the real record only to Mamba | 62.5% | 30.0% |

The primary rescue is +60 points [+45, +75] at 60 updates. Correcting only the real or sampled player's current grid cells in the carried observation recovered 87.5% at 60 updates. Correcting the other cells gave 50%. This implicates accumulated errors about local moving content. The geometric mask is an oracle intervention for localization. The record's direct conditioning into the denoiser is sufficient to transmit the failure. Supplying the real record to Mamba recovers none of the 60-update deficit on this panel. The experiment measures stable play. Death, reset and energizer transitions have separate failure modes to test.

Coarse output constraint EDA: in inverse-tanh space, mean token channel standard deviation is about 0.982 for native and real percepts. The native mean absolute channel mean is about 0.0011 (real about 2e-8). World-token MSE grows from .0056 to .0655 over these ten steps. Exact inverse-tanh manifold reprojection changed 30% to 32.5% and did not solve the failure. Eight steps rose to 35%, and noisier cache writes remained 30%. The inference-only freeze, natural record decay and 0.25 generated write produced 5%, 2.5% and 0% respectively. Withholding all writes or making the record weaker removes useful dynamic evidence from this trained model.

[Carry grafts](run/grafts.json) · [State and spatial split](run/state_split.json) · [Consumer split and inference controls](run/record_control.json)

At 60 updates, 23 of the 28 native misses still contain a detected Pac-Man in the wrong place. Five are missing detections. With the real record supplied only to the denoiser, 28 of 31 starts with an observed turn and 8 of 9 without one stay within 8 px. Native counts are 9 of 31 and 3 of 9 respectively. The nine no-turn examples establish that the instability can affect straight travel. They are too few to compare effect sizes by stratum. [Turn and visibility EDA](run/error_eda.json)

Across 102,166 v2 DEV play transitions, 19% fall in a tile-and-incoming-direction context with at most one common command in the training split. This share is 52% in v1. A command counts as common at 32 training examples and 5% of its context. Restrict to observed turns and the same comparison is 10.1% versus 9.7%, with 39.5% versus 34.2% having at least three common commands. This coarse grouping establishes coverage by tile and direction. Exact action response can also depend on the within-tile phase, previous input and other game state. [Key context coverage](run/key_context_eda.json) · [Prior action and horizon audit](../20261205_pacman_dynamics_audit/RESULTS.md)

## Dreamer 4 and AP1

The archived AP1 design treats P2 as contingent: the world continues to learn from real experience, and teacher-forced success alone does not establish stability on model outputs. Dreamer 4 trains its dynamics on real videos through individually corrupted tokens and x-prediction. Its transformer conditions on those tokens and actions. It does not describe this additional clean-observation S4D record as a conditioning route. It also applies an inference-time context corruption for imperfect generations. The paper's stated context parameter wording is internally ambiguous relative to its signal convention; no exact noise level is inferred from it here. The local Saccade code explicitly commits a noisy past frame but updates the spatial record from the uncorrupted generated percept.

The experiment therefore identifies a feedback path specific to this implementation. It does not prove that all one-step models need explicit rollout training or that our old multi-stage P2 protocol is necessary. The next tested repair changes the reader of that one path and keeps real targets and the existing phase structure.

For the fixed recurrence, the contribution of one write error after another ten observations is multiplied, mode by mode, by the magnitude of the bilinear pole to the tenth power. With 32 modes and `dt=0.03125`, the range is 0.855–0.954. Errors that persist in subsequent writes can therefore accumulate inside the same rollout. Those numbers describe the S4 state. The causal swap, rather than the pole calculation, measures how much the learned denoiser uses the erroneous state.

[Local AP1 design](../../../saccade/design/AGENT.md) · [Dreamer 4, §3.2](https://arxiv.org/html/2509.24527v1#S3.SS2) · [Diffusion Forcing, §3.1](https://arxiv.org/html/2407.01392v2)

## First narrow repair

Use the frozen model's one-step predictions from factual histories as a corruption of the record input during fitting. Supervise the existing per-cell record reader against the feature projection of the real same-history record and retain a clean-input anchor. All other weights and the teacher targets remain fixed. This reduces held-out paired record-feature MSE by 6.9%. On 64 independent held-out games, native hit rate at 60 game updates is 35.9%, and the adapted reader is 32.8%, paired difference −3.1 points [−9.4, +3.1]. The clean fitting control reproduces the native run. Matching internal projection features does not give an operational fix. No canonical route or sampling config was changed. [Independent repair test](run/record_fit.json)

## Fit the world objective directly

With the same one-step corruption construction, train the existing reader against real next-token targets under Saccade's native shortcut noise weighting. After 320 updates, the clean-record continuation drops from 35.9% to 23.4% at 60 updates (−12.5 points [−23.4, −3.1]). The generated-record continuation gives 21.9% (−14.1 points [−26.6, −1.6]). Training loss alone gives no basis to adopt this change. [Matched reader-only fine-tune](run/record_predict.json)

To expose the actual feedback path, collect training records from autoregressive coarse proposals with a generated spatial record and factual belief and cache. Train the reader and first spatial block for 240 matched steps at `1e-5` against real next-token targets, alternating clean and perturbed records in the experimental arm. On the same 64 held-out v2 games, the native score is 35.9%. Clean continuation reaches 31.3% (−4.7 points [−12.5, +3.1]) and perturbation reaches 6.3% (−29.7 points [−40.6, −18.8], or −25.0 points [−37.5, −14.1] versus clean). A narrower training fit can make the actual feedback response worse. A preliminary attempt loaded the default v1 world and stopped at the panel check. It contributes no result. The v2 rerun records its world/corpus pin and matches the saved independent native control. [Closed-record exposure](run/record_exposure.json)

## Clean estimate from the existing context pass

The temporal write already computes a clean prediction of the emitted view. Use its coarse estimate for the record consumed by the denoiser, while preserving the original current-frame output and Mamba's original update. This adds no denoising forwards and maintains a second record copy. The original 40 starts improve from 30% to 40% at 60 game updates, paired +10.0 points [+2.5, +20.0]. On the independent 96 FINAL starts at the same horizon, the estimate gives 27.1% versus native 30.2%, −3.1 points [−9.4, +3.1]. On the held-key turn panel of 64 FINAL starts, the 30-update scores are 48.4% versus 51.6%, −3.1 points [−9.4, +3.1]. The held-key panel uses recorded intervals with a constant actual key and an observed turn. The apparently positive writer does not replicate and remains an experiment. [Initial panel](run/context_write.json) · [Independent confirmation](run/context_confirm.json)

## Existing diffusion noise in record training

Apply the configured `7/8` signal coefficient to actual encoded coarse views before the alternate record update. Both continuations fit all denoiser parameters on real next-frame targets, with the same frozen perception, factual warm caches and 240 update budget. At 60 game updates, the unchanged world gives 35.9%. The clean continuation gives 21.9%, the noise-trained continuation with ordinary writes 18.8%, and the noise-trained continuation with the noisy write 14.1%. None beats the unchanged world or clears the matched continuation. Native visibility and every within-eight-pixel decision match the preceding 64-game test. Exact distances vary by up to 2.73 px across those runs, so the primary paired comparisons use the concurrent native arm. This tests a short warm continuation. Joint training of the encoder, temporal context and record from the outset remains untested. No change was put into the production sampler. [Real-target record noise](run/record_diffusion.json)
