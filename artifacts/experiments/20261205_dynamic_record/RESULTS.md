# Train for the newest record-write error inside AP1

The deployment loop keeps its existing emitted frame, observation outcome, Mamba update and S4 record. During real AP1 training only, the denoiser sometimes reads the record with its newest contribution replaced by the model's own forecast of that observed frame. The other components still receive the factual observations, and every trained target remains real. Preserving the older contribution exactly was checked against separate explicit scans across continuation, padded frames and episode starts. The two-step paired teacher also passes a causality check with changes in the present and future real observations.

## Half-signal teacher

Continue the mature v2 checkpoint for 128 updates on four 48-frame streams using the real AP1 losses, all model parameters, and the checkpoint's AdamW state. The matched control reads factual records. In the feedback arm the teacher reads a half-signal version of the source frame and factual belief and record. It supplies the replacement on half the eligible reads. The temporal context of that teacher is also at half signal. Actual rollouts use the normal native sampler. Each model warms its own state under the recorded prefix, with common environmental data, fixation and sampling seeds. All reported values use 64 reserved episodes with fresh seeds.

| Model | At 6 updates | At 30 | At 60 | Real-frame tracker within 8 px |
|---|---:|---:|---:|---:|
| Original | 85.9% | 50.0% | 25.0% | 98.1% |
| Clean continuation | 84.4% | 50.0% | 21.9% | 98.1% |
| Newest-write training | 84.4% | 42.2% | 21.9% | 98.0% |

The feedback difference at 60 game updates is −3.1 points [−12.5, +4.7] versus the unchanged checkpoint and 0.0 [−7.8, +7.8] versus clean training. A short integrated continuation with this source-frame denoising teacher fails. Average training G1 was 0.001578 vs 0.001405 under clean reads, a measurement of the change in conditioning difficulty rather than a rollout criterion. [Matched trajectories and paired intervals](run/results.json)

## Paired sampler teacher and independent inference control

Run the same 128-update continuation with two shortcut steps starting at pure noise and using the actual preceding context for each prediction. The emitted coarse observation is the learned teacher's sample, without access to the source target. The comparison reopens the clean continuation from the first fit and measures all four arms concurrently. The unchanged native score replicates at the primary horizon. The clean model gains one hit across the two scoring processes, so every paired contrast uses its concurrent control.

| Model | At 6 updates | At 30 | At 60 |
|---|---:|---:|---:|
| Original | 85.9% | 50.0% | 25.0% |
| Clean continuation | 84.4% | 50.0% | 23.4% |
| Two-step newest-write training | 84.4% | 45.3% | 15.6% |
| Most representative of three complete samples | 81.3% | 57.8% | 37.5% |

The two-step teacher gives −9.4 points [−18.8, 0.0] versus native at 60; all three models' factual tracker ceilings are above 97.9%. The dynamic three-sample intervention gives +12.5 points [+1.6, +25.0] in this initial comparison, with lower tracking at the first emitted frame. It uses three draws under one current state and commits the complete joint sample nearest the provisional coarse mean. No training, change to body output, or external state is required. It draws three rather than one full view per step in this implementation. [Concurrent comparison](run/results_paired.json)

### Held-out confirmation of the three-sample intervention

| Panel | Horizon in game updates | Native | Three samples | Paired change, percentage points |
|---|---:|---:|---:|---:|
| 96 FINAL recorded-key starts | 60 | 27.1% | 33.3% | +6.25 [−3.13, +15.63] |
| 64 FINAL recorded held-key turns | 30 | 48.4% | 50.0% | +1.56 [−9.38, +10.94] |
| Same held-turn panel, secondary | 60 | 32.8% | 39.1% | +6.25 [−6.25, +18.75] |

The positive exploratory result does not clear the independent gate or establish a steering fix. First-frame hit rates rise slightly in both confirmation panels. The recorded held-key turn panel verifies response to actual unchanged keys on the game tape. It does not substitute for branching the engine at an identical moment under alternative keys. No sampler or default recipe was updated. [Recorded games](run/results_recorded_medoid.json) · [Held turns](run/results_held_turn_medoid.json)
