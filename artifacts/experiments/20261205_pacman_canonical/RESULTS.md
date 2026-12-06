# Exact held-key Pac-Man and a split-history model

## An engine-backed held-key judge

The old endpoint test used an approximate movement rule. This test reconstructs each engine start with the pinned v2 executable and exact seed, then replays its recorded controls. Branch at the same frame under each actual held key. On 96 factual starts, all score, lives, level and game-mode readings agree with the archive. Engine-vs-image-read position error is 0.5 px median and 1.5 px at the 99th percentile, with a large rare detection error. Exclude any trajectory with more than 3 px of factual discrepancy. The candidate bank has 89 eligible anchor windows with at least one effective command. The measured comparison samples one anchor per episode, giving 47 independent games. Select the held command by ground-truth endpoint separation from release. The median separation at 30 game updates is 37 px. [Engine parity](run/engine_report.json)

The unchanged AP1-P v2 model tracks within 8 px of the true held-key trajectory on 29.8% of starts at 30 updates and 17.0% at 60. At 30 updates, giving no key puts only 2.1% within 8 px of the held-key target. The paired key effect is +27.7 points [14.9, 40.4]. The keyed prediction lands nearer the keyed branch than the released branch on 59.6% of starts at 30 updates. This shows actual command use with a substantial remaining endpoint error. [Exact held-key baseline](run/held_baseline.json)

On 46 starts with a usable surrogate, the same predictions score 15.2% at 30 updates against the approximation and 30.4% against the actual engine. The approximation rejects seven correct predictions on this common cohort. Only three of the 47 selected interventions agree with the corpus command for the first five transitions. This is a deliberately action-sensitive panel that probes genuine changes to what was logged. It does not estimate action coverage across the whole dataset. [Surrogate comparison](run/exact_judge_eda.json)

## Which part is shared with Craftax

The archived matched Craftax interventions isolate the same denoiser route. Correcting just the denoiser's read of the record adds 0.433 mobs per frame at step 16 versus free-running 0.55 per frame. Correcting only Mamba's record read adds 0.011. The Craftax world also has excess mob deletion on the first generated frame from a real history. Its resource clocks are drawn from the spatial record and several survive self-feeding well. The qualified inference is a shared failure in the mutable record route for moving objects, with task-specific first-step and clock effects. [Craftax route split](../20261119_s2/RESULTS.md) · [Clock and first-step evidence](../20261120_switching_dissection/RESULTS.md)

The first record-read projection amplifies recent writes in both checkpoints. The mean Frobenius norm of the linear impulse response at ages 1–4 versus ages 5–32 is 5.78× in Pac-Man and 4.62× in P1.5 Craftax. The calculation composes the existing spectrum and write coefficient with the first learned projection. It does not measure the rest of the denoiser or imply those effect sizes in behavior. [Response by age](run/record_projection_eda.json)

## Architecture being tested

For recent window length `W`, decompose the linear record at query time into its older state aged by `A**W` and the newest `W` writes. The denoiser receives the older state. Its temporal attention owns explicit access to the recent views, with the ordinary noise-aware interface. Appearance latents from those frames still update the full spatial record and Mamba. This removes one direct recent input bypass without adding a component or switching the record off. Stacked temporal attention can still carry older information. The matched warm continuation tests adaptation to the different division of work. The default AP1 recipe stays unchanged.

## Held-key oracle versus the warm architecture change

In the oracle arms, the model has already emitted its scored frame when the true branch observation is available. The intervention only changes conditioning of the next prediction. Actual branch videos match all recaptured engine state fields. At the same start, the prescribed held command stays fixed for the full horizon. An entire real-history refresh feeds its own branch's observations, actual rewards and termination to the cache, record and Mamba.

| Condition | Within 8 px at 6 updates | At 30 | At 60 |
|---|---:|---:|---:|
| Native | 78.7% | 29.8% | 17.0% |
| Correct only newest generated write in the denoiser's record | 78.7% | **85.1%** | **87.2%** |
| Refresh all conditioning from the actual engine | 78.7% | **85.1%** | **85.1%** |
| Clean, matched 400-update continuation | 76.6% | 27.7% | 8.5% |
| Older-only, matched 400-update continuation | 4.3% | 4.3% | 0.0% |

At 30 updates the newest-write oracle adds 55.3 points [40.4, 70.2]. At 60 it adds 70.2 [57.4, 83.0]. That intervention suffices to reproduce the full real-history ceiling in this exact held-turn panel. Stripping the recent reads from a mature checkpoint is a different intervention. The warm training comparison loses 23.4 points [−38.3, −8.5] versus clean at 30, with factual tracker hit rates above 97.6% in all arms. The split's first-frame failure rules out this warm swap and leaves the from-scratch architecture untested. [Exact oracle](run/held_oracle.json) · [Matched history split](run/held_final.json)

## Craftax age intervention

On 128 archived starts with two model futures each and matching first generated frames, correct different ages of record contributions at the denoiser only. At step 16 the number of mobs per living frame is 0.546 native, 1.043 with the newest write corrected, 0.518 with only older writes corrected, and 1.043 with the full record corrected. The newest-only gain is +0.497 mobs per living frame with a clustered interval of [+0.327, +0.671]. This reproduces the age-specific feedback problem across domains. It leaves the first-frame fade and the separate clock guard in scope. [Craftax age intervention](run/craftax_age.json)

## Verified branch training data

The TRAIN-only engine survey finds effective alternative endpoints on 124 of 128 starts, with 367 alternatives at least 16 px from the held recorded command after 30 updates. Engine replay agrees with the archived state fields for all 128 starts. The paired stores contain 114 true alternate-view trajectories and their recorded controls, with matching 48-frame prefixes and 6,498 transitions per store. Every factual continuation reproduces the archived score, lives, level and game-state sequence. The exact held-out test games are separate. [Action coverage](run/train_forks_report.json)

## Share the newest uncertain observation

Apply the ordinary context noise to the newest S4 contribution exactly once. The newest record read and the temporal cache receive the same noisy coarse evidence. Older contributions and Mamba still use the normal record. The shortcut flow and bootstrap teacher passes each use the newest term from their actual temporal inputs. The implementation adds no inference denoiser pass. The same representation shift is used in warmup, training and generation. Unit checks cover causal source alignment, episode boundaries and both shortcut teachers.

After 400 warm updates, the coupled arm scores 44.7%, 12.8%, and 8.5% at 6, 30, and 60 game updates. The existing matched clean continuation scores 76.6%, 27.7%, and 8.5%. At 30 updates the difference is −14.9 points [−27.7, −2.1] versus clean. The factual tracker still gives 97.8% within 8 px. Sharing uncertainty removes less useful evidence than discarding the recent record altogether. Neither change can be installed by this short continuation of the mature checkpoint. [Coupled warm result](run/held_coupled_final.json)

## Training on exact alternate actions

After 128 matched updates with the same prefixes, the alternate-action arm tracks 38.3% of held commands at 30 updates, versus 34.0% for the factual continuation. The paired data effect is +4.3 points [−4.3, +12.8]. At 60 updates the alternate-action arm scores 17.0% against 21.3% for the matched continuation. The unchanged world scores 29.8% and 17.0% at those horizons. Every factual reader is above 97.7% within 8 px. This initial dose of real action branches leaves the long feedback defect in place. It does not establish whether a larger branch corpus would improve one-step control. [Matched action-data results](run/held_fork_final.json)

## Newest-only run preserved

The newest-only recipe completed its trainer smoke and began from initialization. Its current correction expired as a frame became the second-newest observation. Following inspection, stop it with the complete 1.28M-frame checkpoint, update 1,250. Keep the run directory and the exact six source files named by the checkpoint provenance. No held-key performance conclusion was made at that training stage. [Saved comparison provenance](run/coupled_scratch/source_at_checkpoint_01/provenance.json) · [Stopped run](run/coupled_scratch_train.log)

## Persistent shared context from initialization

The denoiser's record now advances a separate S4 state with the same committed noisy observations used by temporal attention. The raw record remains the input to Mamba. Training carries the actual noisy prefix tokens and both record states into the next chunk. Denoising and the two bootstrap teachers query that same fixed-signal context at their original target noise levels. The training path adds a context stream, and the sampling path reuses the existing context pass. This tests the joint history contract rather than timing a clean ablation of the lifetime change under the old training inputs.

Validation includes a causal comparison to the existing noisy-past estimator and streaming steps, backpropagation into past context keys, exact reuse of committed tokens across overlapping chunks, and ordinary episode resets. The real GPU smoke saves and resumes after two 64-step updates, then completes a 256-step update, the matching training monitor, and a two-start exact-engine rollout. The GPU peak is 3.03 GiB. The CPU Saccade suite passes 88 tests with eight skipped. [Trainer and resume smoke](run/persistent_scratch_smoke.log) · [Rollout integration smoke](run/persistent_rollout_smoke.log)

The same-seed fresh run stops at the 6.4M-frame midpoint and then runs the 47-game exact held-key comparison against native `ckpt_05`, with separately fitted factual readers. The midpoint is the next decision. Neither this launch nor the smoke is a behavioral release. [Live persistent run](run/persistent_scratch_train.log)
