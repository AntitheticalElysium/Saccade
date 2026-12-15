# AP1 fast path on the trained four-store world

## Fork and training

Both arms start from `20261202_t3_shared_stores/run/main/model_3000.pt`, mapped to the canonical four-store trainer by `20261203_place_canonical/parity.py`. This checkpoint includes the trained keys, writes, decoders and eight nonzero read gates. The model includes the learned location scaffold, the spatial record, six-layer Mamba-3, eight denoiser layers and the physical, glimpse and lighting percepts. Training uses the `shadow_candidate.yaml` preflight settings, including `past_glimpses`, and the experimental look-token head with joint-outcome site sampling. Both forks load the same `run/warm.pt` gaze head, scaling statistics, replay and head optimizer. Its training comprised 608 dense 49-location labels and 700 gradient steps.

`trained_memory.py` stages the same weights, RNG, fresh world AdamW, initially empty episode states and 16-stream schedule at 12,750,848 frames, 49,152 frames before the 12.8M curriculum transition. The seed controls the whole TRAIN stream, with 7,672 eligible episodes, held actions and reward labels. Each arm takes 48 updates at 16 × 64 and 12 updates at 16 × 256, crosses the real LR and shortcut schedules, and trains the world, four stores and eye jointly on 98,304 emitted frames. Gradient accumulation matches the production recipe, twice at 64 and eight times at 256. The optimized arm installs exactly `speed.install()`.

At each real observation the probabilistic policy assigns 80% mixture weight to the learned distribution. The teacher labels its ordinary 16 sites per 4,096 emitted frames, using the same four sampled alternatives for both joint-outcome and future-visual credit at each site. Bootstrap had scored all 49 for both targets. Both arms refresh the serving eye from the trained candidate after relative updates 16, 32 and 48. This cadence exercises a genuinely co-evolving acquisition policy on a short fork. Full eye state and trained world weights are saved separately. The mid-schedule initialization uses a fresh world optimizer because the T3 source checkpoint supplies model weights only. Bootstrap-head fitting, real checkpoint promotion, background qualification, actor training and development of a world from scratch lie outside these 60 updates.

## What the quality test measures

Each model sees the same 48 randomly drawn, distinct DEV games with at least 256 frames. We warm on the first 64 factual observations and score eight fixed request times in each subsequent 64-frame chunk through frame 255. That gives 1,152 requests per model. The eight-frame observation prefix, actions and motion are factual. The four matched target noise levels are 0, 2, 4 and 6 out of 8 with the original loss ramp. The main read comparison uses native inference for both arms, including the memory writer. A separate same-weight optimized inference pass isolates effects at readout.

The intact arm uses the actual learned reads and drift-free sensed motion on the same observed history. Empty substitutes the store's own learned prior at every frame in the query window. The stored episode states and writer, prediction target, fixation and noise are shared within a pair. This intervention estimates the information used by the denoiser's read. It does not erase history from Mamba or require learning a separate empty-memory world.

The old T3 simulator label tables identify archived map cells, including archived cells seen from a previously written target pose and from a shifted pose, plus previous, recent, and genuinely new in-bounds cells. We record both each model's own target and the target latent from the starting encoder to keep encoder drift visible. Ratios in `report*.json` pool squared error and use 6,000 paired bootstrap resamplings of the 48 **episodes**. Each observed episode contributes its full set of noise levels and cells to each resampling.

Two fixation conditions use the same episodes. The uniform tape is held fixed across policies. For `acquired100`, the initial trained world with its warmed head acquires all 12,288 real observations at 100% learned mixture, including the previous fixations' effects on the belief, history and record. Each continuation replays that exact tape. This isolates memory and denoiser quality at identical real gaze histories. It does not replay self-generated worlds or compare individually reacquired paths of the two final heads.

The experiment and driver are `trained_memory.py` and `trained_memory_run.sh`. Paired data, timing series and checkpoint hashes are in `run/trained_memory`. All stages are separate processes, so the speed installation cannot leak into a native evaluation. No canonical source file is modified by the experiment.

## First paired fork

| At fixed 80% learned acquisition | Native | Optimized |
|---|---:|---:|
| 16 streams × 64, 47 warm updates | 3.372 s | 2.226 s |
| 16 streams × 256, 11 warm updates | 13.035 s | 8.574 s |
| Full 60-update wall time | 319.85 s | 211.45 s |
| Peak allocated GPU memory | 3.80 GiB | 3.62 GiB |
| 12,500 short + 3,125 long training updates | 23.02 h | 15.17 h |
| Including ten previously measured 170.18-second monitors | 23.50 h | 15.64 h |

The last two rows are extrapolations for 25.6M frames on the 6 GB laptop RTX 3060. The first update of each shape is omitted only from the warm rates. We charged steady-state teaching and active gaze throughout. Dense eye bootstrap, release evaluation, saving, startup and any motor phase are additional. The optimized path reduces measured training time by 34.1%.

Each optimizer updated all 56 trainable memory tensors, including all four stores' key/value/weight maps and all eight read projections and gates. The three location buffers stayed bit-identical. The eye trained on 384 additional labelled sites and took 96 further head updates. Its trained candidate progressed from version 1 to 25. Versions 5, 9 and 13 were served after successive refreshes. The two runs saw the same underlying episode and time at all 98,304 sites. Their sampled crops were identical for the first 1,024 frames, differed on 39.88% across training, and differed on 49.0% of the final 49,152 frames after the third head refresh. This makes the final checkpoint a test of coupled training as well as numerical arithmetic.

| Common uniform tape, lower error is better | Count | Initial memory vs empty | Native memory vs empty | Optimized memory vs empty | Optimized vs native on the same initial target |
|---|---:|---:|---:|---:|---:|
| Whole percept | 1,152 requests | −6.28% | −6.28% | −6.23% | +0.96% [+0.61, +1.33] |
| Archived | 1,485 cells | −56.13% | −56.17% | −55.57% | +1.73% [+0.84, +2.71] |
| Archived, previously written pose | 658 | −61.50% | −60.60% | −59.61% | +1.74% [+0.29, +3.37] |
| Archived, shifted pose | 827 | −51.32% | −52.22% | −52.06% | +1.72% [+0.62, +3.00] |
| Genuinely new | 1,977 | +0.84% | +0.27% | +0.31% | +0.65% [−0.19, +1.49] |

Using each model's own target, the optimized fork's full percept loss was +0.39% [approximately +0.00, +0.78] above native and its archived loss was +1.58% [+0.64, +2.63]. Compared with the starting world, the native fork's full loss rose +2.70% in its own latent coordinates and +6.28% against the common starting encoder. All comparisons share observed frames, real histories and noise. The fast fork retained a large causal memory benefit and had a small adverse difference on this particular trained trajectory. At the same optimized final weights, changing only the inference kernels altered full loss by +0.003% [−0.006, +0.012] and archived loss by +0.013% [−0.020, +0.047].

### Common 100% learned fixation tape

The warmed initial eye sampled every one of the 49 windows across 12,288 observations. Its most frequent window received 7.0%. Initial physical and lighting target tensors reproduced bit-for-bit between this tape and the uniform tape. Glimpse targets differed, as expected. The two final models' memory gains on archived cells were −56.18% (native) and −55.58% (optimized). The corresponding gains on archived cells queried at a shifted pose were −52.13% and −51.93%. Native and optimized added +0.27% and +0.28% error at genuinely new cells, with both intervals including zero. The optimized arm's intact error was +0.73% [+0.49, +1.01] above native on the whole initial-encoder target and +1.73% [+0.90, +2.62] on archived cells. Using each encoder's own target, the full difference was +0.19% [−0.07, +0.48].

The grounded measures use all 9,216 post-warm observed frames. We evaluated paired ordinary trainer heads with their actual pixel and game targets, without using the denoising proxy for these measures. All 48 episodes had a nonzero reward, totaling 627 reward frames. No termination occurs in these long episodes' first 256 frames. These loss terms were emitted as four-episode microbatch averages, so their intervals resample the 12 intact groups.

| Grounded loss, lower is better | Start | Native | Optimized | Optimized vs native |
|---|---:|---:|---:|---:|
| TSP prediction of the real crop's pixels | 0.0012494 | 0.0012559 | 0.0012775 | +1.72% [+1.52, +1.93] |
| Fine crop reconstruction | 0.0009072 | 0.0009115 | 0.0009099 | −0.18% [−0.21, −0.15] |
| One-step reward forecast NLL | 0.09133 | 0.09725 | 0.10119 | +4.06% [+1.99, +6.19] |
| Combined one-to-eight step reward forecast | 0.35487 | 0.36299 | 0.36767 | +1.29% [+0.62, +1.94] |

This run's native shift also appears on external prediction targets. Its TSP error rose 0.52% and its one-step reward forecast rose 6.48% relative to the initial checkpoint. Drift of latent coordinates accounts for only part of the experiment's changes. Comparing stable inference kernels is a different question from comparing the optimization and acquisition trajectories that produce the final checkpoint.

### Each final candidate makes all its own looks

We deployed each final version-25 candidate at unit learned mixture on those same 48 games. Each rolled its own recurrent state, real percept, record and chosen crops from the first frame. The paired uniform random deviates and real game frames were identical. We compared the common initial encoder's coarse and lighting targets across arms. The fine targets correspond to different crops across eyes; a whole-percept comparison would change its target.

The final tapes differed on 67.0% of all 12,288 observations. Native's most sampled window was 17 (15.2%) and optimized's was 44 (11.5%). Both sampled all 49 windows. At these fixations optimized had +1.17% [+0.75, +1.70] higher coarse physical error, +2.18% [+1.27, +3.14] higher archived-cell error and +0.69% [−0.14, +1.51] higher genuinely-new-cell error. The within-arm memory benefit on archived cells was −56.58% native and −55.82% optimized. All results use factual observation streams and cannot establish self-fed dream quality or behavior.

Lighting was sensitive to the continuation. At independently acquired fixations the optimized error against the common lighting target rose +32.1% [+29.3, +35.1] versus native, and +16.3% using the worlds' own lighting targets. At fixed common learned fixations the corresponding results were +32.8% and +16.9%. Absolute lighting error accounts for only 0.007–0.009% of whole-percept squared error. The held-out readout establishes a relative difference in this term; it does not determine whether the worlds render visibly different day/night transitions.

## Second independent paired training seed

We repeated both complete 60-update continuations with TRAIN, stochastic teacher and fixation seed 80963 (first pair 61087). The starting world and warmed eye, 80% share, midpoint curriculum transition, optimizer and release cadence stayed fixed. Evaluation reused the **exact same** 100% learned 48-episode gaze tape, original encoder targets, observed pixels/rewards and paired diffusion noise. All four runs finished. The between-seed change in native full error alone was +6.00% at the common target. Bootstrap intervals in the table are conditional on that trained pair. Two paired seeds do not give a reliable training-seed confidence interval.

| Optimized vs matched native, same 100% DEV tape, lower is better | Seed 61087 | Seed 80963 |
|---|---:|---:|
| Full loss, common starting targets | +0.73% [+0.49, +1.01] | −4.57% [−5.34, −3.82] |
| Full loss, each encoder's own targets | +0.19% [−0.07, +0.48] | +1.39% [+0.82, +1.92] |
| Archived cells, common target | +1.73% [+0.90, +2.62] | −0.19% [−1.75, +1.69] |
| Archived cells, each encoder's own target | +1.59% [+0.70, +2.53] | +2.20% [+0.66, +4.08] |
| Lighting, common target | +32.83% | −5.36% [−8.48, −1.87] |
| Lighting, each encoder's own target | +16.88% [+14.12, +19.62] | +9.56% [+5.56, +13.98] |
| Real crop pixel prediction | +1.72% [+1.52, +1.93] | +0.11% [−0.03, +0.24] |
| Fine crop reconstruction | −0.18% [−0.21, −0.15] | −1.15% [−1.25, −1.06] |
| One-step real reward forecast | +4.06% [+1.99, +6.19] | −3.32% [−6.03, −0.70] |
| Combined reward forecast | +1.29% [+0.62, +1.94] | −1.01% [−1.90, −0.21] |

With seed 80963, intact vs empty reduced archived loss 55.75% native and 55.12% optimized. On archived cells seen under shifted pose the reductions were 51.14% and 50.32%. On genuinely new cells the changes were +0.16% and −0.04%. Native and optimized snapshots sampled different windows on 40.76% of otherwise identical TRAIN frames. The speedup left the main memory benefit intact on both seeds. A cost in the optimized forks' own-encoder archived loss repeated on both seeds. Several common-target and real-outcome differences changed sign between seeds. The runs do not establish exact interchangeability of the training trajectories or the final environment policy.

Seed 80963 reproduced performance at 3.272/12.616 s native and 2.209/8.636 s optimized (short/long), 22.31 versus 15.17 projected warm training hours and 3.81 versus 3.62 GiB peak. Both optimized measurements project 15.64 h after including the ten measured monitor costs. The projection remains limited to the measured world-and-eye workload. The script `trained_memory_replication.sh` preserves this second fork. Raw reports are in [seed 1](run/trained_memory/report_acquired100.json) and [seed 2](run/trained_memory/seed2/report_acquired100.json), with the two-seed contrasts in [paired_seeds.json](run/trained_memory/paired_seeds.json).
