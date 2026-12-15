# AP1, the learned eye, and the two memory systems

## The question and the checkpoints

This study uses the existing AP1 experiment directory. It answers three different questions with two trained Craftax worlds.

- For the gaze comparison we restore a frozen P1.5 with the previously trained past-glimpse route. The main eye started with 1,500 updates in shadow, then had 64 updates on a branch using 80% learned acquisition. The same weights run at every test fraction. All four-store integration results below use the separate four-store checkpoint.
- For the world comparison we restore the trained four-store world, bootstrap a fresh look-token head from 608 labelled sites, and continue real world and eye training. The previously timed restart fixture had four stores installed. The scope of the new test includes content-dependent memory reads, trained gates, both chunk lengths, independent DEV targets and a serving head updated during training.
- The full agent design adds motor imitation, value and online action selection. Those require their own training and evaluation. All gaze results on recorded actions concern the forecasts and observations available to a future actor.

## Gaze in ordinary play and at episode endings

There are 736 independent eligible DEV episodes. Donor-policy contrasts resample linked groups of 16 episodes. Each episode contributes one 32-transition interior scoring window and one 32-transition ending window following 32 warmup observations, under two draws. Episode-level bootstrap intervals keep draws and positions from the same episode together. The future image score concerns a uniformly drawn fine crop, given a noisy successor periphery. The joint outcome score adds next reward-bin log probability and reward-conditioned continuation log probability.

| Learned gaze | Interior visual, nats/RGB | Interior nonzero reward, nats/event | Interior joint outcomes, nats/step | Terminal continuation, nats/episode |
|---|---:|---:|---:|---:|
| 40% | +0.00209 | +0.00958 | −0.00014 | +0.01217 |
| 80% | +0.00485 | +0.01226 | −0.00088 | +0.02311 |
| 100% | +0.00589 | +0.01825 | −0.00030 | +0.02719 |

At 100%, interior visual improvement has a 95% interval of [+0.00442,+0.00743], nonzero rewards [+0.00576,+0.03140], and terminal continuation [+0.01179,+0.04320]. The 100% minus 80% nonzero-reward contrast was +0.00598 [+0.00087,+0.01123] in the interior and +0.00644 [+0.00114,+0.01181] near the end. Deltas on all ordinary outcomes were close to zero. Pure learned inference samples the trained distribution each time. It chose a mean of 19.0 distinct windows across 32 interior fixations.

A cyclic permutation of the entire pure-policy gaze sequence across the 16 episodes in each batch preserved every spatial marginal and the number of repeats. It lowered the interior visual score by 0.00571 [0.00420,0.00714] and nonzero-reward score by 0.01655 [0.00688,0.02672]. Near episode endings the real policy put a hostile within radius two inside the crop on 43.9% of eligible observations, compared with 27.5% under sequence permutation. Pure gaze improved the damage reward-bin forecast by +0.0574 in ordinary play and +0.0289 near the end. Recovery rewards near the end had a negative point estimate of −0.0186 [−0.0416,+0.0024]. These cohort contrasts are exploratory.

## Where large forecast changes enter

For each target we crossed two independently acquired Mamba histories with the same two current observations a learned and uniform eye actually selected. All four resulting beliefs saw the same action and incoming reward. The symmetric two-factor attribution averages the current-look effect in each history and assigns the remainder to earlier looks.

Among 4,384 nonzero nonterminal reward-event draws near episode ends, the 100% policy had 42 losses larger than one nat and 77 gains of that size relative to the original paired uniform acquisition. For the losses, the current crop contributed −1.06 nats and previous looks −0.50 on average. For the gains, the contributions were +1.42 and +0.30. The factual outcome was often damage, and often had low assigned probability. Among losses its median probability moved from 6.9% to 1.4%. Among gains it moved from 1.2% to 6.8%. Average predictive entropy over all steps increased slightly. General excess confidence would give a different pattern.

An independent CPU replay of these 119 event draws kept both current crop locations and their previous histories fixed while removing within-cell detail at the two current locations. The average current-crop contribution fell from +1.42 to +0.50 on the gains and from −1.06 to −0.64 on the losses. Sharp CPU replay reproduced the sign of every GPU endpoint contrast (correlation 0.994). The CPU recurrence has different rounding. The remaining response can include the identity and coarse content of the selected region, crop mask, and the learned model's sensitivity to synthetic blur. These effects apply to tails selected for large changes; their magnitudes describe those cases only.

Of the 36 distinct near-end events with a loss greater than one nat on either draw, six crossed that threshold on both draws. The corresponding count for gains was 14 of 63. The two draws share episodes and targets but have independent warmup crops, sampling and observation noise. A single dramatic gain or loss is a poor basis for setting the training fraction.

[Protocol](MECHANISM_PROTOCOL_20261210.md) · [Episode comparisons](run/eye_mechanism.json) · [Crop evidence and horizon checks](run/eye_confirmation.json) · [Repeated events](run/eye_tail_repeats.json)

## What the biology suggests for the machine

McClelland, McNaughton and O'Reilly distinguish fast binding of particular experiences from slower, interleaved learning of regularities. The four fast-weight stores and their location keys perform rapid place-specific binding. The weights of Mamba, the visual encoders and the denoiser all carry slowly learned regularities. Mamba's running state instead integrates the current episode's observations, outcomes and actions into a predictive belief. This functional assignment is more informative than giving each network the name of a brain area. [Complementary learning systems](https://pubmed.ncbi.nlm.nih.gov/7624455/) · [Tolman–Eichenbaum Machine](https://pmc.ncbi.nlm.nih.gov/articles/PMC7707106/)

In a sound-guided rat task, auditory cortical activity preceding sleep ripples predicted hippocampal activity during a ripple, which in turn predicted ensuing cortical activity. In human experiments, hippocampal activity predicted relational-memory effects on gaze, and covaried with reinstatement of a remembered stimulus in early visual cortex. The relevant engineering question is when a retrieved past event adds information for selecting a new observation or motor action. [Rothschild, Eban & Frank](https://doi.org/10.1038/nn.4457) · [Hannula & Ranganath](https://pubmed.ncbi.nlm.nih.gov/19755103/) · [Bosch et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6795246/)

A real observation updates Mamba, its projected belief conditions denoising, and the denoiser writes its hidden features into the place stores. The next aligned read reinstates that content in the denoiser. During imagination, the generated observation can feed that information back to Mamba. During awake acquisition the predicted belief helps select the crop and the resulting real observation corrects the belief. The gaze pass has no direct archive read. MERLIN supplies an AI precedent for letting a predictor and a policy retrieve different information from shared memory. In AP1, a same-location recall useful for redrawing terrain could be redundant for the current look or action. A recipient-specific test can decide this. [MERLIN, model and lesion comparisons](https://arxiv.org/pdf/1803.10760) · [Memory interventions](MEMORY_DIALOGUE_20261210.md)

The eye's teacher assigns value to a crop according to how it changes correct predictions. Human walking experiments change gaze by changing the goals and uncertainty, and primate recordings separate the value of information for a subsequent choice from immediate reward expectancy. Foveated recurrent AI policies also learn useful sampling from later task outcomes. Saccade's current teacher uses future visual and immediate outcome log scores with recorded actions. Instrumental value in a living agent depends on whether the acquired observation changes the action and improves its consequence. During a real observation the agent acquires one sharp look. In offline training the archived full frame is available for counterfactual teaching. [Tong et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5256682/) · [Foley et al.](https://doi.org/10.1073/pnas.1613844114) · [Mnih et al.](https://papers.nips.cc/paper/5542-recurrent-models-of-visual-attention.pdf) · [Active vision and input interventions](ACTIVE_VISION_20261210.md)

### Does the archive contain knowledge Mamba lacks, and does the eye need it?

A readout trained on 1,592 archived returns in 40 TRAIN episodes predicted the true returning terrain in 969 cases across 23 eligible independent DEV episodes. Equal-episode accuracy was 51.9% from the predicted belief and target cell, 69.6% after adding the current coarse record, prior neighboring coarse observations, lighting and motion, and 97.0% after adding the aligned archive. The latter gain was 27.4 percentage points [22.4,32.3]. Giving an equal-width readout mismatched archive values during fitting yielded 70.3%. On the correctly fitted readout, substituting a geometry- and lighting-matched read from another episode reduced accuracy to 40.1%. This is evidence of specific, recoverable episodic content.

On 24 known returns, emptying the archive while keeping the same dream start and noise altered the generated percept. Feeding that percept into Mamba changed the next predicted belief by RMS 0.0205 and moved 4.67% [2.30%,7.52%] of the subsequent 40%-mixture gaze distribution. Changing the entering belief with the genuine percept fixed also altered the content written in every store. Thus both directions already operate through defined computations. During factual inference the external observation supplies the evidence correcting the belief.

A targeted test asked whether an archive-aware teacher could choose a *better crop*. For 18 DEV archived returns, we compared 12 real crops, rescoring the selected crop under independent diffusion noise. With the normal uniform future visual probe, seeing the correct current archive versus its empty prior improved the resulting held-noise visual score by +0.00022 nats/RGB [−0.00009,+0.00064]. When the future probe deliberately covered the returning cell, the gain was +0.00074 [+0.00009,+0.00158]. The ordinary outcome-teaching term was identical for every crop under the archive intervention, as implied by the factual Mamba path. The experiment measures local visual choice at returns under a frozen teacher. A real goal requiring remembered contents could give a different outcome.

Together these results give a reason to let a future goal-directed decision *request* historical evidence if it needs it. They provide little support for running an additional denoiser feedback step on every observation in AP1. The fair comparison for a direct input uses only historical information available before the decision, compares a correct and geometry-matched wrong episode, and judges changes in the ensuing real choice or return. Replay of recorded experience can train slow weights without treating a generated guess as an observation. [Terrain and teacher interventions](MEMORY_DIALOGUE_20261210.md)

### What inputs matter in practice

We independently exchanged sources across 192 distinct held-out games in similar lighting. Mean total variation in the 100%-learned distribution was 0.578 for current coarse scene content, 0.090 for the spatial record, 0.015 for the previous Mamba belief, 0.018 for the preceding motor action, and 0.0018 for the residual lighting cue within a light-matched pair. Exchanging the coarse scene flipped the most likely fixation in 80.4% of pairs; exchanging belief did so in 2.8%. This measures conditional policy sensitivity with other information available. Smaller sensitivity to a redundant channel does not measure its training or task value.

## Training cost on populated, learned stores

The trained checkpoint exercised six Mamba layers, eight denoiser blocks, four place stores with eight nonzero reader gates, the record, temporal fine keys and the look-token eye. All 56 trainable store/read tensors changed. Both forks used 80% learned gaze and refreshed the serving head at updates 16, 32 and 48. Each processed 98,304 frames across the real production 64→256 transition. A later readout separately evaluated the last candidate (v25) and distinguished it from the last serving snapshot (v13).

| First matched training pair, 16 streams | Native | Optimized |
|---|---:|---:|
| 64-step update, 47 warm samples | 3.372 s | 2.226 s |
| 256-step update, 11 warm samples | 13.035 s | 8.574 s |
| Peak allocated memory | 3.80 GiB | 3.62 GiB |
| Projecting these rates across 25.6M frames | 23.02 h | 15.17 h |
| Including ten previously measured full monitors | 23.50 h | 15.64 h |

These measurements price the world-plus-eye work. Production bootstrap and release evaluation, startup, full I/O, machine variability, and the additional motor-imitation workload still need to be covered. The first matched pair initialized the world optimizer afresh and advanced a mature checkpoint for 60 updates. Its two policies saw different crops on about 40% of the same real frames. A common 100%-learned acquisition tape from the initial model and separately acquired tapes from the final heads give two views of end-to-end quality. Results, including paired intervals and initial-vs-final comparisons, are in [the trainer report](TRAINED_MEMORY_20261210.md).

## Why the original paired tail increased with learned share

The original common-random-number test gives the two arms exactly the same uniform crop whenever the exploration coin chooses uniform. On the chosen 40%, 80%, or 100% of steps, a second draw supplies the candidate look. Even replacing the learner with a second *uniform* eye produces more large differences as this share rises. This design improves paired mean estimates, but counts of large paired differences also depend on this induced correlation.

| Near-end reward events, both draws | 40% | 80% | 100% |
|---|---:|---:|---:|
| Learned, large losses vs exploration-coupled uniform | 18 | 35 | 42 |
| Random second eye, large losses vs exploration-coupled uniform | 16 | 31 | 44 |
| Learned, large losses vs independent uniform tape | 48 | 50 | 48 |
| Learned, large gains vs independent uniform tape | 57 | 65 | 78 |

The denominator in every column is 2,192 distinct nonzero nonterminal events × two draws. Against the independent uniform baseline the 100%-minus-40% change in the loss rate was 0.00 percentage points with a block-bootstrap 95% interval of [−0.28,+0.28]. Large gains rose by 0.48 points [+0.05,+0.95]. Against the chance control at the *same coupling* and 100% exposure, learned selection added 0.75 points of large gains [+0.34,+1.18] and −0.05 points of large losses [−0.38,+0.30]. The independent-control ordinary-play loss counts were 25, 23 and 19. These checks give little reason to use the raw tail comparison to cap training at 40%. They do establish real case-specific forecast failures under both sources of gaze. The controls reproduce the original uniform and replayed policy's rewards, continuation and visual scores bit for bit.

For the separately trained 5,000-update head, pure gaze again improved ordinary visual score (+0.00489 [+0.00294,+0.00695]) and terminal continuation (+0.02576 [+0.00706,+0.04496]) relative to uniform on the first draw. Interior nonzero-reward delta was +0.01464 [−0.00052,+0.02989]. Its advantage over its own 80% policy was unresolved. Differences between checkpoints do not give an independent training-seed replication.

The frozen world has separate multi-step reward heads. In ordinary play, the pure eye's average log score on nonzero targets improved by +0.01825 at one step, +0.02236 [+0.0128,+0.0320] at two, +0.00764 [+0.0010,+0.0143] at four, and +0.0018 [−0.0042,+0.0077] at eight. Near the end, the estimated eight-step gain was +0.00888 [+0.0008,+0.0171]. All horizons use the belief available at the source observation and the actual later target at its proper offset. The initial horizon summary used the wrong auxiliary head for distance one. The saved one-step measurements and report now use the native one-step log probability already evaluated on the identical rollout; the other horizons use their dedicated layers.

[Episode contrasts and chance controls](run/eye_mechanism.json) · [Late-head replication, longer forecasts and fine-detail ablation](run/eye_confirmation.json) · [Figure](run/gaze_interventions_20261210.png)

## Cost of choosing versus cost of sensing

On the RTX 3060, for a batch of 16 real 63×63 frames and a warm CUDA graph, the selected 21×21 crop plus its fine encoder took **0.244 ms**. Encoding the full 63×63 field in a single application of the same fine convolution took **0.778 ms** and returned 81 fine tokens. Nine pre-tiled disjoint crops covering those cells took **0.809 ms**. Computing the optimized current physical features and the 49-way look head from supplied coarse inputs, record and belief took **3.737 ms**. This benchmark omits peripheral encoding, Mamba ingestion, readout of all tokens by a downstream denoiser, training and data transfer. The whole-frame convolution has different edge context than the chosen crop. The sensory representation and downstream token budget are compact. On Craftax, the standalone computation to choose a crop costs more than the fine encoding it avoids. An end-to-end dense model would have a different denoiser workload and needs its own quality comparison. [GPU measurements](run/eye_sensor_cost_cuda.json) · [CPU measurements](run/eye_sensor_cost_cpu.json)

The tested online teacher computes the two scores on the same four sampled windows. Dense bootstrap computes both on all 49. The look token also pools only four descriptors on fresh sparse-label steps while its deployed version pools all 49. Holding the trained head and four candidates fixed, changing that pool changed the preferred candidate on 9.1% of four-window sets for the 5,000-update head. Three matched refits using all descriptors while paying for just four labelled outcomes and four visual alternatives produced mixed DEV results. There is no demonstrated need to increase the number of expensive teacher evaluations. [Four-versus-49 pooling test](EYE_POOL_CONTEXT_20261210.md)

## Design decision for the first AP1 run

Use uniform gaze during the early world warmup. Teach the eye from real frames as the world acquires predictive competence. At the first qualified release, use 80% learned and 20% uniform acquisition in training and keep updating the candidate on its own acquired histories. The intended inference setting is stochastic 100% learned acquisition. Learner updates, serving-head refresh and the uniform exploration share serve different purposes and can be scheduled separately.

The first 2.56M-frame checkpoint is a practical opportunity to evaluate. Its timing for a from-scratch world is still an engineering choice. The direct-switch results concern mature representations, and the changing-world continuations begin at the middle of the learning-rate schedule from pretrained weights. On each release use the current world and current candidate for the 100% test, with its own sequence of actual looks. The 80% training distribution over a full trajectory can differ materially from pure sampling. Evaluate visual, changed-reward, terminal and rare recovery forecasts with an independent uniform tape. For later motor training add paired real action and task-return measures. This puts the cost of checking a candidate at the real objective while keeping offline eye training tied to the world's current predictions.

## Two independently seeded native and optimized training pairs

Each pair starts from the same trained world and eye. Within a pair all 98,304 TRAIN episode/time identities match. The two pairs use different streams, sampling and optimization randomness. The stationary DEV comparison uses the same initial-model 100%-learned tape on 48 games for every arm and both seeds. For common latent targets the initial encoder produces the references on identical input frames. The pixel and reward metrics use real recorded targets.

| Optimized minus native, relative error (lower is better) | Seed 61087 | Seed 80963 |
|---|---:|---:|
| Whole percept, common initial encoder | +0.73% | −4.57% |
| Whole percept, each model's own encoder | +0.19% | +1.39% |
| Archived cells, common encoder | +1.73% | −0.19% |
| Archived cells, each model's own encoder | +1.59% | +2.20% |
| New cells, common encoder | +0.68% | −0.99% |
| Sharp-crop pixel prediction | +1.72% | +0.11% |
| Fine-crop pixel reconstruction | −0.18% | −1.15% |
| One-step reward forecast NLL | +4.06% | −3.32% |
| Reactive reward readout NLL | +13.56% | −9.53% |

The common lighting-latent error changed +32.83% and −5.36%. The first seed's lighting residual contributes less than 0.01% of total squared error. Its relative change merits a separate readout. At identical final weights, switching only evaluation kernels on the uniform tape gave +0.0029% whole-percept difference and bit-identical grounded metrics on the 36 measured microbatches. The training trajectories disagreed on 39.9% and 40.8% of their chosen windows. Across pairs, the effect on most fixed targets varied in sign. With two training seeds the held-out episode intervals describe panel uncertainty within each fit, and cannot establish equivalence across training runs.

With a 100%-learned **common** tape, optimized memory reduced archived error by 55.58% and 55.12% against its own empty prior. Gains on shifted, previously unwritten poses were 51.93% and 50.32%. New cells had changes of +0.28% and −0.04%. On the first seed, the additional deployment comparison gave each final candidate its own crops and its own recurrent history. Against common initial-encoder physical targets, fast minus native was +1.17% [+0.75,+1.70] across the periphery and +2.18% [+1.27,+3.14] on archived cells. These forks chose different crops on 67% of the 12,288 test frames. Both reached all 49 locations. The integrated grounded panel included 627 nonzero rewards and zero terminations. The 736-episode terminal qualification above uses the separate frozen world.

The second speed measurement gave 3.272/12.616 seconds for native short/long chunks and 2.209/8.636 seconds for optimized. World plus eye and ten monitors project to 15.64 hours on both seeds. Code and small numeric receipts are preserved here alongside the raw local replay outputs. [Two-seed results](run/trained_memory/paired_seeds.json) · [Independent acquisition](run/trained_memory/report_own100.json) · [Trainer report](TRAINED_MEMORY_20261210.md)
