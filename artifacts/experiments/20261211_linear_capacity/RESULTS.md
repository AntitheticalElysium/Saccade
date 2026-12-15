# Associative capacity in the trained Saccade place store

## Decision

The closest change to try without retraining is the existing full-width ridge memory written as a batched rank-one update for frozen streaming and dreaming. It preserves the objective, address geometry, learned write weights, four stores, and the continuous values that the denoiser consumes. A second, genuinely architectural result is that an independently stored continuous mean per learned address can reduce interference on long episodes at the current bank byte budget. It needs its own training study. A fixed reduction to 128 features gave misleadingly good results on the usual short panel.

The [three-page mathematical note](Associative_memory_note.pdf) and its [standalone NumPy verifier](Author_note_and_verifier.zip) concern Guo, Hardikar, Dennis, Patil & Shabahang, [Linear Attention Has Superlinear Capacity, v1](https://arxiv.org/pdf/2612.03155v1). They credit the supplied investigation for the output-normalization proof and two finite constructions. They include a bounded-reuse result, the finite witness, and the scope of the claims. No external message was sent.

## Where the paper applies

The paper fixes a codebook and asks for success under every permutation of its distinct values. Raw Hebbian attention writes the sum of outer products. Exact retrieval has capacity d at balanced width d, while structured codes guarantee superlinear identification at exact cues (§§2, 5–7); identification uses a comparison against the known candidate vocabulary. Its prescribed-radius result also has an exclusion condition. Appendix A computes adversarial score gaps by a rearrangement oracle. Appendix I explains why a multiple-head readout is a different setting.

Saccade already separates choosing an old view/cell from predicting the contents of that view. A frozen motion code, camera offsets and the learned correspondence select the donor. Four weighted ridge stores return continuous, layer-specific values. The actual key width is 256 and the value width 1,312 (82 slots × 16 channels); eight denoiser layers read from these four stores. Repeated writes at the same place, updates to its contents, and approximate cues all matter. A class label shared by different keys and another observation written to one key are distinct phenomena. The paper's existence theorem supplies neither a capacity number for this checkpoint nor a way to replace those values by a class index. World-T3 explicitly learns pose-keyed least-squares memory. [World-T3](https://arxiv.org/abs/2610.17434)

## Real keys, reconstruction and identification

We captured all four writers' actual payloads on 12 ordinary and 12 high-load DEV episodes. Within a frozen-weight episode, consolidating repeated identical keys to their weighted mean and total weight is exact for the ridge normal equations. On these traces the unique-key dual and full FP64 primal reference agreed within 3.8e−11 relative error. Identification below uses a known catalogue of normalized per-pose mean payloads at exact stored cues. It is a diagnostic as favorable to identification as possible; the production decoder consumes continuous values.

| Median over episode × store | Ordinary | High load |
|---|---:|---:|
| Unit Hebbian write, one unit mean value per distinct pose, top-1 | 4.26% | 0.34% |
| Unit Hebbian outer product per actual observation, top-1 | 6.50% | 1.24% |
| Native weighted ridge, top-1 | 100.00% | 95.00% |
| Native ridge, relative reconstruction error | 2.16% | 41.04% |

The difference between 95% identification and 41% relative reconstruction error is consequential for this application. In 28-or-fewer-item subsets of real keys and values, the paper's adversarial permutation test certified none of the raw Hebbian sets. The zero-prior, fixed-weight ridge diagnostic certified all 48 episode/store subsets in each cohort. On this counterfactual only, write weights are fixed and independent of the binding as required by the oracle. The raw test can fail even when each place is written just once. [Per-episode diagnostics](run/geometry.json)

## Reducing key width

We fit a separate uncentered principal subspace in each store on 2,439,791 position observations from 7,672 TRAIN episodes, with their empirical weights. No DEV labels entered the fit. We projected the existing features and learned prior, leaving the nonlinear key encoder, ridge loss, learned write weight and donor selection intact. At 128 directions the four stores retain 99.87–99.90% of TRAIN squared key energy. The ordinary panel reuses the established 48 DEV games, 256 observed frames each, with the common 100%-learned gaze tape. Its 1,485 archived cells and exact/shifted split reproduce the earlier judge. The 12 high-load episodes are disjoint from the original 48 and were selected by distinct positions in their first 1,024 frames. They used a shared uniform gaze tape within each comparison. Scoring uses the final 192 frames of each history, identical four noise levels, factual positions/actions and a frozen world.

| Width | Ordinary archived error vs full | High-load archived error vs full |
|---|---:|---:|
| 64 PCA | +2.71% | +131.52% |
| 128 PCA | +0.09% | +68.05% |
| 128 norm-preserving random projection | +0.30% | +54.91% |
| 192 PCA | — | +27.76% |
| 224 PCA | — | +11.65% |
| 256 orthogonal rotation | — | +0.09% |

Native and PCA-128 retain large gains over their own empty reads on the ordinary panel. On the stressed panel those gains are 63.10% and 38.00% respectively. Fixing the same 16 target poses, original write means and read times within each stress episode, we added real distractor keys in nested random order. With 32 distinct addresses, payload reconstruction error was 0.23% at width 128 and 0.22% at 256. With 192 it was 52.74% versus 16.19%. This isolates interference from load even though the full rollout panels also differ in gaze and case selection. The tested compression still computes the wide key before projection. [Width/cost receipts](run/paired.json) · [Matched distractors](run/nested_load.json)

## Separating address identity from the continuous payload

Use the existing learned location and camera correspondence to nominate a historical pose and source cell. At each distinct learned phase vector, retain the weighted mean of its view payload. Comparing tags for equality takes place *after* the original routing; no new motion command, simulator tile type, novelty metric or recency tie-break selects a donor. The equality kernel keeps the native feature norm on its diagonal. With write mass s, mean y, pose feature k and prior W₀, a stored pose returns (s‖k‖² y + λ W₀k)/(s‖k‖² + λ). An unsupported native query starts from its learned prior. This changes the model: all cross-pose payload interpolation disappears and phase-to-payload lookup is external to the paper's linear read.

The FP32 growing dictionary is a diagnostic. The corrected version uses a stable tag derived from the learned projection for the donor already selected by the router; the learned similarity scores and slot choices are preserved. The bounded version has 702 slots per lane, four FP16 continuous means and four FP32 masses per address, a shared 32-float phase tag, and a lane counter. Persistent bank storage is 7,469,288 bytes versus 7,471,104 bytes for the four native P and Wd matrices. This comparison excludes common network weights, pending writes and routing history, which grows in both systems, and transient workspaces. The live prototype preserves fork isolation. At capacity it can migrate the stored weighted statistics into the full-width ridge state; this costs a transient conversion workspace and inherits FP16 rounding. A budget of eight forced a real migration at frame 24; the next 232 frames differed by 3.73e−5 in relative read norm from the dense ridge trained on the same incoming observations. [Overflow test](run/stable-direct_stream.json)

| Bounded FP16 vs native | Ordinary | High load | Second checkpoint and disjoint high-load games |
|---|---:|---:|---:|
| Archived-cell error | −0.04% [−0.15,+0.05] | −12.96% [−28.96,−2.42] | −4.87% [−14.54,−0.50] |
| Full percept error | −0.08% [−0.11,−0.06] | −1.62% [−2.92,−0.54] | −0.37% [−0.84,+0.01] |

Intervals resample episodes, 4,000 times. Ordinary had 48 games; stress and confirmation each had 12. The confirmation checkpoint is the second TRAIN-seed native continuation and used the next 12 disjoint DEV games in descending load. The original and confirmation stress panels include 464 and 444 archived target cells. No fitting was performed on either checkpoint. The TRAIN, monitor and DEV maxima are 613, 535 and 580 distinct poses respectively over the *whole* episode. Sensor labels were unavailable for the final split in this checkout. Continuous motion could create an address every frame. For changing worlds, a mean can also retain obsolete content. Neither behavior is qualified by the corpus census. [Address census](run/census.json) · [Implementation](packed.py)

## Exact streaming and the training cost

For fixed slow weights, keep the complete readout W at full width. For each learned key k, write weight w and value v, compute p = Pk, g = p/(1/w + kᵀp), W ← W + (v − Wk)gᵀ, P ← P − gpᵀ. This is the existing recursive least-squares objective, implemented as four batched residual outer products with a symmetric FP64 covariance update. Its query still uses the complete learned features and alignment. The native stream uses the training chunk solver at length two and repeatedly converts between a prior-split carry and W. The optimization removes that conversion for frozen inference. Incremental least squares is classical and was already present in the earlier project reference. The transfer from this paper is the investigation of which interference correction our model actually needs. [Rank-one inverse update](https://doi.org/10.1214/aoms/1177729893) · [Stream code](stream.py)

| GPU memory update, read and routing, precomputed write features | Native | Exact rank-one |
|---|---:|---:|
| One lane, 128 frames | 11.11 ms | 4.00 ms |
| Eight lanes, 192 frames | 24.53 ms | 15.26 ms |
| One lane, 1,024 high-load frames | 11.79 ms | 4.31 ms |

Times are medians per **batched** frame on the RTX 3060. These microbenchmarks include alignment. A mixed-lane episode reset and fork copy isolation were checked. At 1,024 frames read relative error was 3.31e−6, maximum absolute difference 0.00122. A four-lane, 24-episode application replay seeded the context on real frames and generated the next 32 visual observations with the world, temporal cache, Mamba, record and place memory responding to each arm's generated inputs. Gaze, actions, motion and outcome observations followed identical recorded controls. Median prefill context cost was 34.17→26.27 ms/frame; the full sampled step was 143.56→135.71 ms/frame. Relative physical MSE change over the 32 steps was −0.26% [−0.70,+0.001]; reward log-likelihood delta −0.0135 [−0.0404,+0.0006]. Individual trajectories diverged under BF16. This evaluation concerns controlled visual imagination, not real control, terminal behavior or a learned mobility model. The slow bank weights must stay fixed while this carry is live. [Kernel-level receipts](run/stream_cuda.json) · [Full world](run/dream.json)

A separate short-chunk identity removes one large prior/covariance multiplication in *training* without changing the checkpoint-state representation. Four successive chunks crossing an episode reset with changing priors had output relative difference at most 2.82e−7 and gradient relative discrepancy at most 2.77e−5. The one matched timing pair projected to 15.21 h native versus 15.10 h with this refactoring; the unchanged long path is also subject to machine variation. The 128-dimensional experiment projected to 14.94 h and cost 3.38 GiB instead of 3.59 GiB. These are extrapolated training updates only. The large streaming speedup should not be charged against the AP1 training schedule. [Carry derivation and timing harness](chunk_carry.py) · [Gradient check](run/carry_parity.json)

## Causality, frozen writes and the live address implementation

The first live table compared the raw floating-point bits of a pose projected in different GEMM shapes. A repeated pose can have slightly different last bits, so the first version failed its chunk/stream test. Treat its long-dream result as a failed implementation check. We attach the stable identity of the source already selected by the existing router; tag computation uses the same frozen linear pose map, evaluated in a fixed double-precision order and rounded once. These tags perform no search for a nearby cell. The native score, cutoff and comparison to the most recent frames are preserved. [Donor metadata](route_tags.py)

On common donor/slot decisions and FP32 writer arithmetic, the corrected chunked FP16 table and the raw-mean live table differed by 1.31e−5 relative. Folding the ridge prior into each slot as a pseudocount gave 3.62e−4 relative to the chunk calculation. Moving every subsequent writer payload after a cutoff left all earlier eligible reads identical. Running the original learned router independently one frame at a time and in a chunk can also choose different cells at near ties; this is separate from payload arithmetic. [Matched-route checks](run/table_check_stable1_fp321.json) · [BF16 checks](run/table_check_stable1_fp320.json)

Both trained worlds gained on high-load archived cells even when their original writer features were held fixed and the table replaced only the read used for scoring. The original stress panel changed −12.91% [−28.93,−2.37] and its disjoint replication −4.75% [−14.32,−0.42]. On the 48 ordinary episodes the change was −0.024% [−0.14,+0.08]. Thus the observed gain is available from the read itself. The same observed sequence was encoded by both worlds, and no layer needed to learn a new representation for that comparison.

A corpus census counts 2,724,310 archived-cell returns in the 7,672 TRAIN episodes. By the time of 35.70% of these returns more than 128 distinct poses had already become eligible writes; 11.44% occurred above 256 poses. The high-load selected games deliberately overrepresent this regime. The labels are used only by the evaluation. [Causal occupancy counts](run/occupancy.json)

[Study figure](run/load_and_quality.png) · [Paired intervals](run/paired.json) · [Implementation and controls](PLAN.md)

## Theoretical results checked independently

The supplied proof for output-normalized exact reconstruction is sound for the distinct unit keys/values, exact queries and every-permutation requirement in v1. Swapping two non-target assignments forces a common off-diagonal Gram weight per row when N ≥ 4. Otherwise at least three distinct non-target unit values would lie on one affine line. Symmetry makes the weight common across rows. The Gram rank is at least N−1; the authors' simplex with a zero-sum unit value set attains equality. For small N the bound is immediate for key width at least two. Approximate reconstruction remains open.

The supplied width-64 pentagons and width-256 ten-vertex blocks do improve finite permutation counts; their worst margins are 0.12285 and 0.001925, respectively. Appendix A already provides the permutation-sorting oracle. We extended it to bounded use counts by giving each output label a capacity, and to a single replacement by releasing one non-query key from the permutation constraint. The six- and five-key brute controls use exhaustive assignment enumeration; the large computations enumerate value-pair advantage profiles and use the rearrangement identity. A single repeated label can defeat either v1 root construction. One can see the obstruction directly by assigning the same value to a pair of antipodal keys.

For every bounded multiplicity b we give an explicit family with Ω(d^(3/2)) associations and a positive constant score margin, using finite-field incidence keys and the paper's mutually unbiased value bases. At d=256, 320 keys give exact minimum raw gap 1/16 for all assignments with up to two uses per label. A directly multiplied W attains the bound. The known-vocabulary binary-separation argument gives capacity exactly d_k if arbitrarily repeated outputs must work for *all* assignments; the requirement already forces this ceiling at b ≥ d_k+1. These statements concern class identification and distinct cues. Repeated observations of the same cue and continuous learned payloads, as in AP1, are different tests. For the 320-key example, the paper's perturbation argument also gives a conservative radius 0.00959 in unit-key Euclidean norm: the key operator norm is √5, the value norm is √2, the assignment operator norm is at most √2, and the rival difference norm is at most √(2+2/16). The explicit worst-gap witness reaches a tie for that pair at perturbation norm 0.03390, which is an upper example, not an exact worst noise radius. [Witness](run/witness.json) · [Finite certificates](run/certificates.json)

The theorems are extensions under stated quantifiers; we have not established priority over the broader coding or associative-memory literature. Their components have clear precedents in [Kautz & Singleton](https://doi.org/10.1109/TIT.1964.1053689), [Cover](https://www-isl.stanford.edu/people/cover/papers/paper2.pdf), and the paper itself. All tests and alternate implementations live in this experiment. No production recipe was changed.

## The directly transferable geometry result

A fixed whitening transform fitted to the actual learned key features on TRAIN, followed by unit normalization, made the raw outer-product memory a much better classifier. In the 12 high-load games, using distinct TRAIN poses and a spectral floor of 1e−5 times the largest TRAIN eigenvalue, median exact-cue top-1 rose from 0.34% to 92.35%. In the 12 ordinary geometry games it rose from 4.26% to 100%. The write rule, assigned values and test queries were held fixed. Frequency-weighted TRAIN whitening and the other spectral floors appear in the receipt. This favorable diagnostic gives each distinct test pose one unit mean payload and supplies the catalogue to the decoder. It establishes performance on the measured bindings, not permutation independence.

After whitening, even an oracle choosing the best nonnegative scalar separately for each high-load read still had 61.7% unit-vector RMS error. On unnormalized continuous payloads, subtracting and restoring the episode mean left 109.3% relative payload error at the same distinct-pose whitening setting. This makes the paper's distinction between recognition and reconstruction measurable in a frozen world model. [Whitening results](run/whitening.json) · [One-page empirical companion](Craftax_case_study.pdf)

## Implementation boundaries

The stable table carries the name of the observed donor after the router selects it. Unlike the sign-address method in the authors' [Direct access attention](https://arxiv.org/abs/2611.38402), it uses the existing learned spatial comparison. The prototype still compares tags and runs the existing view/cell router; it has no demonstrated constant-time end-to-end lookup. A full-width fallback reconstructs the ridge state for the same weighted observations once capacity is reached. The fallback allocates scratch space and assumes frozen slow weights, as do the streaming timings.

Folding the initial prior into the occupied slot as a pseudocount λ/‖k‖² lets it return the posterior mean directly. The faster table took 4.60 ms per one-lane batched step on the 192-frame replay versus 3.99 ms for exact rank-one ridge, 16.29 vs 15.66 ms on eight lanes, and 4.64 vs 4.36 ms at 1,024 frames. Each includes routing and stable tag construction where required and uses precomputed write features. The table is currently a quality candidate. The rank-one ridge retains the fastest measured memory-only path. [Streaming comparison and forced overflow](run/stable-direct_stream.json)

In the live consistency probe, 144 of 256 raw phase tags differed between two batched-computation shapes, and 245 of 592 donor lookups mismatched recorded phase tags. With the stable identity, both counts fell to zero. One of 4,743 relevant cell-route comparisons still differed in the original choice of donor/cell. The FP16 bank's inputs and snapshots are finite in the measured sample; these tests do not establish equivalence on arbitrary new continuous sensory inputs. [Before](run/route_parity.json) · [After](run/route_stable.json)

## Self-fed limit of the architectural result

I tested the optimized table while each arm generated and re-ingested its own visual observations, using the full-width rank-one implementation as the reference. All arms used the same recorded gaze, position, motor action, reward and termination inputs. On 24 ordinary episodes after 64 real frames, one shared noise draw per root gave −1.20% physical latent MSE [−2.76,−0.10] and −1.97% crop pixel MSE [−5.02,+0.55] over 32 steps. On the disjoint 12 high-load confirmation games, the world had already processed 992 real frames per lane. One favorable draw and one unfavorable draw warranted a pooled check. I ran eight matched draws per root in total, reproduced the first draw exactly from the cached warmup, averaged draws per episode, then resampled the 12 episodes.

| 32 self-fed steps after long history | Full-width ridge | Bounded table | Paired change [95% episode interval] |
|---|---:|---:|---:|
| Periphery latent MSE | 0.14446 | 0.13826 | −4.29% [−14.98,+11.79] |
| Sharp-crop pixel MSE | 0.05158 | 0.04931 | −4.40% [−15.10,+10.11] |
| Next-reward log likelihood | −0.16381 | −0.16762 | −0.00381 nats [−0.01525,+0.00366] |

Thus the replicated factual revisit gain has not established better long dreams. This test also does not evaluate motor decisions or returns. The early raw-tag version had +24.18% physical error on the first high-load dream draw. On the same starts and noise, stabilizing only the tags changed this to −2.12% [−5.41,+0.01]; folding the prior into the writes gave −2.10%. The frozen-write intervention and the separate tag-only ablation serve different questions. Draw-dependent variation persisted after correcting the tag bug. [All horizons and leave-one-episode-out checks](run/dream_summary.json) · [Tag-only control](run/tag_only_confirmation.json) · [Extra draws](run/dream_extra_draws.npz)

The method I would take into the next frozen inference integration is the full-width rank-one stream. The table is a separate experimental branch with a measured benefit at long factual revisits, a verified finite bank budget, and unresolved long-rollout utility. Its training dynamics and transfer to continuous odometry require new evidence. [Reproduction instructions](REPRODUCE.md)
