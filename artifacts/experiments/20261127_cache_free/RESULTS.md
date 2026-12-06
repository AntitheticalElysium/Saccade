# Cache-free C and the temporal state hypothesis

## C is operational and still trails native prediction

The pilot removes between-frame attention and the temporal K/V cache. The four newest committed observations and four disjoint older donors share one place read with relative time. It reads every periphery cell, including the HUD, as well as the previous fine crop and the lighting payload. The former temporal blocks retain same-frame attention with their native weights. The observation donor IDs, reset boundaries, and sampler's no-cache interface were checked. Streaming and the single-frame chunk agreed exactly in FP32 in the smoke check. The separate glimpse path matched within 8.6e-7.

The score-split world at update 2000 is the native reference. C adapted for 120 updates in 301.3 seconds. In this first run, Mamba's parameters and the observation encoder were fixed. The denoiser, `record_read`, and the full-payload memory read trained. The record network itself is a parameter-free S4D filter and continued to update on every observation. Mamba's hidden state also continued evolving throughout the replay.

| DEV denoising error versus native | Cold C | 60 updates | 120 updates |
|---|---:|---:|---:|
| Full percept | +10.31% | +5.79% | +4.68% |
| Full percept, zero signal | +12.81% | +9.45% | +6.49% |
| Previous-view cells | +9.04% | +5.52% | +4.40% |
| Archive-supported revisits | +4.90% | +1.49% | +0.10% |
| HUD | +37.88% | +8.12% | +9.33% |
| Glimpse | +11.87% | +6.74% | +4.96% |
| Lighting | +28.60% | +15.26% | +17.38% |

832 requests from 25 DEV episodes, with matched donor IDs, motion and noise. The 120-update full loss confidence interval is [3.24%, 6.11%] versus native, bootstrapped by episode. The first 60 updates removed 4.52 points of the gap; the next 60 removed 1.11. HUD and lighting moved slightly backward over that interval while the fully noisy group continued to improve. The native control did not receive a new training run. The results show a material residual after this short schedule and do not identify an optimal learning rate.

## Which routes the denoiser uses

Replace incoming state tensors at the target frame only, using a different episode within the matched batch. Hold donor IDs and facts (including the frame scorer's belief input), motion, commands and all targets fixed. 768 requests had an eligible foreign state. Values below are error increases in units of the intact native error, so small baseline differences cannot change the comparison.

| Intervention on the full percept | Native | Cold C | Adapted C |
|---|---:|---:|---:|
| Substitute the record | +3,089% | +2,938% | +3,079% |
| Substitute direct Mamba memory tokens | +21.27% | +22.39% | +21.43% |
| Disable native temporal window | +10.85% | — | — |
| Mask the four recent observation values | — | +2.05% | +2.96% |
| Mask all archived and recent observation values | — | +14.96% | +18.53% |
| Reverse the four recent age labels | — | 0.00% | +0.04% |

Record substitution is a strong contradictory-input intervention. Its magnitude measures trust or sensitivity and does not quantify error if the record is honestly absent. The record is already the largest direct content route before C. Its overall swap effect grows somewhat from cold C to adapted C and returns to the native scale. The direct belief swap stays on the same scale. The addition from the latest four frames is small on average and larger when the camera moved or a cell re-entered the view. Masking the entire observation read strongly damages archive-supported revisits (+94% in the same normalized units). The age reversal isolates C's new relative-time feature; the inherited frame scorer still receives the original age facts.

C had four recent values and retained the older four when the recent ones were masked. Native window removal and C masking attack different contexts, with the native window spanning up to eight frames across its two layers. The sizes therefore describe the tested routes, not a matched substitution of an identical set of tokens.

## What is already decoded in the fixed state

Ridge readouts trained on 17 episodes and evaluated on 8 other episodes. The same shared linear decoder over the fixed filter modes recovers the preceding four map tokens at R² 0.897–0.935 and HUD tokens at 0.975–0.988. The target is the past percept, not the next frame. These were screen-relative observations and the diagnostic does not establish recovery of moving-camera correspondence or the fine crop. A pooled coarse-record readout predicts the previous lighting latent at R² 0.918, and the Mamba memory tokens alone reach 0.336 under this small linear probe. The record does not receive the lighting latent directly; the probe can recover it from correlated inputs. These results establish useful available information before any state weights are adapted, without establishing sufficiency for future prediction.

## Self-fed dreams

The normal cache-free sampler completed 16-step rollouts with the record and belief updating between generated observations. Each step read its already committed store; no temporal attention or cross-step K/V state was used. Recorded motion, commands, starts and rendering noise match the native panel from the shared-store study.

| Terrain revisit gap | Native | C | Change in points and paired 95% interval |
|---|---:|---:|---:|
| 2–16 steps | 84.09% | 87.88% | +3.79 [−1.01, 8.90] |
| 17–64 steps | 75.45% | 73.18% | −2.27 [−9.21, 1.84] |
| 65+ steps | 77.27% | 76.89% | −0.38 [−4.24, 1.86] |

The supports by band are 12, 8 and 6 episodes. These intervals leave moderate changes unresolved. The physical trajectory-conditioned terrain read is the measured quantity. C followed supplied movement shifts on 86.5% of the measured steps versus 85.5% for native. Sampled motion, reward and termination fidelity were not the questions in this paired panel.

## Optimization scale

The inherited weights used `1e-5` and newly added reader weights `2e-4`. The relative L2 movement after 120 updates was 0.296% in the backbone blocks, 0.351% in `record_read`, and 0.856% in `mem_out`. The loss trajectory establishes adaptation at these rates. It does not separate a learning-rate bottleneck from architectural or representation limits. Total runtime includes no P1-length training.

## Matched Mamba continuation

Both arms continued C for 48 updates from the same checkpoint, with a fresh matching episode stream. Both trained the denoiser and the projection of Mamba into memory tokens. The plastic arm also trained upstream Mamba at `3e-5`; the control held those weights fixed. Prediction gradients reached the readout in both arms and reached upstream Mamba only in the plastic arm. The upstream parameters moved 0.296% in relative L2 in the plastic arm. Foundational C training took 301.3 seconds; the two additional arms took 159.7 and 133.3 seconds.

| Matched DEV comparison | Full-percept loss change [95% episode interval] |
|---|---:|
| Fixed upstream Mamba vs C at 120 | −0.381% [−0.678, −0.079] |
| Plastic upstream Mamba vs C at 120 | −0.404% [−0.929, +0.135] |
| Plastic vs fixed continuation | −0.023% [−0.538, +0.537] |

Lighting improved 5.32% relative to the common warm start with fixed upstream Mamba and 6.07% with plastic Mamba. The direct paired advantage of plastic on lighting was −0.80% [−1.89, +0.36]. The extra plasticity did not reduce dependence on recent observations or increase the cost of replacing direct belief tokens. The foreign-state swap became slightly less disruptive (−2.00 percentage points of fixed-arm intact loss, [−3.06, −1.04]). The one-step-old belief substitution showed no clear difference between arms. This short prediction-only comparison gives no evidence that additional temporal work shifted into upstream Mamba. It remains compatible with learning a new belief under the full multi-objective P1 schedule.

## Reproduction

Run with `MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD` from the repository root using the repository environment. The module prefix is `artifacts.experiments.20261127_cache_free`.

- `cache_free --updates 120 --cap 520` writes `run/latest.pt`. `audit c cold`, `audit native native`, and `audit c trained --weights …/run/latest.pt` produce the paired DEV conditions. `audit c step60 --weights …/run/c_60.pt --only-intact` supplies the midpoint. `summarize` reads those loss files. `state_probe` reads the native audit's diagnostic bank.
- `dream c c_dream --weights …/run/latest.pt` and `compare_dream` reproduce the bounded sampler comparison against the native shared-store panel. Raw outputs and paired bootstrap results are in `run/`.
- `cache_free --focus plastic_mamba` and `cache_free --focus fixed_mamba` both take `--resume …/run/latest.pt --updates 48 --cap 220`. Audit their final checkpoints as `plastic` and `fixed` with `--challenge-mamba`. `compare_plastic` produces `run/plastic_summary.json`.
- Original denoiser checkpoint SHA-256 `813c97e631dab74ee0f094a0b0b9f261de203335e1eac9a9944cee2e9babb757`. C-120 SHA-256 `e11d51638d8c7324daa081dfba1579af6b6e73da52c292218387c51acf015ee8`.

## Longer C continuation

C-168 with fixed upstream Mamba continued for 240 updates, in 594.7 seconds. The denoiser's reader, backbone and Mamba projection kept the previous rates. The optimizer moments restarted because the supplied checkpoint does not store them. A fresh deterministic stream supplied the observations. The four reserved plus four retrieved donor policy stayed fixed during all training.

| Paired DEV loss versus native | C-168 | C-288 | C-408 |
|---|---:|---:|---:|
| Full percept | +4.29% | +4.02% | +2.99% [1.63, 4.22] |
| Fully noisy target | +6.71% | +5.92% | +4.59% [2.42, 6.54] |
| Archive-supported revisits | +1.01% | −1.29% | −2.03% [−3.51, −0.72] |
| HUD | +7.16% | +6.70% | +4.97% [−0.33, 10.35] |
| Glimpse | +5.11% | +4.83% | +3.34% [1.08, 5.45] |
| Lighting | +11.15% | +20.53% | +10.50% [5.01, 17.02] |

The 240 additional updates reduce full-percept error by 1.25% relative to C-168, with an episode-bootstrap interval of [0.91%, 1.57%] improvement. The endpoint still trails the frozen native reference overall. The 16-step paired terrain turns with recorded motion measured +0.38 points [−3.42, +3.90], −3.64 [−10.21, +0.74], and 0.00 [−9.59, +5.21] in the three revisit bands. The lower one-step archive error does not establish improved self-fed recall.

## Historical attention and recent-slot guarantees

The 4+4 candidate IDs and ages are identical at all three read checkpoints. The frame nomination rule never trained. At zero target signal, training changes the reader's allocation. Old-frame share of attention that goes to observations falls from 39.36% to 28.27% on previously visible cells when still, and from 32.80% to 23.95% when moving. On revisits last seen more than four steps ago, it stays high, 99.30% cold and 99.03% at C-408. Observation attention excludes the learned null and averages over heads. The reader uses more recent evidence where it is locally helpful and stays historical when a place requires it.

All alternatives below use the same frozen C-408 weights and eight total slots. The older-revisit cohort is defined from the whole available history, independent of the nomination policy. The (4+4) reference means four guaranteed recent observations and four ranked older ones. In the zero-reserve arms, recent observations remain in the candidate pool.

| Policy | Recent frames among eight, mean | Latest frame present | Older-revisit coverage | Full loss vs 4+4 | Older-revisit loss vs 4+4 |
|---|---:|---:|---:|---:|---:|
| 4+4 entering rank | 3.99 | 100% | 97.77% | reference | reference |
| 2+6 entering rank | 3.49 | 100% | 98.29% | +0.07% [−0.07, +0.22] | −0.55% [−2.80, +1.48] |
| 0+8 entering rank | 2.81 | 60.82% | 98.51% | +1.57% [+1.14, +1.96] | +0.76% [−1.55, +2.95] |
| 0+8 inherited learned rank | 3.55 | 93.63% | 83.10% | +0.62% [+0.15, +1.17] | +8.61% [−0.03, +20.14] |

With zero guaranteed and entering-based nomination, previous-view loss after motion increases 4.58% [3.60, 5.51] while loss on previously visible cells with a still camera barely changes. Lighting grows 5.73% [3.65, 7.84]. The inherited scorer keeps recent views but misses substantially more older places. This is a test of the inherited rank in C, rather than evidence about a scorer newly trained through C. The tested coverage ranking is a diagnostic. Reducing the guarantee to two leaves eight slots and so does not itself reduce the full read's size.

## Matched compute cost

Full P1 updates on the RTX 3060 laptop GPU use the existing P1 harness, including the active encoder, chooser, three training loss groups and optimizer. Each value is the median of three updates after two warmups. All arms use 16 streams and the same microbatch split within each shape. The native memory arm is the previous map-only reader with temporal attention. C uses the full eight-observation reader with no temporal attention. Both memory arms include the prototype's separate perception and belief prepasses.

| Full update | P1.5 without place memory | Temporal attention + map reader | C |
|---|---:|---:|---:|
| 64 steps | 2.251 s | 2.667 s | 2.700 s |
| 256 steps | 8.608 s | 9.903 s | 9.639 s |

C and the previous memory reader are close. All 256-step updates completed, although both memory arms triggered allocator retries on the 6 GiB card. Median peak allocated GPU memory was 3.69 GiB for C and 3.70 GiB for the prior memory arm at 256 steps. The P1 schedule of 12,500 short and 3,125 long updates projects C at +2.45 hours versus no-place-memory P1.5 and about seven minutes faster than the previous memory prototype. These are throughput projections from a short warmed benchmark. The learned retriever and elimination of duplicated prepasses have not been separately timed.

The steady single-stream streaming microbenchmark uses a fixed synthetic 384-observation history with the actual fetch and sampler calls. Over 30 iterations, C takes 105.09 ms versus 114.62 ms for the temporal model with the map reader, about 8.3% less time. It includes retrieval and the native context write, and excludes the observation-store write, record and belief updates, the agent's decisions, and environment time. The full-payload reader is larger per denoising pass, so a reduction in stage count does not imply the same percentage reduction in total time.

Run `followup.sh world` for the C-408 held-out and budget comparisons and `followup.sh cost` for the cost arms. `summarize_cost` reports the recorded timing ranges and schedule deltas. C-408 checkpoint SHA-256 `6fb4d93ebe0d9a9fc42de3a36c074048f82b417b9c867c3464d337f4b496bcd7`.

## Zero guarantees trained to 800, a matched control, and smaller budgets (Claude's audit, 11-27 night)

C-408 continued for 392 updates with zero guaranteed slots and eight frames (Codex's run, 969.7 s). Added before its endpoint was read (PLAN.md): the latest-frame split (`latest_split.py`), a matched control (the same 392 updates on the same stream seed, groups and rates, with four guaranteed; `no_guarantees.sh control`, 1,100 s cap) and budgets that keep the two latest frames (`no_guarantees.sh budget2`). Same 832 DEV requests from 25 episodes throughout; episode bootstrap.

**The entering rank scores the latest frame zero by construction.** A frame's entering share is the share of the drawn view it shows and the previous frame doesn't (`frames.py`, `FrameMemory.facts`), which for the previous frame itself is empty. Without a guarantee the latest frame enters only on ties, when fewer than eight frames show any entering cell: 60.8% of requests. "All observations compete" doesn't hold under this rank.

**At frozen C-408 the zero-guarantee penalty is withheld information, not an unfamiliar fetch.**

| 0+8 vs 4+4, same weights | All requests | Latest frame fetched (506) | Latest frame missing (326) |
|---|---:|---:|---:|
| C-408, full percept | +1.57% [+1.14, +1.97] | +0.09% [−0.01, +0.28] | +3.19% [+2.29, +4.05] |
| C-408, previous cells after a move | +4.58% | +0.47% | +4.89% |
| C-408, lighting | +5.73% | −0.05% | +14.46% |
| C-800 trained zero, full percept | +0.44% [+0.12, +0.73] | +0.08% [+0.00, +0.23] | +0.84% [+0.20, +1.42] |
| C-800 matched control, full percept | +2.25% [+1.79, +2.68] | +0.08% | +4.63% |

97% of C-408's penalty comes from the requests that lack the latest frame. Training without guarantees taught the denoiser to make up much of it (+3.19% → +0.84% where missing); the reader's own allocation barely moved (previous cells, latest missing: null 0.18 → 0.19, old-frame share 0.61 → 0.59), so the compensation is elsewhere, route not measured.

**The matched comparison: training with guarantees gives the better world.**

| C-800 trained zero (read 0+8) vs C-800 control (read 4+4) | Change |
|---|---:|
| Full percept | **+1.00% [+0.48, +1.46]** |
| Fully noisy target | +0.02% [−3.24, +2.10] |
| Previous cells after a move | +2.73% [+2.11, +3.35] |
| Older revisits | +0.16% [−1.52, +1.75] |
| HUD | +0.79% [−0.90, +2.96] |
| Lighting | +1.77% [−0.03, +3.61] |

- Read with four guaranteed, the zero-trained model is still +0.56% [+0.14, +0.89] behind the control (older revisits +2.31%).
- Paired by update on the shared stream, its training loss is +1.42% (updates 10–100), +0.94% (110–200), +1.20% (210–270) above the control's, with no closing trend.
- The control improves on C-408 by −0.73% [−1.16, −0.30] (older revisits −2.36%, lighting −4.21%) and grows more reliant on its guarantees (+2.25% under 0+8).
- Against the native temporal world, the zero-trained model under 0+8 is +3.25% [+1.90, +4.50].

**Smaller budgets, frozen, keeping the two latest frames.**

| vs 4+4 on the control's weights | Full | Moved previous | Older revisits | HUD | Lighting | Recent frames fetched | Older-revisit coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4+4 | ref | ref | ref | ref | ref | 3.99 | 97.8% |
| 2+4 (6 frames) | +0.01% [−0.06, +0.06] | +0.12% | −0.02% | −0.61% | −0.41% | 3.47 | 97.8% |
| 2+2 (4 frames) | +0.10% [−0.13, +0.28] | +0.24% | +1.08% [−1.53, +3.55] | −0.85% | −1.19% | 3.45 | 97.5% |

With 2+2, the ranked slots take older frames when entering cells need them and otherwise the next newest. Zero-guarantee budgets (0+6, 0+4) behave the same way relative to 0+8 (−0.02%, +0.22%) but carry the missing-latest penalty underneath.

**Cost, same session, full P1 update harness, median of three after two warm-ups:**

| Full update | P1.5 without place memory | C, 8 frames | C, 6 frames | C, 4 frames (2+2) |
|---|---:|---:|---:|---:|
| 64 steps | 2.263 s | 2.521 s | 2.417 s | 2.362 s |
| 256 steps | 8.498 s | 9.456 s | 9.139 s | 9.015 s |
| P1 schedule (12,500 + 3,125 updates) | 15.23 h | +1.73 h | +1.09 h | +0.79 h |

- About 0.14 s of each 64-step memory update is the prototype's separate perception, belief and memory passes (0.017 + 0.065 + 0.060 s), which do not depend on the budget.
- Streaming per frame is unchanged by the budget (103.0–104.3 ms; sampling dominates).
- This session's 8-frame C is faster than the earlier session's (2.521 vs 2.700 s at 64 steps) while P1.5 agrees (2.263 vs 2.251 s); the earlier +2.45 h projection should be read with that in mind.

**What this says:**
- The frozen zero-guarantee penalty was the entering rank withholding the latest frame, not a reader unfamiliar with the fetch.
- Training without guarantees adapts the model but leaves it behind a matched control trained with them, by 1.00%, mostly after camera moves.
- Two guaranteed plus two ranked frames read about as well as four plus four at frozen weights (+0.10%, older revisits unresolved) and cut the P1 schedule by 0.94 h against eight frames.

**Limits:** one seed; the budgets are frozen-weight readings (no arm trained at four frames); the ranked slots are a fixed rule (entering share), so no learned retrieval is tested; self-fed dreams were not run for these arms; the compensating route for the missing latest frame was not measured.

Reproduce with `no_guarantees.sh audit | control | budget2 | cost` and `latest_split`. C-800 zero-trained is `run/unreserved/latest.pt`; the control is `run/reserved_control/latest.pt`. SHA-256: zero-trained `0ab1a0d750b39e3933942294dce485c9103d6081ea58fde68472e01fc562e6e9`, control `03d83b145eae9be60d475bede4d808da5c65a21b1f50292b3f38c1bdd04ddfa5`.

## Does a shared historical choice drown the cells that need history? (`granularity.py`, Claude, 11-27 night)

The user's question: are the cells that need historical information drowned out by the others, or is the problem redundancy? The separating test holds everything fixed except who chooses.

**Design (frozen C-800 control, Codex's DEV audit at 2 guaranteed + 2 chosen; 781 of 832 requests, 25 episodes):**
- **Read unchanged in every arm.** The frame score and age bias stay in every logit; they also set the read's level against the null, which has neither (the user's point). Only which frames each query may attend to changes (an inert per-query mask in `cache_free.py`'s read).
- **Matched per-query budget:** every query reads the 2 guaranteed recent frames + 2 chosen + the null, so the softmax denominator is the same in every routed arm.
- **Neutral pool:** every eligible stored frame (all frames before t − 2; median 190), not filtered for relevance.
- **One score:** the query's own affinity (content including its time key, place, screen and kind) without the bias column, logsumexp over the frame's tokens, averaged over heads. Each query's affinities become a softmax over the pool (one vote per query, Native Sparse Attention's group aggregation) and are summed over a group; the group's top 2 are chosen.
- **Arms:** one group per frame (all 91 queries); one group of the 62 map cells (others grouped as in block); 9 blocks of neighbouring map cells (3 columns × rows 0–1 / 2–3 / 4–6), with the other periphery tokens, the glimpse and lighting as their own groups; every query alone. References: the entering rule's 2 through the same pool path, and a dense read of the whole pool.
- **Checks:** only the target frame is evaluated (C has no frame-to-frame attention). Against Codex's full-window `ctl800_r2_k4` it matches to 0.005% of the full loss; the pool path reading the entering rule's 2 picks exactly Codex's fetched frames on all 781 requests and matches to 0.001% (lighting 0.9%: the numerical floor of a masked read over a large pool). Requests whose lane reset to a new episode later in the same chunk (51) lost their history in the store and are excluded from every arm.

| vs the entering rule (pool path) | Full | Fully noisy | Moved previous | Older revisits | HUD | Older-revisit coverage (level 0 → 6) | Frames gathered per drawn frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| Entering rule (2 + 2) | ref | ref | ref | ref | ref | 97.6% | 4.0 |
| Shared choice, all queries | +2.21% [+1.47, +3.21] | +2.73% | +0.04% | **+43.1%** [+27.8, +65.1] | +0.84% | 53.3% → 41.5% | 4.0 |
| Shared choice, map cells | +2.49% [+1.68, +3.58] | +2.85% | +0.02% | **+46.0%** [+30.8, +67.9] | +1.27% | 52.0% → 40.0% | 7.9 |
| Per block | +0.22% [−0.09, +0.60] | +0.03% | −0.09% | +4.9% [−1.4, +12.1] | +0.98% | 95.7% → 92.8% | 12.9 → 10.4 |
| Per query | +0.19% [−0.19, +0.70] | +0.28% | −0.16% | +3.3% [−3.3, +12.2] | +2.08% [+0.78, +3.65] | 100% | 46.0 → 29.7 |
| Dense pool (unmatched denominator) | +3.18% [+1.58, +5.37] | +4.58% | +0.76% | −2.9% | +9.04% | 100% | 189 |

Direct comparisons:
- **Per block vs shared over map cells: −2.21% [−3.25, −1.40] full, −28.2% [−38.7, −19.0] older revisits.** Per query vs shared over all queries: −1.98%, older revisits −27.8%.
- Shared over map cells vs shared over all queries: +0.27% [−0.01, +0.78] (older revisits +2.0%): the non-map votes are not what drowns the history cells.
- Per query vs per block: −0.03% [−0.25, +0.20] full, older revisits −1.5% [−5.4, +2.0], HUD +1.09% [+0.10, +2.17].
- Null share (level 0, previous / older revisit / new cells): entering 0.036 / 0.122 / 0.863; shared over map cells 0.036 / 0.463 / 0.858; per block 0.035 / 0.136 / 0.856; per query 0.035 / 0.098 / 0.853; dense 0.014 / 0.022 / 0.447. The routed arms keep the read's level on previous and new cells; the shared choice's older-revisit cells read the null because their frames weren't fetched.

**What this says:**
- **The history cells are drowned by the other map cells.** With the same score, the same per-query budget and the same read, one shared choice over the map cells covers only 52% of older-revisit cells (40% at high signal, as the content query sharpens the majority's preference) and loses 28% on them against a choice per block. The redundancy measured earlier (a frame's value depending on the set) is what a shared set looks like when it must serve many consumers; with a choice per block, no sequential selection is needed to reach the rule's coverage.
- **A choice per block or per query, from the read's own affinity, ties the hand-written entering rule** (+0.2% full, older revisits +3 to 5% with intervals spanning zero) with no nomination and no training to route.
- **The dense pool is not a valid upper bound:** reading every frame lowers the null everywhere (new cells 0.86 → 0.45) and costs 3.2% (HUD +9%, lighting +10%), the softmax-denominator effect Codex flagged.

**Limits:** frozen weights, so the affinity was never trained to route (the read was trained on entering-rule fetches); the routing score is full-resolution token affinity over the whole pool, not the compact pooled keys a real router would use before gathering (untested); one checkpoint and seed; per-block gathering touches 10–13 frames per drawn frame against 4 (cost not measured); 51 requests excluded for store resets.

Reproduce: `granularity slice | entering | frame | map | block | cell | dense`, then `granularity summary` (`run/granularity.json`).

## Which frames do the blocks retrieve? (`picks.py`, the user, 11-28)

The per-block routing of the previous section (full-resolution affinity, frozen control), recorded per group: its two picks, their ages and view relation to the drawn frame (the model's own relation table, `frames.relations`), and which of the block's cells they show. 781 requests; level 0 unless noted.

| Per block (9 map blocks, 18 picks) | Level 0 | Level 6 |
|---|---:|---:|
| Distinct frames among the 18 picks | 7.5 (median 7) | 5.3 |
| Distinct visits among them (runs of frames ≤ 2 apart) | 4.1 | 2.6 |
| Block pairs sharing at least one frame | 66% | 80% |
| A block's two picks: median gap / within 2 frames | 1 frame / 59% | 1 / 78% |
| Pick age: median (quartiles) | 4 (3–27) | 4 (3–5) |
| Newer pick's age, blocks holding older-revisit cells (7.6% of blocks) | **33** | 28 |
| Newer pick's age, other blocks | 3 | 3 |
| Older-revisit cells shown by their own block's picks | 95.7% | 92.8% |

- **The blocks retrieve clips of previously seen terrain, chosen by need.** A block's two picks are usually consecutive frames of one visit. Blocks without history cells take the next-newest frames (t − 3, t − 4); blocks that hold older-revisit cells reach back to the visit that last showed them (median 33 frames) and their picks show 96% of those cells.
- **They are not all different.** Neighbouring blocks often share a frame (66% of pairs); the 18 picks hold 7.5 frames from about 4 visits. Per query instead of per block: 38 distinct frames from about 15 visits. The shared choice over map cells takes t − 3 and t − 4 almost always (age quartiles 3–4).
- **Figures** (`run/picks_block_*.png`, four requests with several history cells): the drawn frame with its 9 blocks, its 2 guaranteed recent frames, and each block's two picks with the stored cells that show the block's cells outlined (from the relation table, checked numerically: the marks are the block's cells shifted by the relation's view shift).
- **Each block's picks come from views shifted toward it** (relation table, level 0): left-column blocks' picks show their cells 0.67 columns further right (the camera was further left), right-column blocks 0.57 further left; top-band blocks 0.76 rows lower, bottom-band 0.45 rows higher.
- Correction: a first version of the figures and of this statistic used the location code's binning unit as if it were a screen cell; both are recomputed from the relation table.

## Test 1: cheap scoring with compact keys (`granularity.py` block_mean, block_region)

The same frozen design, per block, with the full-resolution score replaced by compact keys a real router would score before gathering:

| Per block, scored by | Full vs entering rule | Older revisits | Older-revisit coverage (level 0 → 6) |
|---|---:|---:|---:|
| Full resolution (logsumexp over the frame's 82 tokens) | +0.22% [−0.09, +0.60] | +4.9% [−1.4, +12.1] | 96% → 93% |
| 11 region keys (DecMem: pooled per region of the stored frame) | +0.65% [+0.30, +1.05] | +13.3% [+7.5, +20.3] | 88% → 79% |
| 1 mean-pooled key per frame (Mixture of Contexts' descriptor) | +3.04% [+2.16, +4.31] | +52.1% [+40.3, +70.1] | 45% → 30% |

- **One mean key per frame breaks the routing.** A query matches one cell of a stored frame; averaging the key over 82 tokens dilutes that match into a footprint (the picks lose their spatial specialization). It is as bad as the shared choice.
- **Region keys keep most of it.** 11 pooled keys per frame (the 9 map blocks, the other periphery tokens, lighting; score = logsumexp over regions of the region's mean logit + log its size) cover 88% of older-revisit cells untrained, and are 7.5 times cheaper to score than full resolution. Test 3 trains with them.
- Mixture of Contexts and DecMem both count on training to sharpen pooled routing; that is what test 3 measures.

## Tests 2 and 3: the routed read trained through C's read (`routed.py`, `routed_summary.py`, `routed_profile.py`)

**Design.** From the frozen C-800 control, 392 updates for each arm on the same stream seed, Codex's continuation recipe (C.train: inherited weights at 1e-5, new `history_*` weights at 2e-4, the Mamba projection at 3e-5, fresh moments):
- **Routed:** 2 guaranteed recent frames + each block's 2 picks by the 11 region keys over every stored frame; only the union of picks is gathered (10–13 frames per drawn frame), each query masked to its 2 + 2 through C's unchanged read. Training only: each pick replaced by a random stored frame with probability 0.2 (Mixture of Contexts' drop-in and drop-off as a substitution that keeps 4 frames per query; it publishes no rates, so 0.2 is my choice). Store-reset frames read the standard pin.
- **Rule (matched control):** the entering rule's 2 + 2.
- **Checks:** the training path's region scores against an independent token-level computation: 3,110 of 3,132 groups pick the same two frames, max score difference 2.4e-3 (bf16). Its losses against the frozen pool path on the same requests: −0.017% full. With the router installed, the audit's causality and streaming checks pass. The first routed run ran out of memory at update ~31 (scoring grew with history length); the scores are now computed per lane in 256-frame chunks and the arm was retrained from the start.

**Test 2, cost** (same session, 12 updates each after the start, CUDA-synchronized timers): rule 2.25 s per update, routed 3.57 s (+58%); the router's scoring is 0.57 s and its picks and gather a further 0.18 s, the rest the larger masked read and its backward. Over the full 392 updates: 2.29 s against 4.06 s (+77%; scoring grows with history length).

**Test 3, held-out loss** (781 poolable DEV requests, episode bootstrap):

| Comparison | Full | Older revisits | Moved previous | Lighting |
|---|---:|---:|---:|---:|
| **Routed-trained (routed read) vs rule-trained (rule read)** | **+1.22% [+0.89, +1.61]** | +16.4% [+10.3, +23.3] | +0.85% | +5.0% |
| Routed arm vs its start (routed read) | −0.43% [−0.98, +0.08] | −2.0% [−5.1, +1.2] | +0.21% | +2.6% |
| Rule arm vs its start (rule read) | −1.00% [−1.47, −0.52] | −4.6% [−7.3, −2.4] | −0.66% | −1.2% |
| At the start: routed read vs rule read | +0.65% [+0.32, +1.04] | +13.3% | −0.01% | +1.1% |
| Routed-trained read under the rule vs rule-trained | +0.72% [+0.48, +0.95] | +5.1% | +0.91% | +5.0% |
| Rule-trained read under routing vs rule-trained | +0.83% [+0.44, +1.26] | +17.0% | +0.03% | +0.2% |

**Did training change the router?** No. Older-revisit coverage of the trained weights' region routing: 88.4% → 88.4% at level 0, 79.4% → 79.7% at level 6; 87–89% of the map blocks' picks are identical before and after training.

**What this says:**
- In this regime the routed read falls further behind the rule (+0.65% → +1.22%), and the routed-trained read is worse even under the rule (lighting +5%).
- **The test did not test learned routing.** The parameters that define the routing score (`mem_q`, `mem_kv`, `mem_rel`, `mem_place`) are inherited weights at 1e-5 in this recipe, and in 392 updates they did not move the picks. What was measured is the read adapting to a fixed router's picks (with 20% random substitutions) against a read adapting to the rule's. My design error: the router needed a learning rate that moves it (Mixture of Contexts trains 10–20k iterations at 9e-5), and a matched control at the same rates.

## Conditional historical evidence and small payloads (Codex, 11-28)

These probes reuse the frozen C-800 control, the fully causal history pool, the same 781 poolable requests from 25 DEV episodes, the same noise draws and two recent anchors. All old selectors take at most two frames per query block. The original router normalized each query's affinity over only the archive before adding the votes, so a query with abundant recent evidence still cast a full historical vote. In the conditional probe, each candidate's frame log mass competes against the learned null and the two recent frames. After choosing the first older donor, its mass joins the comparison for the second pick. The frame log mass preserves the reader's learned bias. This estimates conditional attention uptake, not measured marginal downstream utility.

| Frozen route | Full loss vs rule | Older-revisit loss vs rule | Older-revisit frame reach, signal 0 / 6 | Mean gathered frame union |
|---|---:|---:|---:|---:|
| 2+2 entering rule | ref | ref | 97.61% / 97.61% | 3.98 |
| Exact archive-only votes | +0.22% | +4.91% | 95.70% / 92.83% | 12.86 |
| Exact archive-only votes with native frame bias | +0.20% | +5.27% | 95.30% / 91.00% | 7.40 |
| Exact conditional block routing | −0.10% [−0.36, +0.22] | −0.78% [−6.51, +5.78] | 99.92% / 99.92% | 7.85 |
| Exact conditional shared across frame | +0.69% | +13.57% | 85.74% / 85.10% | 3.98 |
| Conditional, shortlist eight per block | +0.05% [−0.20, +0.40] | +1.87% [−2.89, +8.61] | 96.25% / 93.31% | 7.90 |
| Conditional, shortlist twelve per block | +0.05% [−0.20, +0.38] | +1.91% [−2.66, +8.45] | 97.13% / 94.26% | 7.90 |
| Conditional shortlist eight, eight tokens per old donor | +0.03% [−0.23, +0.38] | +1.85% [−2.93, +8.71] | 96.25% / 93.31% before token pruning | 7.90 |

The exact conditional arm is −0.32% [−0.50, −0.18] in full loss and −5.42% [−8.77, −2.72] in older-revisit loss directly against the exact archive-only block score. Restoring the frame bias on its own accounts for much of the smaller union. It does not provide the observed reach gain. Against that bias-only arm, the conditional point estimates are −0.30% full and −5.75% older, with intervals including zero. The conditional score still needs block-specific choices. Comparing fully noisy and level-six would preserve only 51.5% of complete map-block sets for the original region router, and 61.9% for the conditional shortlist eight. Freezing the picks across passes would therefore be a separate approximation to validate.

The shortlist probes use pooled projected keys and one query summary per block to propose candidates, followed by native token-level reranking only among those candidates. The conditional query summary weights cells by the null's share given recent evidence. The narrowed-payload arm keeps the two full recent observations and up to eight exact high-attention tokens from each chosen old frame. This brings the attempted historical payload from 164 to 16 tokens per block. The oracle token selection still scores the previously nominated frames at full resolution, and the evaluation uses the dense masked harness. These measurements establish the effect on held-out prediction, without establishing a cheap token search or a runtime speedup. The final column counts the union of nominated frames rather than the number of accessible tokens after narrowing.

The independent BF16 read microbenchmark (`packed_read_probe.py`) uses real group choices and synthetic Q/K/V at a representative shape (64 targets, 12 groups, 16-frame padded union, mean union 7.89). A naive explicit gather into four full frames per group matches the dense masked read to 1.9e-8 FP32 maximum error. It is slower on the RTX 3060: 8.27 ms versus 1.47 ms forward, 26.96 ms versus 5.53 ms forward plus backward. Copying shared keys into every group is an expensive way to obtain a sparse attention shape. This measures the read kernel plus gather, not archive scoring or a full P1 update. A usable sparse read needs shared recent values and indexed access to the small set of historical cells, rather than copies of full observations per group.

All checks ran with frozen weights and the same data. Training the proposer, actually fetching only the selected historical tokens, full-update timing, and self-fed recall under the new route remain unmeasured. Reproduce the arms with `routing_probe.py conditional`, `bias_vote`, `shared_conditional`, `conditional_shortlist --cap 8` or `--cap 12`, and `conditional_patch --cap 8 --tokens 8`. `routing_probe.py report` writes `run/routing_probe_summary.json`.

## Block size, overlap, and reuse of the existing scorer

All frozen read comparisons use the preceding C-800 control and 781 paired requests from 25 DEV episodes. The image is a 9×9 token grid with 7×7-pixel periphery tokens. The calibrated map query blocks have 5, 6 or 9 owned queries. There are separate groups for screen-relative fields, the glimpse and lighting. The shortlist budget counts candidate frames before exact reranking to two older donors. The payload budget counts tokens physically made visible to a block from each selected older donor, with both recent donor frames kept whole except for the stress test.

**Ordinary observations.** The fixed four, fixed eight, block-size and fixed sixteen payloads keep identical aligned-token reach on the older-revisit cohort, 96.25% at signal zero and 93.31% at level six. This is actual reach after masking source tokens, using the learned view relation to match source and target cells. In these 781 requests, 535 map blocks need at least one old cell, all between one and three. This panel rarely requires a complete old block's footprint. Four tokens versus eight changes older-revisit loss by only +0.08% [−0.10, +0.28], so four cannot be ruled out for this restricted distribution.

**Stress test.** Withhold both recent donors from the reader while keeping the record, belief, archive, noise, and older-frame selection procedure fixed across caps. Score aligned reach on 44,536 map-cell observations with some eligible historical donor. This is a controlled broader-need test, with more than the one-cell frontier to account for. The full old payload uses the same selected frames as the pruned arms.

| Tokens per selected old donor | Aligned token reach, signal 0 | Aligned token reach, signal 6 | Full loss relative to unpruned stress arm |
|---|---:|---:|---:|
| 4 | 91.09% | 88.39% | +2.38% [1.76, 3.14] |
| 8 | 99.25% | 98.68% | +0.07% [−0.02, 0.15] |
| Owned block size | 99.44% | 98.95% | −0.004% [−0.03, 0.02] |
| Full selected frames | 99.44% | 98.95% | reference |

The block-size payload retains the same available reach and makes about 19.5 historical tokens visible per query on average, versus 163 with the full payload in the stress arm. The four-token arm also raises older-revisit loss by 13.10% [8.52, 18.85] against the same unpruned stress arm. The block-size result is empirical, not a general guarantee that a top-token ranking always finds all aligned cells.

**Query geometry and shortlist.** A one-token halo expands the voters but keeps each query owned by the same block and keeps the read budget fixed. Older token reach drops to 93.55%/86.93% at signal 0/6, from 96.25%/93.31% without the halo. A single map-wide vote, which covers the calibrated map within the 9×9 token view, with full exact scores and no payload pruning, reaches 88.69%/89.80%. Its older loss is +14.04% [5.98, 22.84] versus exact local-block routing. The smaller shortlist of four instead of eight, with the same payload cap, adds +2.49% [0.65, 4.80] older loss. Shortlist width is a measurement of candidate recall and cost, separate from the spatial extent of a block.

**Existing rank as shortlist.** Keep the two recent anchors and propose eight candidates using the existing frame rank, followed by the same exact conditional block reranker and eight-token payload. The inherited learned frame score gives 89.24%/89.00% older-token reach. Its overall loss is +0.03% vs the 2+2 rule, with older loss +2.09%. The project's existing entering-coverage rank gives 98.49%/98.49% token reach, −0.075% overall loss and +0.24% older loss in this fixture. The latter is a strong Craftax control. It remains a coverage-based nomination rule. The compact learned-key shortlist similarly uses the reader's existing projections and contains no separate trainable frame scorer.

**Efficient exact reuse.** `fused_frame_scorer.py` keeps the original dot products, the masked log-sum-exp over each frame's native tokens, and the same two conditional block selections. It fuses the dot product with the token reduction, then selects both donors in a grouped GPU kernel. The frame dimension is dynamic. It introduces no learned parameters. In the full frozen reader it matches all 9,372 block-pair choices at each of the four signal levels, and the saved per-request losses are equal. Future-payload, streaming and glimpse-cascade checks pass.

| Candidate frames | Exact Torch score + two picks | Fused exact score + two picks | Complete picks matched |
|---|---:|---:|---:|
| 64 | 5.33 ms | 0.38 ms | 48/48 |
| 192 | 5.70 ms | 0.89 ms | 48/48 |
| 322 | 8.81 ms | 1.49 ms | 48/48 |
| 1,024, repeated bank for timing | 26.02 ms | 4.79 ms | 48/48 |

The timers use four real requests' already-resident Q/K tensors on the RTX 3060 laptop GPU, 91 queries and four heads. The large case repeats the real bank for a shape stress test. Timings are warmed GPU-synchronized medians. At 322 frames the scorer alone is 7.53 ms in the Torch FP32 reference, 5.38 ms in Torch BF16, and 1.57 ms fused. The fused score's maximum error against FP32 is 6.6e-6 on these fixtures. These timings exclude projecting and assembling archive keys, reading picked values, and the forward/backward of the rest of P1. The integration still uses the preexisting dense read harness, so it supplies quality equivalence and a kernel-level cost measurement without certifying deployment cost.

Reproduce the frozen arms with `routing_geometry_probe` followed by the case name and its `report` mode. The exact kernel arm is `fused_exact`. The probe saves selected real score tensors to `run/frame_scorer_fixture.pt`. `fused_frame_scorer` benchmarks those tensors and records `run/fused_frame_scorer.json`.

**Limits:** one seed; a fine-tune, not P1's from-scratch training; the substitution rate is unsourced; no self-fed dreams were run for these arms.

## Every cell fetching cells, or overlapping windows fetching sightings? (Claude, 11-28)

The user asked whether per-cell retrieval of stored cells fits the brain analogy, or blocks, perhaps overlapping. `token_read.py` (frozen C-800 control, granularity.py's harness: the same 781 poolable requests from 25 DEV episodes, noise and levels, the two recent frames read whole, the null always readable, C's read unchanged with frame score and age bias in every logit). Only what each query may read from the older store changes. `windowid` (the new vote code with each query alone) reproduces granularity's cell arm exactly (max difference 0). Paired, episode bootstrap.

**Who chooses** (whole frames, two older per query, granularity's vote):

| Choice | All vs rule | History cells vs rule | History reach, signal 0 / 6 | Neighbour overlap of older frames |
|---|---:|---:|---:|---:|
| Each cell alone | +0.19% [−0.21, +0.72] | +3.3% | 1.00 / 1.00 | 0.45 / 0.71 |
| Nine fixed blocks | +0.22% [−0.08, +0.60] | +4.9% | 0.96 / 0.93 | |
| Each cell's 3×3 neighbourhood (overlapping windows) | +0.11% [−0.23, +0.55] | +2.5% | 0.98 / 0.96 | 0.70 / 0.81 |

Windows against single cells: −0.08% [−0.29, +0.10]; against blocks −0.11% [−0.27, +0.05] (lighting −0.56% [−1.10, −0.11]). Who chooses decides little about the loss. Fixed blocks lose reach at their borders, as did Codex's owned blocks with a halo of voters (93.6%).

**What is retrieved.** Map-cell queries only; the HUD, glimpse and lighting queries keep the per-cell frame vote, so these arms isolate the unit retrieved for the place memory. Against the per-cell frame vote:

| Unit retrieved | Older sightings per cell | All | History cells | Moved cells | Lighting |
|---|---:|---:|---:|---:|---:|
| 2 whole frames (reference) | 2 | | | | |
| 18 3×3 patches (≤ 162 tokens), each cell chooses | 16 | +0.44% [+0.04, +0.82] | −6.64% [−11.13, −2.39] | +0.40% | +5.87% [+3.10, +8.68] |
| 18 3×3 patches, each cell's 3×3 neighbourhood chooses | 15 | +0.25% [−0.07, +0.57] | −6.67% [−11.08, −2.57] | +0.25% | +4.92% [+2.69, +7.17] |
| 32 single tokens (Memorizing Transformers' k) | 24 | +0.71% [+0.24, +1.18] | −7.16% [−13.51, −1.95] | +0.61% | +7.46% [+4.01, +11.12] |
| 164 single tokens | 72 | +1.73% [+0.96, +2.67] | −6.37% [−13.11, −0.71] | +0.83% | +8.94% [+4.59, +13.61] |

- Token selection: the dense read's attention probabilities summed over heads (Native Sparse Attention's aggregation), top K among older tokens. Patch selection: the same probabilities summed per patch.
- Many sightings of a place give the largest history gain measured on this panel. With 32 tokens, 64% of a history cell's tokens are its own place, from about 25 different frames.
- At a matched budget, chunks beat single tokens: 164 tokens are +1.29% [+0.80, +1.98] worse overall than 18 patches, tied on history (+0.28% [−2.83, +3.23]).
- Overlapping windows choosing patches beat each cell choosing patches: −0.18% [−0.33, −0.03], lighting −0.89% [−1.74, −0.11], history tied. Against 32 tokens: −0.46% [−0.63, −0.28], lighting −2.36%, history tied.
- **The cost is coherence with the present.** Lighting worsens with the number of distinct sightings mixed in: against the rule, with all queries routed, +0.5% at 2, +3.6% at 7, +6.7% at 16, +8.1% at 24, +9.7% at 72, +9.9% dense. In the map-only arms the lighting query's own read is unchanged, so the blend reaches the lighting prediction through the map tokens. It follows sightings, not tokens: 32 tokens from 24 frames cost more lighting than 162 tokens from 2 frames.
- When all queries retrieve tokens, the HUD worsens too (+5.7% at 32 tokens). The map-only arms remove that (−0.1%).

**Cost of the selection** (`cost_read.py`: real read queries and keys from the frame-scorer fixture, one lane's 64-frame chunk of 5,824 queries at once, PyTorch reference without fused kernels, warmed medians, per drawn frame; linear in the store size). Training frames' store sizes: median 180, mean 379, 90th percentile 1,030, 99th 2,140 frames (train split, episodes stop at 2,500). P1 draws 25.6 M frames per pass (12,500 × 16 × 64 + 3,125 × 16 × 256).

| Selection | 180 frames | 379 | 1,030 | 2,140 | P1, one pass at the mean |
|---|---:|---:|---:|---:|---:|
| Each cell, every stored token, top K | 1.11 ms | 2.35 ms | 6.16 ms | 12.79 ms | 16.7 h |
| Each cell, frame vote at full resolution | 0.75 ms | 1.53 ms | 4.11 ms | 8.72 ms | 10.9 h (Codex's fused kernel for this score is about 5× faster) |
| Each cell, 11 pooled keys per stored frame | 0.14 ms | 0.28 ms | 0.75 ms | 1.53 ms | 2.0 h |
| One pooled query per block, 11 pooled keys per frame | 0.019 ms | 0.039 ms | 0.10 ms | 0.21 ms | 0.28 h |

A second run reproduced these within 3%. The read of the selection with its gradient (naive einsum, 8 frames per timing, since 64 ran out of memory) costs 0.39 ms per drawn frame for 32 tokens per cell, 0.74 ms for 164, and 1.06 ms for 2+2 frames gathered per block. For per-cell retrieval the selection dominates. Per-cell retrieval over every stored token is withdrawn as a design: its selection costs 60× the region form and scales with every stored token.

**Limits:** frozen weights trained with two whole older frames per query, so the many-sighting arms hand the read a mix it never learned to weigh; one seed; untrained pooled keys were not quality-tested here (Codex: 11 region keys reach 88%).

## How would the coarse retrieval learn? (Claude, 11-28)

The user asked whether shared projections suffice, as in Mixture of Contexts, or whether the coarse read should contribute to prediction, as in Native Sparse Attention, and whether Gumbel Reranking or CLaRa would give pooled-patch selection a cheap, meaningful gradient.

**How the four train their selection** (primary sources):
- Mixture of Contexts (2508.21058): "while top-k itself is non-differentiable, the model learns indirectly through the attention mechanism on selected chunks". Unselected chunks are reached only by random context drop-in. No ablation isolates whether the router itself improves.
- Native Sparse Attention (2502.11089): the compressed attention is a gated output branch, and the selection scores are that branch's own attention probabilities (Eq. 8). Each branch has independent keys and values "to prevent shortcut learning". Its auxiliary-loss and parameter-free selectors both trained worse.
- Gumbel Reranking (2502.11116): a soft mask multiplies the attention weights of every candidate (relaxed top-k, τ = 0.5, κ = 1.0), so training reads all candidates.
- CLaRa (2511.18659): a straight-through top-k, Z = Z_hard + Z_soft − SG(Z_soft); the gradient substitutes a candidate's embedding into a selected slot.

**Credit fidelity** (`coarse_credit.py run | report`). Frozen C-800 control, granularity's requests, noise and levels; base read = the 2+2 rule. Up to 2 history and 2 other map cells per request (7,684 owners) and 24 candidate 3×3 patches each (8 the dense read weights most, 8 showing the owner's place, 8 random). The exact benefit adds that one patch to that owner's read and measures the world's full loss in fp32 (duplicate base replicas differ by exactly 0; median |benefit| 3.5e-5 of a base loss of 7.7). Each signal's push on the candidate's coarse score is computed from one fp32 backward at the base. Owner-level Spearman, episode bootstrap:

| Signal | ρ with exact benefit | History cells | Top-1 (chance 0.05) |
|---|---:|---:|---:|
| Gumbel Reranking's relaxed mask (−dL/dm at m = 0) | 0.896 [0.890, 0.901] | 0.930 | 0.78 |
| The exact read with the patch added, linearised | 0.897 [0.892, 0.903] | 0.935 | 0.79 |
| Native Sparse Attention's coarse-logit gradient (mean-pooled keys and values) | 0.292 [0.268, 0.313] | 0.376 | 0.19 |
| CLaRa's straight-through credit (slots = the owner's selected old patches) | 0.288 [0.275, 0.304] | 0.313 | 0.15 |
| Mixture of Contexts: pooled-score change after one step of the read's parameters (raw / sign) | −0.001 / +0.001 | −0.032 / −0.017 | 0.11 / 0.10 |
| Native Sparse Attention through mean-pooled copies of the read's projections (raw / sign) | +0.006 / 0.000 | −0.025 / −0.022 | 0.09 / 0.11 |
| The untrained pooled score itself | 0.001 | 0.019 | 0.11 |
| The full-resolution patch score (logsumexp of the owner's logits) | 0.006 | 0.048 | 0.19 |

- The Gumbel credit has the exact benefit's sign on 99.3% of the 65,118 candidates with |benefit| > 1e-4, with a median magnitude ratio of 1.09. The readings are the same at every noise level (0.89–0.90).
- Attention similarity is not usefulness. Even the full-resolution score ranks candidates by value at chance.
- Value is heavy-tailed. Patches showing the owner's place are worth 0.0062 on average (0.030 for history cells) against −0.00006 for the others, but only 51% of them help (others 43%), and "shows my place" ranks a cell's candidates at chance (0.017).

**Online fit** (`CC_FIT=1 coarse_credit.py run`). Four copies of a learned coarse key (Native Sparse Attention's form: an MLP over the patch's 9 keys with their positions in the patch, starting as the mean-pooled key), each trained online by one signal: Adam at 1e-3, about 1,900 updates. Each owner's candidates are scored before the update that uses them. In the second half, ρ with benefit is 0.00 ± 0.01 for every trainer, the exact-benefit ceiling included. **Inconclusive:** the pooled scores spread with a within-owner standard deviation of 2.3 against Gumbel Reranking's τ = 0.5, so the relaxed mask was nearly one-hot and the exact, Gumbel and CLaRa trainers got almost no gradient. The coarse-logit trainer (linear in the score) was not saturated and also learned nothing in this run. Whether a coarse key can learn the ranking from any signal is untested.

**Limits:** frozen weights; per-cell owners, not pooled window queries; the base is the rule, not a learned selection; first-order steps, not training; one seed.

## The ceiling, Gumbel's temperature fixed, and the existing keys (Claude, 11-28)

The user: run the ceiling and the fit with Gumbel's temperature fixed, and investigate the existing keys. `coarse_credit.py` with `CC_DUMP=1` saved the read's own keys, values, query and base output for the same 7,684 owners × 24 candidates, with each candidate's exact benefit, the four credits and its properties (`run/coarse_dump.pt`, not committed: 1.4 GB). `coarse_offline.py` fits on five folds by episode, so every number is on episodes the model never saw.

**The temperature.** Gumbel Reranking: κ "modulates the contribution of the reranker score" against the Gumbel noise. Our scores spread with a standard deviation of 2.3, so they are standardised within each candidate pool before κ = 1, τ = 0.5 apply. Fixed, the relaxation trains: the learned key reaches 0.78 of the best top-8 value on its training episodes, against nothing before.

Value captured is the chosen patches' total exact benefit over the best possible, pooled over owners. Random is 0.30 for the top 8 and 0.13 for the top 1.

| Ranking by (held-out episodes) | Top-8 value | Top-1 value | Within-owner ρ | Its training episodes, top-8 |
|---|---:|---:|---:|---:|
| The target-aware Gumbel credit itself (references) | 0.99 | 0.97 | 0.90 | |
| The untrained full-resolution score | 0.52 | 0.42 | 0.01 | |
| The untrained pooled score | 0.48 | 0.38 | 0.00 | |
| **Ceiling**, supervised on the exact benefit: NSA's key form | 0.48 | 0.37 | 0.01 | 0.76 |
| the same, an unconstrained MLP on the query and the patch's keys | 0.41 | 0.34 | 0.01 | 0.73 |
| + the patch's values | 0.34 | 0.44 | 0.00 | 0.76 |
| + the cell's base read output | 0.43 | 0.22 | 0.00 | 0.82 |
| **Signals** training NSA's key form: the exact benefit (relaxed top-8) | 0.32 | 0.34 | 0.01 | 0.81 |
| Gumbel credit (relaxed top-8) | 0.31 | 0.20 | 0.01 | 0.78 |
| CLaRa straight-through | 0.32 | 0.20 | 0.00 | 0.42 |
| NSA coarse-logit gradient | 0.19 | 0.17 | 0.00 | 0.37 |

- Every learned scorer fits its training episodes and fails on new ones, whatever trains it, the exact benefit included. The signal is not the bottleneck: at this data scale, no coarse key built from these inputs generalises a patch's value.
- The untrained full-resolution score beats every learned one.

**The existing keys.** Each part of the read's own logit, pooled over the patch, used as the ranking:

| Part | Top-8 value | History cells |
|---|---:|---:|
| Frame bias (frame score + age bias) | 0.54 | 0.62 |
| Place (rotary) | 0.50 | 0.57 |
| Screen + kind | 0.45 | 0.52 |
| Content + time key | 0.31 | 0.36 |
| Younger | 0.30 | 0.34 |
| Same lighting as the previous frame | 0.26 | 0.31 |

- The predictable part of value is already in the place and frame-bias parts. The content part carries none (random is 0.30).
- **Value is novelty.** Among patches showing the owner's place, the mean benefit is 0.032 when the patch's view of the place differs from the base frames' (cosine < 0.5), 0.0089 at 0.5–0.9, 0.0011 at 0.9–0.99 and 0.0010 at ≥ 0.99. That is a relation between the candidate and what is already read, not between query and key. The target-aware credit sees it through δ·(v − o), which needs the current error.

**Limits:** 25 episodes and about 6,100 training owners per fold, so generalisation at P1's scale is untested; frozen features; per-cell owners; single noise draws (the benefit includes the draw's own error); the candidate mix (8 top-scored, 8 own-place, 8 random).

## Gumbel-relaxed patch retrieval, full fine-tune of P1.5: not positive (Claude, 11-28)

`gumbel_patch.py` (design and checks in PLAN.md): P1.5 checkpoint 10, the whole model fine-tuned into C with Gumbel-relaxed patch retrieval for 1,000 updates.
- 4.2 s per update, peak 3.77 GB.
- The read's output weights grew from 0.007 to 1.26, so the world uses it.
- Mamba's reward forecast worsened by about 10% (0.283 → 0.310).

**DEV panel** (granularity's 781 poolable requests, the same noise and levels, episode bootstrap). Loss changes, first arm against the second:

| Comparison | All | History cells | Moved cells | New | Lighting |
|---|---:|---:|---:|---:|---:|
| Learned top-5 vs the same weights read by the 2+2 rule, update 500 | +0.34% [−0.17, +0.90] | **+4.83%** [+1.17, +10.00] | −0.05% | +1.46% | +1.72% |
| The same, update 1,000 | +0.45% [−0.12, +1.10] | **+8.79%** [+2.36, +17.23] | −0.22% | +0.86% | +1.65% |
| The pool of 20 read whole vs the rule (20 chunks each: budget matched) | +1.08% [+0.42, +1.82] | **+8.71%** [+2.56, +17.26] | +0.28% | +3.18% | +3.98% |
| Learned top-5 vs the pool of 20 read whole | −0.62% [−1.00, −0.20] | +0.07% [−2.17, +2.83] | −0.50% | −2.24% | −2.24% |
| Learned top-5 vs a random 5 of the same pool | −0.40% [−0.90, +0.12] | **−9.84%** [−14.51, −4.51] | −0.06% | +1.38% | +0.82% |
| Learned top-5 vs a pool of 20 random chunks (top 5 of it) | −2.58% [−3.43, −1.82] | **−28.84%** [−33.86, −23.56] | −0.18% | +1.62% | +3.46% |
| Learned top-5, update 1,000 vs 500 | −2.79% [−3.72, −1.95] | −15.42% | −1.00% | −2.57% | +3.67% |
| Learned top-5, update 1,000 vs C-800 (rule-trained C) | +4.75% [+3.51, +6.18] | +25.10% | +3.32% | +4.64% | +13.65% |
| Learned top-5, update 1,000 vs the native temporal world | +6.95% [+5.83, +8.45] | +22.60% | +4.38% | +5.59% | +17.75% |

**What the selection picks** (map groups, DEV panel):

| | Shows the group's own place | Shows a place the 2 recent frames miss | Needy groups served | ≤ 8 frames old | Mean age |
|---|---:|---:|---:|---:|---:|
| Learned top-5, update 500 | 0.865 | 0.088 | 0.395 | 0.466 | 33 |
| Learned top-5, update 1,000 | 0.899 | 0.085 | 0.395 | 0.549 | 23 |
| Its pool of 20, update 1,000 | 0.759 | 0.069 | 0.408 | 0.297 | 34 |
| Random chunks | 0.175 | 0.012 | 0.156 | 0.100 | 85 |

"Needy groups served": the share of map groups with a cell the recent frames miss that get at least one kept patch showing such a cell. **Corrected 11-28 (Codex's audit, `/tmp/saccade-gp-pool-audit`, checked against its counts):** this denominator includes cells never seen before, which no retrieval can serve, so 0.40 understates service. Restricted to the 2,140 groups whose missing cell some stored older frame shows, the pool of 20 serves 91.2% (1,951) and the kept top-5 87.8% (1,879) at update 1,000.

- **The retrieval learned real structure.** Its pool beats random chunks by 29% on history cells, and its ranking within the pool beats random by 10%.
- **It loses to the hand rule on its own weights, at the rule's budget too.** So the deficit is not the budget.
- **The deficit is a tail of groups, at both stages** (corrected 11-28; I first wrote that the pool rarely holds what history cells need). The pool misses the archived evidence for 8.8% of the groups that need it (189 groups in 39 requests), and the top-5 cut loses a further 3.4%. Codex's frozen probe on update 1,000, same requests and noise:
  - one witness patch swapped into those 189 pools, read whole: −7.01% [−12.78, −2.57] on archived revisits, against −0.02% for a patch from the same donor frame;
  - the witness offered to the learned top-5: 0 of 189 kept, predictions identical;
  - the witness forced into the fifth slot: −6.64% [−12.14, −2.42], leaving +1.57% [−1.89, +6.25] to the rule.
  The 6.9% figure above is a share of the pool's chunks, not of the needs.
- **Training moved the selection toward recent sightings of the own place:** kept ≤ 8 frames old 0.47 → 0.55, the training pool's share 0.16 → 0.27 over the last quarter. Service on the uncorrected measure stayed at 0.40.
- **Not the control's trigger** (the user: run the control only if this arm is positive).
- **Read, not tested:**
  - Chunks outside the deterministic top-20 never receive gradient (the dead-route problem Mixture of Contexts addresses with drop-in).
  - The value of a patch is novelty relative to what is already read, which a per-candidate pooled score cannot express (11-28 frozen study).

**Limits:** one seed; 1,000 updates from a fresh read with the temporal window removed (the whole model still trails C-800 by 4.8%); the eval-time budget differs from training's (5 against 20 soft-masked).
