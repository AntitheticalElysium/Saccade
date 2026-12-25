# Shared memory before the next AP1

21–22 December. **The mixed corpus has a measured path to a projected 13.40–13.83 hours for 25.6M observations.** The faster writer preserves the core spatial skills in matched continuations. An ordinary-frame warning, sensitivity to repeated recall and measurable numerical drift keep this a candidate. No canonical changes or AP1 launch. All tests used the existing environment.

[Initial plan](PLAN.md) · [Implementation and reproduction](METHOD.md) · [Scientific background](RESEARCH.md) · [Recount from saved samples](audit.json)

## What to keep

| Component | Choice for integration review | Deciding measurement |
|---|---|---|
| One experience history | Keep the measurements once, with time, life and observed motion. Keep mutable interpretation separate. | The two readers coexisted in [Phase 5](../20261221_phase5/RESULTS.md). The current consumers still read distinct fields. |
| Spatial retrieval | Two softmax and two ordered heads, all eligible views, learned match and log age. | Neutralizing age alone cost 2.69 points on revision [1.61, 3.86]. |
| Belief retrieval | A normalized positive-kernel table, with a five-step queue and no explicit age multiplier. | Removing the slope was unresolved. Overlapping fields gained 0.000032 nats, far below the 0.0005 criterion. |
| Acquisition | Test a derived spatial view from each scored layer. Preserve the unmodified observation. Let only the spatial reader use the signal level. | 16% shorter matched fitting time. The extra ordinary check and obstruction passed. The original ordinary warning remains. |
| Discontinuity | A legally passable home in the current game, signalled life change and separate world reset. | The former hidden flag used simulator geography. The new sensory matcher harms prediction over eligible resets. |
| Resume | Serialize the delay queue, stored measurements, projections, code settings, eye and RNG state. Pin seven Mamba kernels. | Exact replay across the length switch with the fast learner. |

Claude was right about the hidden spatial eligibility condition and about the distinction between compatibility and development. I corrected the earlier disclosure where the historical implementation lives. The shifted and permuted evidence effects do not add linearly. The proposed 90/10 split is a useful intuition about the sizes of two interventions. It cannot apportion the information causally. A single-step shift can leave the evidence almost unchanged. Joint performance also leaves open whether one reader will learn to use fields supplied by the other.

## One pass and the meaning of a write

![The writer comparisons](writing.png)

The older T3 update weighted an observation inside a regression. In the append-only history the analogue is to attach the physical signal to a derived feature. The scored student supplies the features once at blocks 1, 3, 5 and 7, before each block's memory injection. At retrieval the spatial heads add log(0.1 + 0.9 × signal) to their logits. The factor rescales softmax mass and stick acceptance odds. The old learned strength head made the frozen result worse. There is no new shared write gate. The bootstrap passes do not commit. The model still pays for bootstrap training, eye acquisition and active credit.

Two matched continuations each saw 165,888 observations over 411 updates. Changed-place accuracy was 82.94% with one pass and 82.38% with an isolated writer. Recovery after occlusion was 98.96% in each. The original 192 ordinary targets cost 2.30% more periphery error [0.14, 5.46]. A subsequent distinct 3,072-target sample on the same 96 maps gave −0.18% [−0.39, +0.03]. Sleep error was +4.16% [−0.36, +10.48]. The larger sample narrows an estimate of typical behavior. It cannot erase the earlier result or settle uncommon situations.

There is a subtle feedback path. Even before a layer receives its own read, earlier layers have received theirs. Removing that influence while encoding the sources and restoring normal retrieval for the target **improved revision by 1.09 points**, at a cost of 0.16% on the additional ordinary cases. Retain the isolated acquisition path as the reference if the interpretation must also be independent of retrieval. No autonomous dream-quality claim follows. [Detailed writer results](WRITER_RESULTS.md) · [Intervention](trace.json)

## Time, location and the next environment

![Actual prediction gains and positive controls for time](time.png)

The age term asks whether two equally good matches should be treated differently because of their delays. The fitted belief slope slightly favored older entries. Both the overlapping interval code and relative phasors could answer imposed timing questions. They did little for next reward and survival. The age-free table reproduces a direct zero-age read to a maximum message error of 2.68e−7. This accelerates one consumer only. Keep the measurements and their timestamps for future questions. [Results](TIME_RESULTS.md) · [Biology and robotics](RESEARCH.md)

I reproduced all 376 unusual respawns in 6,467 later lives. Each had an occupied initial tile. A four-observation visual estimate corrected 53 of 58 shifts on the tested panels and introduced 12 false corrections. Eight frames after reset the true offset would improve periphery prediction on shifted starts by 6.9%. The learned offset gave an uncertain 2.3% gain there, with 27.8% higher error on false corrections. The net effect on 2,800 eligible starts was adverse. Reserve a valid home as an explicit game rule if acceptable. Otherwise keep uncertain coordinates in a separate local frame. Test gradual odometry drift and lost tracking separately before trusting reversible alignment on a rover. [Audit and forecast interventions](ORIGIN.md)

## Training cost

The older 31.6–32.1 h figure extrapolated a partial 768-step continuation. World 1's historical update and release figures sum to 14.85 h. Neither is a paired speed control. The new timings ran the actual learning kernels on a 6 GiB RTX 3060 laptop. They use trained states for performance, the full 16-stream width, the current movement head, real RGB perception, both memory paths, denoising, bootstrap where scheduled, pixel and outcome losses, the active controller, teaching updates and optimizer. The mixed fixture uses eight original and eight persistent streams. The persistent streams come from the existing counterbalanced corpus. The final corpus and its production loader were unavailable.

| Population and draw | Shadow 64, s | Active 64, s | Active 256, s | Updates, h | Including allowances, h |
|---|---:|---:|---:|---:|---:|
| Mixed 41849 | 1.525 | 1.971 | 7.139 | 12.421 | **13.405** |
| Mixed 781206 | 1.587 | 1.993 | 7.474 | 12.843 | **13.826** |
| Mixed 41849, quieter repeat | 1.498 | 1.866 | 7.082 | 12.116 | 13.100 |
| Persistent 41849 | 1.530 | 1.922 | 7.186 | 12.367 | 13.351 |
| Persistent 781206 | 1.682 | 2.047 | 7.850 | 13.415 | **14.398** |

The two main draws for each population cover 483,328 total observation slots in 12 trials, including the first cold update of each trial. Each short trial spans 2,496 time steps per stream, each long trial 2,560. They reuse trajectories across modes. For pricing I excluded each cold update and used the historical teaching frequency and 5,000 / 7,500 / 3,125 update counts. The first mixed repetition overlapped background Git packing. Its repeat is a contention check. These draws are not a confidence interval.

The allowance is 59.0 minutes. Ten releases use 24.9 minutes, based on 149.22 seconds for a real old-world panel, down from 192.48 seconds with exactly the same logged scores. The release panel retains its original memory-free scoring contract. Ten 64-world monitors use 21.1 minutes from a 16-world batch proxy. A conservative serial charge for the old input loader adds 11.1 minutes and startup, initial fit and checkpoint allowance adds 2 minutes. There is no charge here for S1, collection, offline construction of candidate lists or failures. The full startup and new production monitor have not been measured. Earlier eye publication at the first checkpoint would put the heavier mixed estimate at 14.11 h. Charging 128 monitor worlds instead yields 14.08 h. These sensitivities matter more than the final few kernel improvements.

On the heavier mixed draw the active long update cost 1.825 ms per frame, with 1.503 for world forward/backward including batch work in that stage, 0.290 for preparation and gaze, 0.031 for teaching and 0.001 for optimizer application. The two mixed draws averaged roughly 76 and 148–151 eligible sightings per query. The heavier persistent draw reached 229. The cost of the visual path grows with revisits. Generalizing the timings requires measuring that distribution on the final sampler.

[Timing plan](TIMING_LOCK.md) · [Accounting](COST_POLICY.md) · [Raw breakdown](benchmarks.json) · [Projection](clock.json) · [Release scores](release_reused.json)

## What paid for it, and the cost in quality

* Ordered attention streams all eligible sightings, recomputes reductions in backward and keeps derivatives only for the live training graph. Newest-first order and empty choices remain. The kernel uses a learned spatial clock, accelerated by interpolation on the calibrated interval. The largest relative output errors over the tested float32 fixtures were 2.01e−7 with direct evaluation and 7.71e−6 with interpolation. BF16 differences reached 0.136%. Check the approximation against the direct clock during training. The bound can change as the clock learns.
* On the GPU only the active projections have to stay beside the learner. Immutable raw history can move to host memory. Earlier full-residency and long-lived record activations exhausted the 4.32 GiB allocator cap. The final mixed trials peaked at 3.83 GiB allocated. The record recurrence and carry stay in FP32. Projected inputs are cast once and the continuing boundary is cloned to free the full activation. This recovered the two-way short-stream split. The long phase uses eight microbatches. No list was clipped.
* Fusing modulation, injection and record operations and caching eye work improved short throughput. The early live screen moved from 2.479 ms per frame to 1.752 in the short benchmark. The shortened independent writer took 1.940 in a separate short trial with a different number of warm updates. These short runs do not span the final workload. Disabling PyTorch debug filling retained deterministic algorithms. It is safe only with fully initialized inputs. Full checks should retain a debug-fill reference.
* I compared 16 real updates with the direct and accelerated implementations, using 24 map roots × four conditions, 512 observations each, before and after fitting. With live looks after adaptation, periphery error rose **0.374%** [0.351, 0.395], glimpse error rose 0.054% [−0.166, +0.270], and reward plus continuation loss changed by −0.000176 nats [−0.000418, +0.000051]. Fixations differed on 2.54% of observations. With identical looks periphery error rose 0.382%. The change is below the 1% warning. These are small, real numerical effects and cannot establish full-training parity. This comparison keeps the writer fixed. Do not add it to the separate writer intervention.
* In a fresh process I resumed after four 16 × 64 updates and replayed two 16 × 256 updates with the live eye. All recorded model, optimizer, sensory and projected memory, delayed belief table, carry, controller, trace, log and RNG fingerprints matched before and after. The prefix included eight deaths, the compared suffix 35 deaths, 8,192 observations and two teaching packets with 16 sites each. NumPy arrays were compared with all bytes included. This verifies the tested switch and restart on one stack. Production resume at an arbitrary new-corpus offset remains an integration check.

[Quality plan](ENGINEERING.md) · [Measured comparisons](qa_fused_comparisons.json) · [Stage checks](changes.json) · [Uninterrupted](resume_save.json) · [Restarted](resume_replay.json)

## Decision before launch

Keep one factual history. Bring the optimized readers and the derived view into an isolated integration check. Reprice the final sampler at full life length with its monitor, check the hidden registration flag is absent, and verify the interpolation against exact clock evaluations during learning. Retain ordinary, revision, obstruction, sleep-tail and self-fed tests. The heavier mixed estimate has only 10.4 minutes to spare. I would use the mixed version for that check. I would not promise a 14-hour deadline or declare long-run quality unchanged on these data.
