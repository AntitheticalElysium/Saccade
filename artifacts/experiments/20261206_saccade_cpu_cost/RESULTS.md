# CPU cost audit and final v3 eye qualification

## Release and final comparison

Fit 49 exact next-reward alternatives and four visual comparisons on each TRAIN anchor after the final 12.8M-frame checkpoint and its monitor are available. The head fits on 512 native TRAIN episodes with a 176-episode nested comparison. CAL chooses the fit before either sealed panel. World and encoder weights are fixed. The sole rollout comparison is 80% learned gaze against uniform.

Both arms use the same full factual history up to twelve looks before the scored branch. Thereafter each controls its own gaze on the same real frames and actions. Matching the rendered history alone would make first-frame coarse steering identical by construction because gaze is chosen after the current coarse draw. The acquired-history test permits a first-turn effect from earlier looks, before measuring the later self-fed trajectories. It shares all command tapes and paired noise, and fixes the native four-step sampler. The 96 exact steering roots use all four archived branches and the original direction and displacement scorer. Events use the existing 80 death, 80 energizer and 302 event-free control starts, the same horizons and READY!/frightening rules. Resample by episode when estimating differences. The position and frightened-ghost readers are fitted on final checkpoint tokens from TRAIN, and report the factual accuracy ceiling on DEV.

The joint AP1 ramp is a separate question. Its release changes the world optimizer's incoming observations, which this frozen experiment cannot test. The previous matched Craftax schedule trials found less gaze concentration during the ramp, without a consistent final prediction gain. Retain the gated ramp for a real joint-learning test; use the intended 80% operating point for frozen qualification.

[Queue entry point](final_eye.py) · [Comparison and scorer](panels.py) · [Current queue status](run/final/progress.json).

## Benchmarks on frozen v3 checkpoint 08

These are CPU results on the Ryzen 5 5600H using three PyTorch threads. Hot-loop timings use interleaved arms. The trainer was active in the background and no experimental code launched CUDA. Files in saccade/ were left untouched. The full fine-tune and full production GPU timing are different experiments.

| Scope | Reference | Candidate | Verified equality |
|---|---:|---:|---|
| 49 reward/four visual teacher, three factual requests | 1,184 ms | 1,007 ms | Reward and continuation exact; visual max difference 3.6e-7 |
| 49 reward/49 visual evaluation, three factual requests | 5,508 ms | 4,590 ms | Reward and continuation exact; visual max difference 3.6e-7 |
| Denoiser-only prefill, three lanes and 24 committed frames | 963 ms | 289 ms | Final K/V max difference 6.2e-6 |
| Coarse-only sampling pass, three lanes and full cache | 39.94 ms | 32.23 ms | Output max difference 6.0e-7 |
| Temporal attention, two lanes × 64 frames, forward and backward | 187 ms | 163 ms | Bit-equal forward and input gradients on fixture |
| Temporal attention, two lanes × 256 frames, forward and backward | 873 ms | 737 ms | Bit-equal forward and input gradients on fixture |

The visual-look subset uses sharp encodings and posterior beliefs already computed while scoring all 49 reward choices. It still builds separate fine K/V for each intervened crop and evaluates all four future visual targets. The prefix cache only needs eight causal context frames with two temporal layers and a four-frame window. The record and Mamba still absorb the entire actual past. The coarse-only pass omits the nine current fine queries while retaining fine evidence in earlier cached frames. It does not alter the final fine generation or the cache commit.

Sharing current-frame physical K/V across the hypothetical looks is also exact to float tolerance. The fine-only branches rebuild their own fine K/V and the future queries still use each branch's belief. Across three separate requests, native versus shared took **2.34 vs 1.59 s** at 16 visual alternatives and **5.57 vs 3.25 s** at 49, with identical reward and maximum visual difference 8.9e-7. At four alternatives the shared physical pass took 1.28 s against 1.24 s for sharp/belief reuse alone. The queued fit therefore uses the simpler reuse for sparse training and both forms for dense validation. Optimizing the head itself has little impact on the frozen fit. Its 700 optimizer steps took 4.0 seconds on the prelabelled 512-site tape. [Physical branch reuse](teacher_sharing.json) · [Head-only cost](head_fit.json).

Replacing stacked overlapping K/V windows with strided views is the most promising general denoiser change. Materialized storage per K or V fell from **59.4 to 12.6 MiB** at 64 steps and **237.5 to 48.2 MiB** at 256 for the two-lane fixture. The attention equations, token order and mask are identical. This does not establish what the CUDA SDPA back end does with these strides or certify GPU gradients. The experimental port covers the student branch; the teacher reads a different current-frame K/V, so its exact sharing needs its own work. Producing the local mask directly saves only 0.16 ms in the 256-step fixture. Reusing the actual sharp image crop removes a duplicate extraction in the loss path, which occupied a few milliseconds and does not dominate.

An isolated repeat on two lanes and 20 new frames gives 4.36 versus 4.34 s for the whole loss and backward. The candidate combines the view, local mask and crop reuse. Losses are bit-equal and the largest parameter-gradient difference is 1.82e-12. Other paired runs under shared host load moved both directions. Reusing the student's detached record projection across the two v3 bootstrap teachers preserved the measured loss but did not add a measurable full-update win in the four-arm comparison. The proven benefits here are localized resource reductions. They do not establish a whole-world speedup. [Isolated full loss repeat](training_view_isolated.json) · [Record projection comparison](training_project_reuse.json).

[Native-kernel benchmarks](optim.json) · [Temporal window forward/backward](window_attention.json) · [Loss-entry-point profile](training_view.json).

For one interactive CPU stream, an interleaved eight-frame replay measures **158.3 ms/frame uniform and 167.8 ms/frame learned** with the native generation path, about 6% for the eye on this tape. The physical-only path plus reused record projection is **131.5 ms/frame uniform and 149.0 ms/frame learned**. Each optimization comparison used the same commands, gaze sampling and diffusion draws, with exactly the same selected crops and close generated periphery on this short replay. This excludes display rendering. The sealed comparison uses native generation to avoid making a long-horizon quality inference from eight frames. [Interactive timing](rollout_latency.json).

## What transfers from the papers

DeepSeek V4.1 Flash §2.3 reuses already-computed K/V and retrieval indices while computing fresh layer queries. The corresponding exact opportunity here is sharing an invariant branch's features and preserving the varying work. DeepSeek also changes its trained architecture and quantizes K/V; those steps offer no zero-regression guarantee for these checkpoints. Its long-context index compression is poorly matched to four recent frames. The old four-store AP1 cost audit already checked the architectural analogue with the eight independent read layers.

Hydragen §3 splits common and branch-specific attention, preserving the softmax by merging the two log normalizers. On a Saccade-sized kernel with 380 past keys and 86 physical queries, repeated versus shared prefix took **1.05 versus 1.16 ms** for one branch per factual lane, **5.95 versus 4.25 ms** for four, and **19.55 versus 15.09 ms** for sixteen. This is a kernel comparison on matching shapes, not a full eye speedup. Use the idea for repeated counterfactual queries, rather than single-frame serving. FlashAttention motivates reducing memory traffic without changing attention; the window view removes the duplication before SDPA. PagedAttention addresses an allocation regime not present in this four-frame cache. Mamba-2's state-space duality suggests scans when their cost matters, but not a reason to replace the existing GPU Mamba-3 kernel based on the CPU reference.

[DeepSeek V4.1 Flash](https://arxiv.org/pdf/2609.19969) · [Hydragen](https://arxiv.org/html/2402.05099v2) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [PagedAttention](https://arxiv.org/abs/2309.06180) · [SSD](https://arxiv.org/abs/2405.21060) · [Shared prefix measurements](shared_attention.json).

## Broader code and existing production timing

A small factual v3 forward/backward through the actual loss entry point identifies the denoiser student and both bootstrap teachers as the largest combined component. On the 2 × 20 timed profile they occupied roughly 1.57 seconds of a 2.39-second forward. Backward was 2.70 seconds, which includes checkpoint recomputation where configured. Foveal encoding was 236 ms, Mamba about 368 ms on the CPU reference, and the record recurrence and pixel terms smaller. Duplicate role-routed Mamba passes enforce different encoder gradient paths; eliminating one without preserving gradient routing would change the objective. Prefix percepts are recomputed after weight updates; blindly reusing detached previous-update encodings would introduce stale representations. Place-store math is absent from this Pac-Man checkpoint.

The best existing full Craftax AP1 GPU smoke compared 2.809 vs 3.284 s at 16 × 64 and 10.742 vs 12.655 s at 16 × 256. That is **+17.4% projected** over the 25.6M schedule, or approximately **+3.31 h** if the controller stays active. It includes regular sparse teaching and the actual joint rollout; it excludes monitor/save time. This is a short staged Craftax run, not Pac-Man throughput or a completed AP1 run. Pac-Man uses 96 × 96 crops, and the head-only fit here does not add world updates. The historical AP1 memory comparison with four instead of eight stores was already benchmarked at the two real training shapes. The FP32 value-side optimization is distinct from reducing covariance precision or removing readers.

[AP1 trainer GPU reference](../20261205_ap1_canonical_preflight/RESULTS.md) · [Memory profiler](../20261202_t3_shared_stores/RESULTS.md).

## Conditional eye compute

Drawing the uniform-versus-learned coin before scoring gives the same marginal policy. A matched CPU fixture first computes the selector on every lane and then applies the coin, or computes it only on learned lanes. Both choose identical crops with the same coin and categorical draws. At 16 lanes over 12 frames, selector time changes from **2.61 to 0.56 s** at the 20% rung and **2.06 to 1.57 s** at the 80% rung. The realized learned shares on those tapes were 21.9% and 74.0%. These numbers exclude Mamba assimilation, visual sampling and label generation. A single deployment stream can take the uniform branch cheaply. For joint AP1, the present fixed-shape CUDA graph also emits exact marginal propensity and feature snapshots. Skipping the selector on uniform lanes would need a deliberate trace contract and a capture-compatible routing test. The CPU fixture supplies neither. The final comparison uses the original mixture. [Conditional selector benchmark](mixture.json).

## Verification and cost envelope

The three-site optimized collection CLI and the steering/event runner smoke tests completed on checkpoint 08. The full CPU suite produced 92 passes and eight CUDA skips. Chromium's renderer test was blocked at sandbox launch and passed in isolation outside the sandbox. Only experiment files are changed. Final sealed scoring waits for checkpoint 10 and its recorded monitor, then verifies the full frame count and SHA-256 before fitting.

A frozen head fit and its factual label checks are a minutes-scale CPU job. The sealed pair has 66,676 generated frames across both policies and panels, plus factual acquisition and reader fitting. It dominates the CPU wall time. Steering and event results will each appear in the final queue directory. The world stays frozen throughout the qualification.
