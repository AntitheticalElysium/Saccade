# The place memory, simplified: results (2026-11-25)

Plan: `PLAN.md` (commit 7231a3a7). Code: `place.py`, `world.py`, `config.yaml`.

## Stage A and its gates (commit 2d88ecc1; `stage_a.log`, `gates.json`)

Stage A took 86 s; the gates 9 s. **All three gates pass.**

| Gate | Bar | Result |
|---|---|---|
| 1. The code's consistency (loop, order, composition, decoding) | exact up to float error | max errors 0, 3.8e-6, 4.8e-7, 2.4e-7 |
| 2. Coverage with the sense (14,041 revisit cells) | ≥ 0.95 | **0.957**, 23.6 of 25 slots occupied |
| 3. Motion on the DEV panel's real inputs, sampled: moves / blocked / 16-step position | ≥ 0.964 / 0.965 / 0.85 | **0.976 / 0.978 / 0.864** |

- **The code's spacing is 0.989 cells, so WIDTH is 0.495.** The calibration sees the 62 world cells it expects, with
  offsets exact up to a constant.
- **The motion model.**
  - Every restart learned the five moves as its prototypes, `(±1, 0)`, `(0, ±1)`, `(0, 0)`, with residual scale 0, so
    the codebook size of 16 merged to Classic's five outcomes without the old tightness rule.
  - The 16-step selection chose seed 2.

    | Seed | 16-step position within tolerance | Blocked steps right | Within-tolerance log-likelihood |
    |---|---:|---:|---:|
    | 0 | 0.865 | 0.947 | −0.020 |
    | 1 | 0.793 | 0.880 | −0.041 |
    | 2 | **0.872** | **0.972** | −0.020 |

    It is also the likelihood's best, by 0.0004.
- **The view key with soft targets.** Its top-ranked earlier view shares 54.2 world cells with the query, against 57.3
  for the best available, out of 62.

## Optimisation, part 1: the read as a pure function (`optimise_check.py`, `optimise_check.json`)

- **The setup.** 16 panel episodes of 400 frames with the sense. Features compared at every 25th frame; timings are ms
  per batched step of the whole memory (move, recall, remember).
- **The refactor is exact.** `read_core` is now a module-level pure function taking its tensors, and the frame count
  comes from the host. Against the gated version (2d88ecc1), the maximum feature difference is **0.0** and **100%** of
  candidates are identical.
- **Compilation (`torch.compile`, static shapes per bucket) is not equivalent, so the read stays eager.**
  - It was faster: 3.51 ms against 4.82 eager.
  - But only **83.3%** of candidates matched, with feature differences up to 23.
  - The first pass spent 74 s compiling the buckets.
  - Fused arithmetic changes the near-ties among similar codes, and the read ranks by those.

| ms per batched step (16 lanes) | Gated | Refactored, eager | Compiled |
|---|---:|---:|---:|
| Move, recall, remember | 4.64 | 4.82 | 3.51 |

**Where the time goes** (`prof_memory.py`, `prof_memory.json`; `prof_read_ops.py`):
- Move plus remember costs 0.97 ms wall and 0.24 ms on the GPU (70 kernels).
- With the read added, it is 5.34 ms wall and 3.10 ms on the GPU (335 kernels).
- The read's GPU time is spread thin: the 18 costliest operations total 2.35 ms. The largest:

  | Operation | ms per step |
  |---|---:|
  | sgemm | 0.36 |
  | elementwise add | 0.25 |
  | max-reduce | 0.20 |
  | 14 device-to-device copies | 0.17 |
- **Each step does little arithmetic over 16 lanes, in many small kernels.** Part 2 shows that running these kernels,
  not launching them, is most of the cost.

## Optimisation, part 2, and the matched benchmark (11-25)

### The benchmark (`bench_p1.py`, `bench_p1.json`)

- **What it times.** A full P1 update on P1.5's own checkpoints (ckpt_04 at 64 steps, ckpt_10 at 256), with P1's
  micro-batches (2 and 8), the whole world trainable, the harmoniser's loss and the chooser of the time, as
  `20261123_step_costs/training_perf.py` does.
- **The memory arm adds:**
  - the chunk's perception without gradient;
  - the memory phase (move, recall, remember over the 16 streams);
  - the read and the motion input in the denoiser;
  - their parameters in the optimizer.
- **Protocol.** Three warm-up updates, then medians. The arms ran back to back, because the laptop GPU drifts with
  heat: the same native 64-step update took 2.14 s cool and 2.36 s warm.

| Median s per update | 64 steps | 256 steps |
|---|---:|---:|
| P1 without memory | 2.44 | 9.20 |
| P1 with memory | 3.14 | 12.63 |
| Overhead | **+0.70** | **+3.43** |
| … perception for the memory | 0.02 | 0.07 |
| … memory phase | 0.39 | 1.99 (with one 1.8 GiB copy to pinned host memory) |
| … the read inside the world update | 0.30 | 1.37 |
| Peak reserved, GiB | 4.74 against 3.83 | 4.76 against 3.96 |

- **Over P1's 12,500 short and 3,125 long updates: about 5.4 h over the 15.31 h, against the +2 h budget.**
  - Memory phase 3.1 h, the read inside the world 2.2 h, perception 0.1 h.
  - The perception pass can be shared with P1's own in integration.

### What changed (no change to what is computed, except where stated)

- **The denoiser's read is computed per tile of 16 frames and recomputed in the backward.**
  - Without it, the memory arm ran out of memory at both shapes with P1's micro-batches, not only at 256 steps.
  - Each frame's read is independent, so only rounding changes. Between two eager tile sizes (8 and 16) the
    outputs and gradients differ by 0.001-0.006 relative, bf16's own rounding.
  - Tile size barely moves the time (88-94 ms per micro-batch of 8 × 72 frames), while the extra memory goes from
    1.78 GiB untiled to 0.43 GiB (`prof_denoiser_read.json`).
- **The memory's read is replayed as a CUDA graph per bucket in training** (`PlaceMemory(graphs=True)`, used by
  `StreamBatch`; `graph_check.py`, `graph_check.json`).
  - Features and candidates are **bitwise identical** to eager on 41 compared frames.
  - It saves 15%: 4.82 → 4.11 ms per batched step.
  - The read is about 270 small kernels in sequence, so their execution, not their launch, is most of its cost.
- **The running calibration's distances are one batch per step.** Only the summation order of its sums changes. The
  prefix cache is indexed from the host, which removes three device syncs per step.
- **A bug fixed in the readings.** `load_world` froze the model before `install` added the read, so the read's
  weights still required gradients. Reading 1 then built an autograd graph through every context frame and ran out
  of memory in the smoke. Values were unaffected. Both smoke readings now finish (24 s and 27 s on 8 episodes).

### Tried and not adopted

- **Batching the memory's reads over time.** The read never feeds the recurrence, so a chunk's reads can run after its
  writes.
  - Its work grows with the queries: the pairwise one-view-per-place check over 512 nominated views, and the cell
    matching. Four frames together cost 3.3 ms per frame against 4.2 ms one at a time.
  - It is not exact. Even with the exact-tie variant below, batched reads matched per-step reads on only 99.98% of
    valid candidates. It was not measured on the committed read.
- **Compiling the denoiser's read** (`denoiser_read_check.py`, `denoiser_read_check.json`).
  - It is equivalent: outputs and gradients differ from eager by 0.001-0.006 relative, the same as between two eager
    tile sizes.
  - In isolation it is faster: 75.7 ms against 99.7 per micro-batch with gradient, 5.5 against 8.1 ms per teacher
    pass. That is about 50 ms per 64-step update. Dynamic shapes were slower (182 ms).
  - Its full-update test (world update 2.53-2.56 s) is **unresolved**. It ran at a different GPU temperature from
    both eager runs (2.40 cool, 2.66 warm), and new teacher-row counts recompile on the way (one 5.2 s update). It
    is left out for now, as a candidate of about 0.4 h for integration.

### The read's ties (`diag_ties.py`, `diag_ties.json`; a property of the committed read, unchanged)

- **The newest sighting is often not the one kept.** On the coverage gate's 14,041 revisit cells (coverage 0.957),
  the newest earlier sighting of the right place is among the candidates on only **61.8%** of covered cells.
  - The newest right-place candidate is on average 9.7 frames older than the newest available sighting. It is
    older on 38% of covered cells and more than 50 frames older on 3.2%.
  - The median place has 24 earlier sightings; 70% have more than 12. The read keeps 7.1 right-place candidates.
- **The cause.** Right-place candidates differ in similarity by a median of 0.0024 (90th percentile 0.0048).
  - That comes from where in the view the place was seen: the learned camera code is not an exact translation.
  - Similarity, not recency, therefore picks among sightings of one place.
- **The intended tie-break doesn't work.** It was 1e-6 × frame / capacity. That is below float32's resolution for
  frames less than about 24 apart at capacity 401, and about 150 apart at 2,501. So exact ties fall to the
  kernel's order, and the final sort is not stable.
  - This fragility is why compiled or batched reads differ from eager on a fraction of candidates.
- **What a variant showed** (`ranked`, uncommitted; numbers kept outside the repo).
  - The variant ranks with an exact newest-first tie-break and stable sorts, and drops the constant.
  - Its batched reads matched per-step reads on 99.98% of valid candidates.
  - It changed 49% of valid candidates slot by slot against the committed read. That count includes permutations
    among tied candidates.
  - It is a change to the read's behaviour, so it waits for review. The open choice belongs with the learned
    retrieval score planned for when the read is revisited.

## Discussion support: the read's redundancy, whole-frame retrieval, repeats at write (11-25 night)

`retrieval_eda.py`, `retrieval_eda.json`. Scoring only, on the CPU, on the coverage gate's episodes with the sense
present. Nothing is trained or changed. It supports the user's 11-25 questions on a learned retrieval, reading whole
frames, and learned writes.

- **The committed read encodes the same sightings many times** (first 400 frames of 8 episodes, 2,031 frames).
  - Per frame, 1,373 valid candidate slots hold 1,153 distinct stored sightings, from 39 frames (at most 60).
  - Per 16-frame tile, the denoiser read's unit, 21,788 slots hold 3,128 distinct sightings from 85 frames. The
    candidate network therefore encodes each distinct sighting about 7.0 times per pass.
- **Whole frames: one well-chosen earlier frame covers almost every revisit cell** (the gate's 14,041 revisit cells;
  the committed read's coverage is 0.957 with 25 slots per cell).

  | Earlier frames read | 1 | 2 | 4 | 8 | 16 |
  |---|---:|---:|---:|---:|---:|
  | Greedy cover by true positions | 0.993 | 1.000 | 1.000 | 1.000 | 1.000 |
  | Ranked by what they saw beyond the last 8 frames | 0.963 | 0.972 | 0.987 | 0.995 | 0.998 |
  | Ranked by overlap with the view | 0.594 | 0.663 | 0.757 | 0.847 | 0.919 |
  | Ranked by the code's similarity | 0.616 | 0.653 | 0.687 | 0.710 | 0.735 |
  | The latest frames | 0.000 | 0.068 | 0.162 | 0.295 | 0.458 |

  - The greedy cover never needs more than 2 frames (median 1).
  - Ranking by similarity or overlap picks the frames the temporal window already holds. The useful frames are those
    that saw what the window didn't.
- **Repeats at write.** 97.3% of cell writes (484,726 of 497,984) re-sight a place already stored. Only 7.6% of those
  repeat the newest stored token exactly; the L1 distance has median 0.21 and 90th percentile 2.74 over the 16
  channels. So exact repeats are rare: deciding "already known" needs a judgement.

## Stage B and its readings (11-25 night; `stage_b.log`, `run/train_log.json`, `eval_2000.json`, `dream_2000.json`)

This run was trained under a fault found on 11-26 (training reset the location code mid-episode; see "The cause"
below). Its readings are the faulty world's. Stage B on the fixed code is in "Stage B on the fixed code" at the end.

**Training.** 2,000 updates, 2.94 s each, 0.37 s of it in the memory; peak 2.86 GiB allocated, 3.84 reserved. The
read's output weight grew from 0 to a norm of 1.37 (the 11-24 run: 1.51), and the motion input's to 0.54.

**Reading 1, revisits with the sense present (120 panel episodes): fails its bar.** Class-matched revisit minus first
sighting, surprising cells:

| Gap | This run | Empty memory | Wrong donors | The 11-24 run | Bar |
|---|---:|---:|---:|---:|---|
| 2-16 | **+0.440** [0.419, 0.460] | -0.007 | -0.006 | +0.516 | ≥ +0.470 |
| 17-64 | **+0.355** [0.332, 0.380] | -0.030 | -0.019 | +0.494 | ≥ +0.469 |
| 65-256 | +0.225 | -0.059 | -0.045 | +0.431 | — |
| 257+ | +0.061 | -0.034 | +0.006 | +0.288 | — |

- Emptying the memory removes the whole gain, so what gain there is comes from the read.
- **The guard on surprising first sightings fails narrowly:** 0.308, against 0.311 (P1.5's 0.341 minus 0.03). The
  predictable guard holds: 0.838 against 0.829.
- **The shortfall grows with the gap:** -0.08 at 2-16, -0.14 at 17-64, -0.21 at 65-256, -0.23 beyond.
- **Retrieval is not where it changed.** The read's best candidate is the right cell on 0.973 of revisit reads, with
  136 wrong cells, identical to the 11-24 run. But drawing gains 0.315 when it is right, against 0.463 then, and loses
  0.079 when it is wrong, against 0.053.
- The fine swap changes nothing (+0.438).

**Reading 6, the identity swap: fails its bar.** Plausible donors from another place are drawn as their class 0.563 of
the time, against 0.297 with empty memory: **+0.266** (bar ≥ +0.30; the 11-24 run +0.376).

**Reading 4, dreams (16 steps from 2 real starts per episode, 4 draws, matched noise and motion draws): passes.**

| Gap | Memory | Empty | Recorded motion | Memory minus empty (paired) | Recorded minus memory |
|---|---:|---:|---:|---|---|
| ≤ 16 | 0.849 | 0.634 | 0.881 | **+0.215** [0.186, 0.245] | +0.032 [0.019, 0.046] |
| 17-64 | 0.786 | 0.545 | 0.813 | +0.241 [0.202, 0.279] | +0.028 [0.016, 0.042] |
| 65+ | 0.709 | 0.540 | 0.735 | +0.169 [0.121, 0.221] | +0.025 [0.009, 0.045] |

- The sampled position is right at step 16 on 0.782 of draws (the 11-24 run: 0.372).
- Motion errors now cost about 3 points of agreement.

**Does the world use the motion it is told? Fails its bar.** On movement commands, the drawn camera shift follows the
told motion on 0.25 of steps when told it moved and 0.24 when told it stayed, where the record had the opposite (bar
> 0.5). Told the recorded motion, the drawing follows it on 0.88 and 0.83. So a conflicting motion moves the drawing
on about a quarter of steps; mostly, the world draws what the command and the view imply. In training the sensed
motion always agrees with them, so the input adds little the world needs. Navigation World Models warns about this:
an action input can be ignored when other cues predict the outcome. Which outcome the drawing shows when it does not
follow was not recorded.

**Candidate causes of reading 1's shortfall, not yet separated** (one seed each; the 11-24 run was not bitwise
reproducible across processes):
- the motion input, trained at the same time as the read;
- training without outages (the 11-24 run withheld the sense on part of its frames);
- the memory's other candidates (the retrained code and view key), since only the best candidate is known to match;
- seed variation.

## The swap check: the shortfall follows the trained denoiser (11-26; `swap_check.py`, `swap_check.json`; the user agreed)

Reading 1 in one process, the same panel, draws and seeds, with the 11-24 and this run's denoisers and memories
crossed. The 11-24 memory is its own code at commit 9f70d3de with its ninth stage A, as its reading 1 ran.

| Denoiser | Memory | 2-16 | 17-64 | 65-256 | 257+ | Gain when the best candidate is right | Identity swap |
|---|---|---:|---:|---:|---:|---:|---:|
| 11-24 | 11-24 | +0.516 | +0.494 | +0.431 | +0.288 | 0.463 | +0.376 |
| 11-24 | this run's | +0.516 | +0.492 | +0.434 | +0.288 | 0.463 | +0.374 |
| this run's | 11-24 | +0.442 | +0.366 | +0.225 | +0.066 | 0.319 | +0.266 |
| this run's | this run's | +0.440 | +0.355 | +0.225 | +0.061 | 0.315 | +0.266 |
| this run's, no motion told | this run's | +0.443 | +0.358 | +0.226 | +0.062 | 0.316 | +0.263 |

- **The harness reproduces both committed readings exactly** (the diagonal).
- **The memories are interchangeable:** each denoiser reads either memory to within 0.011.
- **The motion told at reading time doesn't matter** (+0.443 without it).
- **So the shortfall is in what training taught the denoiser.** The recipes are otherwise identical (learning rate,
  warm-up, weight decay, micro-batches, streams, schedule). Two differences remain, plus seed variation:
  - this run co-trained the motion input;
  - the 11-24 run withheld the sense on 21.8% of its frames.
- Next, fixed before results: `no_motion_stage_b.py`, this run's recipe without the motion input, with its bars in
  its docstring.

## The glimpse in retrieval (11-26; `glimpse_eda.py`, `glimpse_eda.json`; the user asked; scoring only, CPU)

On 2,965 revisit cells (the first 400 frames of 8 gate episodes, the panel's own fixations):
- 72.4% have an earlier sighting where the eye looked at that place;
- of those, the read keeps a glimpsed right-place candidate on only 67.4%;
- glimpsed sightings are 11.6% of the right-place sightings available and 10.9% of those kept.

So retrieval is blind to the glimpse: it never prefers a sighting the eye looked at. Only the read's attention sees
the fine token, through the candidates retrieval happened to keep. In Classic's terrain test the fine token changes
nothing (the fine swap, above), so this costs little here; it would where acuity matters.

## Does the null slot make the number read dynamic? (11-26; `null_check.py`, `null_check.json`; the user asked)

This stage B's denoiser and memory, reading 1's panel, draws and seeds. Each read call drops, per head, the candidates
weighted below that head's null (an oracle of what a retriever would have to predict), against a control dropping the
same number per head and cell at random. The full arm reproduces reading 1 exactly.

| Paired difference from the full read | Surprising, first | Surprising, revisit | Predictable, first | Predictable, revisit |
|---|---|---|---|---|
| Drop below the null | -0.008 [-0.010, -0.005] | **+0.002** [0.001, 0.003] | +0.001 [0.000, 0.002] | +0.001 [0.001, 0.001] |
| Drop as many at random | +0.014 [0.011, 0.017] | **-0.012** [-0.015, -0.009] | -0.016 [-0.018, -0.014] | -0.004 [-0.005, -0.003] |

| Null arm, per drawn cell | Surprising, first | Surprising, revisit | Predictable, first | Predictable, revisit |
|---|---:|---:|---:|---:|
| Candidates present | 22.7 | 23.4 | 22.7 | 23.5 |
| Kept above the null (median; 10th-90th) | 11.5 (7.6-15.2) | 17.2 (11.3-23.0) | 11.3 (7.5-15.0) | 17.7 (11.5-23.1) |
| The null's share of attention | 0.023 | 0.006 | 0.023 | 0.006 |

- **The null identifies what matters.** Dropping what it outweighs costs nothing on revisits, while dropping as many at
  random costs 1.2 points on surprising revisits. The revisit gain moves from +0.440 / +0.355 to +0.448 / +0.368.
- **The count adapts, but it is not sparse.** About 17 candidates survive on revisits against about 11 on first
  sightings, where no candidate shows the place. The null takes only 2.3% of attention even where nothing helps.
  The read can mute itself through its values, so the null weight is not a calibrated "nothing here".
- **On surprising first sightings, dropping at random helps (+0.014) and the null rule hurts (-0.008).** There the read
  trusts candidates of other places, and the null rule keeps exactly those.

## Without the motion input: not the cause (11-26; `no_motion_stage_b.py`, `run_no_motion/`)

This run's recipe exactly, with the motion input never reaching the world (its network stayed at zero: norm 0.0 in
`run_no_motion/train_log.json`). 2,000 updates at 2.94 s each, then reading 1 on the same panel, draws and seeds.

| Surprising revisit gain | 2-16 | 17-64 | 65-256 | 257+ | Gain when the best candidate is right | Identity swap |
|---|---:|---:|---:|---:|---:|---:|
| 11-24 run | +0.516 [0.495, 0.535] | +0.494 [0.467, 0.520] | +0.431 | +0.288 | 0.463 | +0.376 |
| This stage B | +0.440 [0.419, 0.460] | +0.355 [0.332, 0.380] | +0.225 | +0.061 | 0.315 | +0.266 |
| Without the motion input | **+0.435** [0.411, 0.456] | **+0.368** [0.341, 0.394] | +0.289 [0.254, 0.321] | +0.148 | 0.331 | +0.256 |

- **Inside the "does not recover" bars** (<= +0.460 and <= +0.380), so the motion input is not the cause. Left: the
  11-24 run's outages, or its trajectory (two runs of identical code already differ at update 100, commit b4a1c11f),
  or another difference between the 11-24 code and this one.
- The two runs of this recipe agree at short gaps (within 0.005 at 2-16, 0.013 at 17-64). The 11-24 run is 0.08 and
  0.13 above both.
- Outside the bars: at the long gaps the run without the motion input is higher (+0.289 against +0.225 at 65-256,
  +0.148 against +0.061 beyond 256), still well below the 11-24 run. This is not separated from trajectory variation,
  so no claim.
- First sightings, the empty and wrong controls and the predictable context match this stage B (empty -0.006 /
  -0.030; surprising first-sighting agreement 0.300 against 0.308).
- Next, fixed before results: `no_outage_1124.py`, the 11-24 code itself with its outage schedule removed, with its
  bars in its docstring.

## The 11-24 code without its outages: not the outages (11-26; `no_outage_1124.py`, `run_1124_no_outage/`)

The 11-24 code itself (commit 9f70d3de, run as `run_v9e.sh` ran it), with its outage schedule replaced by none:
withheld share 0.0, no corrections or proposals in `run_1124_no_outage/train_log.json`. 2,000 updates at 3.76 s each,
then its own reading 1.

| Surprising revisit gain | 2-16 | 17-64 | 65-256 | 257+ | Gain when the best candidate is right | Identity swap |
|---|---:|---:|---:|---:|---:|---:|
| 11-24 run (outages on 21.8% of frames) | +0.516 [0.495, 0.535] | +0.494 [0.467, 0.520] | +0.431 | +0.288 | 0.463 | +0.376 |
| 11-24 code, no outages | **+0.521** [0.498, 0.540] | **+0.499** [0.473, 0.524] | +0.433 | +0.280 | 0.472 | +0.393 |
| This code, two runs (stage B; no motion input) | +0.440 / +0.435 | +0.355 / +0.368 | +0.225 / +0.289 | +0.061 / +0.148 | 0.315 / 0.331 | +0.266 / +0.256 |

- **Inside the "not the outages" bars** (>= +0.495 and >= +0.467). Two runs of the 11-24 code agree, two runs of this
  code agree, and the two codes are 0.08 apart at 2-16. So the difference is in this code's training, not in the
  outages or the trajectory.
- The empty control stays at zero (-0.005 / -0.022). First-sighting agreement 0.335 (surprising) and 0.859
  (predictable).

## The cause: training reset the location code mid-episode (11-26; `train_path_check.py`, `reset_check.py`)

**Does training give the read the features the readings compute?** Stage B's own first 60 chunks went through
StreamBatch as training ran them. The same per-frame inputs went through the readings' path (`capture`, no graphs), for
the 8 lanes whose episode starts inside the window (1,895 frames, 119,385 drawn cells). Candidate order among exact
ties is fragile (see the ties section), so the comparison uses what is invariant to it:

| Training path against the readings path | Cells whose candidate count differs | Cells whose sorted similarities differ |
|---|---:|---:|
| This code, as trained | **7.8%** | **26.2%** |
| This code, without CUDA graphs | 7.8% | 26.2% |
| This code, with the 11-24 tie-break (/ frames, not / capacity) | 7.8% | 27.1% |
| The 11-24 code (its outages removed) | 0.0% | 8.3% |
| **This code, fixed** | **0.0%** | **6.2%** |

- **The fault.** `PlaceMemory.predict` set a lane's code to zero where its t was 0. StreamBatch passes t = 0 for the
  lanes not stepping at that frame. Mixed steps occur when a lane recomputes its prefix frames after an episode switch
  (a quirk the two codes share: the next chunk's prefix still shows the old episode, so that lane resets twice while
  the others read their cache). The 11-24 code committed the path only for active lanes.
- **How often.** `reset_check.py` counts 259 mid-episode resets in the first 60 chunks, every lane affected: about one
  per 240 frames per lane (`reset_check_before_fix.json`).
- **What it did.** After a reset a lane writes new frames at codes offset from everything it stored before. In
  training, older sightings came back with the wrong place and the wrong code difference, so the world learned that
  memory beyond the last reset is unreliable. That fits a shortfall that grows with the gap (0.08 at 2-16, 0.21 at
  65-256), weaker use when the best candidate is right (0.315 against 0.463), and a weaker identity swap.
- **What it did not touch.** The readings, gates and retrieval scoring step all lanes together with their true t, so
  they never reset. This is why the swap check found the memories interchangeable. Everything measured on this stage
  B's denoiser was measured on a world trained under the fault: reading 1, the identity swap, the motion-use test
  (followed 0.25) and the null check's magnitudes. The retrieval-only results stand (coverage, ties, glimpse,
  retrieval EDA).
- **The fix.** `predict` takes the stepping lanes (`active`), and the others keep their code. Afterwards the reset
  count is 0 (`reset_check.json`) and the training path matches the readings as closely as the 11-24 code's does
  (above).
- Next, with bars fixed before results: `fixed_stage_b.py`, stage B's recipe exactly (with the motion input) on the
  fixed code, then reading 1.

## Stage B on the fixed code: reading 1 passes (11-26; `fixed_stage_b.py`, `run_fixed/`)

Stage B's recipe exactly (the read and the motion input, the same memory, streams, schedule and micro-batches) on the
fixed code. 2,000 updates at 2.91 s each, 0.38 s of it in the memory; peak 2.86 GiB allocated, 3.84 reserved, as
before. The read's output weight reached a norm of 1.46 (stage B 1.37, the 11-24 run 1.51), the motion input's 0.47
(0.54).

**Reading 1 (same panel, draws and seeds): recovers, and passes the PLAN's bar.**

| Surprising revisit gain | 2-16 | 17-64 | 65-256 | 257+ | Gain when the best candidate is right | Identity swap |
|---|---:|---:|---:|---:|---:|---:|
| 11-24 run | +0.516 [0.495, 0.535] | +0.494 [0.467, 0.520] | +0.431 | +0.288 | 0.463 | +0.376 |
| 11-24 code, no outages | +0.521 [0.498, 0.540] | +0.499 [0.473, 0.524] | +0.433 | +0.280 | 0.472 | +0.393 |
| This code under the fault (stage B) | +0.440 [0.419, 0.460] | +0.355 [0.332, 0.380] | +0.225 | +0.061 | 0.315 | +0.266 |
| **This code, fixed** | **+0.535** [0.514, 0.555] | **+0.513** [0.488, 0.538] | +0.440 [0.408, 0.474] | +0.304 [0.204, 0.377] | 0.473 | **+0.407** |

- **Inside the "recovers" bars** (>= +0.495 and >= +0.467): the reset fault was the whole cause. The PLAN's bar
  (within 0.10 of stage 1's +0.570 / +0.569, so >= +0.470 / +0.469) passes, and the identity swap passes its bar
  (>= empty + 0.30): plausible donors from another place are drawn as their class 0.682 of the time, against 0.275
  with empty memory.
- **On revisits it draws what the 11-24 code draws, not better.** Raw agreement on surprising revisits is 0.851 /
  0.825 / 0.760 / 0.660 by gap, against 0.856 / 0.832 / 0.769 / 0.662 for the 11-24 code without outages. The gain
  reads 0.014 higher because the class-matched baseline, first sightings, is lower.
- **First sightings are worse than the 11-24 code's, inside the guards.** Surprising 0.313 [0.301, 0.325] against
  0.335 (guard >= 0.311, P1.5's 0.341 minus 0.03); predictable 0.814 [0.808, 0.822] against 0.859 (guard >= 0.799,
  P1.5's 0.829 minus 0.03). The predictable one is the lowest of the five runs (the others 0.836, 0.838, 0.844,
  0.859) and below P1.5's 0.829. Memory hurts surprising first sightings in every run (empty memory: 0.374 here, 0.388
  for the 11-24 code), as the null check found: there the read trusts candidates of other places. Why this run's
  first sightings sit lower is not measured; one run, so it is not separated from trajectory variation.
- The empty control stays at zero at short gaps (-0.003 / -0.023), and the wrong donors give nothing (-0.007 /
  -0.023). The best candidate is the right cell on 0.973 of revisit reads (136 wrong cells, as before); drawing loses
  0.031 when it is wrong (stage B 0.079, the 11-24 run 0.053).

**Reading 4 on the fixed world (`run_fixed/dream_2000.json`, `run_fixed/reading4.log`): dreams pass, and memory now
helps more.** 16 steps from 2 real starts per episode, 4 draws, the same noise and motion draws as stage B's reading 4.

| Gap | Memory | Empty | Recorded motion | Memory minus empty (paired) | Recorded minus memory | Stage B: memory minus empty |
|---|---:|---:|---:|---|---|---:|
| ≤ 16 | 0.888 | 0.634 | 0.941 | **+0.254** [0.224, 0.284] | +0.053 [0.038, 0.071] | +0.215 |
| 17-64 | 0.840 | 0.540 | 0.913 | +0.300 [0.265, 0.333] | +0.074 [0.045, 0.109] | +0.241 |
| 65+ | 0.808 | 0.539 | 0.868 | +0.270 [0.192, 0.356] | +0.060 [0.032, 0.092] | +0.169 |

- The bar (the paired interval at ≤ 16 steps above zero) passes. Memory raises dream agreement by 0.04 to 0.10 over
  the faulty world, most at the longest gaps; empty memory is unchanged (0.634 / 0.540 / 0.539).
- Motion errors now cost 5 to 7 points instead of about 3: a world that relies on memory loses more when the sampled
  position is wrong. The sampled position is right at step 16 on 0.770 of draws (stage B 0.782).

**Does the world use the motion it is told? Mixed: passes pooled, fails when told it moved.** On movement commands
where the told motion is the opposite of the record, the drawn camera shift follows the told motion on **0.62** of
steps when told it stayed (5,692 steps; stage B 0.24) and **0.39** when told it moved (1,532 steps; stage B 0.25):
0.575 pooled, against the bar of more than half. Told the recorded motion, the drawing follows it on 0.89 (moved) and
0.91 (stayed), the reader's ceiling here. So the world now follows a conflicting motion on most steps, but still
draws a blocked move as blocked more often than not when told it moved. The fault is the likely reason the stage B
world ignored the input (the recipes differ only by the fix), but motion use was measured on one run of each, so this
is not separated from trajectory variation. Why the two directions differ is not measured. Which outcome the drawing shows when it does not follow is still not
recorded.

