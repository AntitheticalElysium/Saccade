# World-T3's memory, fine-tuned into P1.5 (plan for review; nothing trained yet)

The user (11-28): "setup everything needed for the T3 finetune ... Codex will review it before you run, let's do a
full fine-tune so we maximize the chance of success." Codex then advised against the one-bank form: World-T3 puts one
memory in every layer, and a one-bank null would leave several causes open. This plan builds the eight-bank form.

Code: `t3.py`. Settings, each with its source: `config.yaml`. Paper: World-T3, arXiv 2610.17434, Sec. 3.2 and App. C.3.

## What is built

World-T3's test-time-training memory, one bank in each of the denoiser's 8 layers.

- **Write.** A frame leaving the recent window is written into each layer's bank as one key-value pair:
  - key: k = phi_K(pose);
  - value: v = phi_V(h), where h is that layer's clean hidden state of the frame, detached.
  - Frame t − 5 is written before frame t is read, because P1.5's temporal window is 4 frames.
- **Consolidate.** The bank holds the weighted ridge regression of every pair written so far (Eq. 3, λ 1e-3,
  P0 = I/λ, a learned base readout W2⁽⁰⁾ and a learned per-write weight w), updated by recursive least squares
  (Eq. 4).
- **Read.** At the target pose, m = W2 gelu(W1 k_target) (Eq. 5), added after the layer's attention as
  h ← h + γ ⊙ W_out m (Eq. 6). γ starts at zero, so update 0 is P1.5 exactly.
- **Train.** Every World-T3 part is learned through the world's loss:
  - in each bank: φ_K, W1, φ_V, w, W2⁽⁰⁾, W_out and γ;
  - around them, the whole of P1.5 under its full P1 objective;
  - the recent window stays in the attention, unchanged.
- **Compute.** Each chunk's reads come from one factorisation, equal to the step-by-step recursion (Codex's prefix
  solve).
  - The leading blocks of the chunk's Cholesky factor give every past-only system.
  - An episode starting inside a chunk gets its own block, and starts from P0 and W2⁽⁰⁾.
  - The small solves run in fp64 and the large products in fp32. Codex measured all-fp32 at 2.9% key-gradient error
    over 256 steps, and this mix below 2e-5.

### Where it departs from World-T3, and why

| World-T3 | Here | Why |
|---|---|---|
| The block is 3 latent frames | One frame | Our generation unit |
| The pose is a Plücker raymap | Decision 6's learned location code, at the displacement since the episode's first frame | A top-down camera that only translates has a raymap that is a function of its position alone |
| The clean hidden state comes from teacher forcing with clean context | Each layer's state of the frame in its **context role** (signal 7/8, finest step), from one no-grad pass of the chunk | P1 noises every frame at its own level, so there is no clean copy. This is the pass our sampler already runs on every finished frame (`model.context_pass`), so training and generation write the same states. The value is taken at the injection point, so the pass stays causal: layer i's reads use only frames ≤ t − 5 |
| Value width is not given | The value keeps the screen layout: 16 channels per screen cell, plus lighting (d_v = 1,312). Each glimpse token's value is added at its cell, and on reading each glimpse token takes its cell's read | The view must be redrawn cell by cell, and the glimpse moves |
| A persistent sink block | None | The sink belongs to World-T3's block-causal context (3.2.1), not to the memory (3.2.2). P1.5's anchors are its recurrent belief and the spatial record |
| w's parametrisation is not given | softplus of a linear map of the written value, started at 1 | |
| 15,000 iterations; backbone at 5e-5 with cosine decay | 3,000 updates. Memory group at 15× the backbone (1.5e-4), warm-up 100 (World-T3's 3.3%), cosine to 0.1×. Backbone continues at P1.5's final rates and moments | GPU time; fine-tunes continue the optimizer |
| Episodes of 63 latents, full backpropagation | 64-frame chunks. The banks' state carries across chunks, detached | P1's own truncation |

## The temporal cache (the user's question)

Keep it for this test.

- **World-T3** keeps a persistent sink plus K recent clean blocks in attention, and writes to memory only what leaves
  that window. The memory complements the window; it does not replace it.
- **Vector-HaSH** has no attention window at all: it is a standalone memory.
- **The other memory world models read** (WorldMem, Context-as-Memory, VMem) all keep a local window.
- **The user's hypothesis is plausible.** C lost prediction quality because P1.5's denoiser was trained from the start
  with the window rather than leaning on Mamba and the record. The record does decode the last four frames at
  R² 0.90–0.94. But a fine-tune cannot separate that from the window's real value. Only a run trained from scratch
  without the window can, and that is a separate decision.

## Claim, competing explanations, and what separates them

**Claim:** World-T3's memory lowers the full system's prediction error on returns to terrain the denoiser can no
longer see, without costing other cells.

The readings are all on the same 48 DEV episodes, the same requests, levels and noise, with a paired episode bootstrap.

| Competing explanation | Separating reading (same weights, same requests) |
|---|---|
| The gain is 3,000 more updates of the whole model, not the memory | Memory **emptied** (no writes, so the read is the learned base W2⁽⁰⁾ φ(k)) against the memory intact. If that test succeeds, a matched no-memory fine-tune (same updates, same stream) follows as the control, run only after success |
| The memory helps through its statistics, not its content | A **foreign** memory (another stream's episode, read at this stream's poses) |
| The read is right where the pose was seen, but cannot align a shifted view | Every cell reading split into **archived cells at an exact written pose** and **at an unseen pose** |
| A null comes from storage or retrieval, not from uptake | Codex's **supplied evidence**: in every bank, each archived cell's slot of the target's read is replaced by the same cell's slot in the latest stored frame that showed it, in the same latent basis. Every other slot keeps the memory's read. The labels' geometry is used for this diagnostic only |

How the supplied-evidence reading resolves a null:

| Result | What it means |
|---|---|
| Supplied evidence helps and the memory's own read does not | The bank's storage or retrieval is the failure |
| Exact poses help and unseen poses do not | Addressing and alignment |
| Neither helps | Uptake. Check the gate norms: a closed injection path cannot use any evidence |

### Readings

At updates 500, 1,000, 2,000 and 3,000, plus the start (P1.5 with the memory installed, gates at zero). Each loss is
ramp-weighted over the four signal levels, and also reported at signal 0.

- **Archived returns** (gap > 8 frames, beyond the denoiser's own reach), at exact versus unseen poses. Memory against
  emptied, foreign, the supplied evidence, and the start.
- **The full loss** and every other kind:
  - the previous view, still and moved;
  - recent returns;
  - new cells;
  - HUD, glimpse and lighting.
  A memory that helps archived cells but costs the rest is not a success.
- **Recall after an observed change** (Codex): archived cells whose block changed at a sighting already written.
  The count will be small, since the corpus world rarely changes; the count is reported with the reading.
- **The learned write weight w**, per bank:
  - its distribution;
  - its mean by novelty of the written frame: map cells new to the episode (0 / 1–3 / 4+), and first visit versus
    revisit of the pose.
  World-T3's stated purpose for w is to discount redundant writes.
- **Training health.**
  - Each bank's gate norm.
  - The memory's gradient norm against the backbone's: the global clip at 1.0 must not let the memory starve the
    backbone.
  - The harmoniser's σ.
  - Every loss term.
- **Cost per P1 pass**: the full update with the memory against without, at both chunk lengths (64 and 256), projected
  onto P1's 25.6 M frames. The budget is +2 h.

## Checks before the run (`t3.py parity`, `smoke`, `cost`)

1. With the memory installed at zero gates, P1.5's loss terms and backbone gradients are bit-equal (against the same
   model with the memory off, which measures the run-to-run floor first).
2. The batched solve equals World-T3's recursion stepped one frame at a time in fp64: reads, carried state, and the
   gradients of φ_K, W1, φ_V, w and W2⁽⁰⁾. The case includes a carried state, an episode starting inside the chunk,
   padding and pending writes.
3. Causality: a frame's value reaches reads from frame e + 5 on, never earlier.
4. Two chunks with the prefix overlap equal one chain, for all eight banks.
5. With the gates opened, every memory parameter gets a finite, nonzero gradient through the real model in its
   training form (checkpointing, bootstrap rows). The bootstrap rows' teacher passes read the memory.
6. Smoke: three updates, with the memory's gradients printed.
7. Cost: 10 updates at 64 steps and 4 at 256, with and without the memory, from the same stream state.

## Open for review

- **Codex's learned relative address** (the denoiser asks for an earlier viewpoint) is not built. It is not
  World-T3's. If exact poses work and unseen poses stall while the supplied evidence helps there, it is the next arm.
- **The value width (16 per cell) and D 256** are our choices; the paper gives neither.
- **The context-role pass's cost** decides whether this fits AP1's budget (below).

## Results of the checks (11-28)

**Parity** (`run/parity.json`, `run/logs/parity.log`):
1. **Zero gates.**
   - P1.5's loss terms are bit-equal.
   - Backbone gradients differ by at most 3.1e-5 with the memory installed, which is the same as the reference
     against itself (memory off, same code; 1.5e-5 to 3.1e-5 across runs): the run-to-run floor.
2. **The batched solve against World-T3's recursion stepped in fp64:**

   | Chunk | Carried writes | Reads | Carried state | Gradients |
   |---|---:|---:|---:|---:|
   | 40 frames | 30 | 3.8e-7 | ≤ 2.1e-7 | ≤ 1.1e-6 |
   | 72 frames (the training chunk) | 400 | 1.3e-6 | ≤ 6.9e-7 | ≤ 1.1e-6 |
   | 264 frames | 400 | 1.5e-6 | ≤ 7.6e-7 | not run |

   All values are relative errors, and every case includes an episode starting mid-chunk, padding and pending writes.
   The 264-frame case skips gradients because the fp64 reference graph is too large, and must stay on the GPU: on the
   CPU it froze the host on 11-28.

   Two precision fixes came out of these checks (neither approximates anything):
   - **The carried readout.** It is the data part, Wd = W2 − λ W2⁽⁰⁾ P. That is World-T3's Eq. 4 exactly, and
     bounded. The information form (B = Σ w v φᵀ) grows without bound, and lost precision against P.
   - **P in fp64.** P is kept in fp64 and P·φ formed in fp64. P's eigenvalues span ~0.05 to 1/λ = 1000, and repeated
     poses cancel. In fp32, a DEV chunk's innovation matrix became indefinite (eigenvalue −0.05 against a floor ~1),
     as Codex found for HaSH's starting covariance. The state's P costs 67 MB for 16 streams.
3. **Causality:** a frame's value first reaches the read of frame e + 5.
4. **Carry:** two chunks with the prefix overlap equal one chain to 5.0e-7, for all eight banks.
5. **Gradients with the gates opened:** all 96 memory tensors get finite, nonzero gradients. The bootstrap rows' two
   teacher passes read the memory in every layer.

**Smoke** (`run/smoke_log.json`): at update 1 only the gates get gradients (they start at zero); from update 2, all 96
tensors do. Peak 4.24 GiB. (The first smoke ran out of GPU memory in Mamba's autotuner. The per-micro-batch state
copies are now views, and the per-bank snapshots are freed once stacked.)

**Evaluator smoke** (`run/eval_smoke.json`, `run/eval_smoke_opened.json`; 3 chunks, 1 scored):
- **Counts:** 208 requests from 16 episodes. Archived cells: 339 (176 at an exact written pose, 163 unseen); 21 after
  a written change. The supplied evidence served 122 requests, and every foreign memory came from another episode.
- **At the start** (gates zero), the four modes are identical, as they must be.
- **With the gates opened** (untrained), they differ: every mode's path runs.

**Cost** (`run/cost.json`; 10 updates at 64 steps and 4 at 256, from the same stream state):

| Chunk | P1.5 | With the memory | Added |
|---|---:|---:|---:|
| 64 steps | 2.25 s | 3.14 s | +40% |
| 256 steps | 8.45 s | 11.86 s | +40% |

- **Per P1 pass:** **+6.1 h** on P1.5's 15.1 h. That is 3x the +2 h AP1 budget.
- **This fine-tune:** the user accepts that cost while we test whether the memory works (11-28: "as long as we can run
  it on P1.5 for the fine-tune it should be fine"). 3,000 updates is about 2.6 h.
- **Not yet split:** what the context-role pass costs against the eight solves. If the memory works, that split is
  the first optimisation question.
- **Peak:** 4.24 GiB against P1.5's 3.36 GiB.

## Changes after Codex's review of 0c874965 (11-28 night)

1. **Which observation is written across chunk boundaries (fixed).**
   - **The bug:** P1's chunks repeat the last P = 8 frames as the next chunk's prefix, and that re-encoding lacks the
     frames before them. Codex measured the written values changing by up to 3.4% in the overlap.
   - **The fix:** every frame is now written with the hidden state it had as a new frame, where its temporal context
     is complete. The carried pending states are the previous chunk's last window + P frames (12), and the prefix is
     never re-encoded for writing.
   - **The wrapped check** (parity 6, the real model over two consecutive chunks, gates zero, Mamba / cache / record
     carried as in training):
     - the 384 overlap writes of chunk 2 equal their chunk-1 values exactly (relative difference 0.0);
     - the re-encoded prefix differs from them by 16% (up to 20% for one frame): what the bug would have written;
     - the synthetic carry check feeds a perturbed prefix to the second chunk: still equal to one chain (4.7e-7).
2. **The supplied evidence touches archived cells only (fixed).**
   - **The bug:** it replaced every slot of a stored view (6,248 previous-view cells in the opened smoke), so a null
     would have been ambiguous.
   - **The fix:** each archived cell's slot now comes from the latest frame that showed it (written: more than 8
     frames ago). The count of replaced cells is reported.
3. **Codex's cost** agrees: 2.34 → 3.17 s at 64 steps, 8.45 → 12.00 s at 256, peak 4.30 GiB, +6.0 h per P1 pass,
   2.65 h for this fine-tune.
4. **Streaming T3 is a later check.** The sampler's context pass commits the attention cache, while here the banks are
   filled through the training-loss wrapper. Generation with the memory needs the banks written from
   `model.context_pass`; this test is teacher-forced.

5. **GPU memory at launch (11-29, 00:01-00:08; not a numerical change).**
   - **The cause:** the overlap fix carries 12 pending frames instead of 4, taking the carried state to 382 MB for 16
     streams. The training loop also held its new copy on the GPU through each micro-batch's forward and backward.
   - **The failures:** two launches ran out of memory at update 2, with peaks of 4.41-4.47 GiB on a 5.71 GiB card.
     The second launch already used PyTorch's expandable segments.
   - **The fix:** the carried state now lives in pinned host memory. Each micro-batch's rows are copied to the GPU,
     and the new state goes back to the host right after the context pass.
   - **The check:** a 3-update smoke reproduces update 1's loss terms exactly, and its gradient norms within the
     run-to-run floor. The peak falls to 4.14 GiB, and the update takes 3.4 s (3.17 before), about 2.8 h for the
     fine-tune.
   - **Logs** of the two attempts: `run/logs/train_oom_attempt*.log`.

## The run (after review)

`run.sh`: train 3,000 updates (saves at 500, 1,000, 2,000, 3,000), then the evaluation of the start and of each save.
No other job on the GPU meanwhile.
