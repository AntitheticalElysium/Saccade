# Vector-HaSH, fine-tuned into P1.5 (plan for review; nothing trained yet)

The user (11-28): write HaSH this turn; Codex reviews it; then both fine-tunes run overnight, World-T3 first
(`20261128_t3_finetune`), then this one. The design follows Codex's review of 11-28. The user rejected my handcrafted
write rule (screen entry or block change); nothing here is a rule about the environment.

- **Code:** `hash.py`. It reuses the T3 run's harness, Block patch, injection, DEV panel, cell kinds and statistics,
  so the two runs differ in the memory only.
- **Settings, each with its source:** `config.yaml`.
- **Paper:** Chandra, Sharma, Chaudhuri & Fiete, "Episodic and associative memory from spatial scaffolds in the
  hippocampus", Nature 2025.
- **Code read:** FieteLab/multiregion-brain-model, `src/VectorHaSH`.

## What is built

Vector-HaSH's memory, one per stream.

- **A fixed scaffold.** A place's grid state g drives the hippocampal state h = ReLU(W_hg g − θ). W_hg is sparse
  Gaussian (γ 0.1, HaSH's spatial setting), with N_h = 2,048.
- **Content bound to the scaffold** by HaSH's iterative pseudoinverse (θ0 = I/ε², ε 0.01): the least-squares map from
  h to the stored pattern, updated online.
- **Recall at a place:** ŝ = Wᵀ h(place).
- **Nothing in the memory is trained** by the world's loss, as in HaSH. The memory runs without gradient. The world
  learns to use the recall through the T3 run's injection: each layer adds γ ⊙ W_out r after its attention, with γ
  starting at zero, so update 0 is P1.5 exactly.
- **Learned parameters:** 16 tensors (the 8 layers' W_out and γ), at the T3 run's new-parameter rates.

### Where it departs from Vector-HaSH, and why

| Vector-HaSH | Here | Why |
|---|---|---|
| Grid modules: one-hot phases, path-integrated by velocity | The place of a world cell seen at screen cell c is decision 6's learned code, θ_frame + ψ[c] (the frame's phases from the sensed motion, plus the camera's learned per-cell offset), frozen. Its grid layer is the code's own [cos, sin] embedding | Codex; the agreed location representation (decision 6) |
| θ = 2.5 (for one-hot g with 4 active entries) | θ = 5.077, giving the original scaffold's mean active count on the same DEV cells (8.61) | g now has 64 continuous entries; matching the published operating point's sparsity |
| A sensory pattern per place | Per world cell (62 per frame): its clean coarse latent (16 channels), observed every frame | Codex's review of e8ba251f: with the fine latent zero-filled where the eye did not look, every admitted write drew the fine recall toward zero (0.9999 → 0.125 after seven writes). The first fine-tune is coarse-only; fine channels will be written only where observed |
| Writes every observation | Up to 16 cells per frame, those the memory recalls worst at their address, in the world's metric (squared error over the observed channels). Unit weight (Codex) | HaSH's recognition signal ("recall" against "new memory creation", "One-shot robust recognition memory"), in its spatial form (Codex). The budget is a compute limit, checked against writing every cell (below) |
| No reader | The recall enters every denoiser layer through the T3 run's injection. World-cell tokens get their cell's recall; glimpse tokens get the recall of the cell they show; HUD, the agent's cell and lighting get none | The same read-in as World-T3, so the comparison isolates the memory |
| Read and write each step | A frame's recall is read before its own write (frames ≤ t − 1). The chunk's prefix keeps the recall it had as new frames, and each frame is written once | Teacher forcing over P1's overlapping chunks |

## The scaffold check (`hash.py scaffold`; the evaluation's 48 DEV episodes, simulator labels, no model)

Codex asked to check aliasing and sparse support with the learned-code keys, because HaSH's measured capacity came from
its own scaffold.

| | Result |
|---|---|
| Active units per address | mean 8.61 (the original scaffold: 8.61), p99 15, max 20, never empty |
| The same world cell across its sightings (code cosine) | 0.996 (1st percentile 0.97) |
| Distinct world cells: adjacent / 2 apart / ≥ 3 apart (mean cosine) | 0.09 / 0.01 / 0.03 |
| Distinct pairs above cosine 0.9 (aliasing) | 2e-5 |

**Recall of true blocks at archived revisits** (gap > 8; 40,590 cells; one-hot blocks, nothing learned; the
`20261128_memory_fit` judge). The table is from `run/scaffold.json`, with P in fp64. The first run, with P in fp32
(`run/scaffold_fp32P.json`), agrees within 0.1 point.

| Scaffold, writes | Recall |
|---|---:|
| Original HaSH scaffold, every world cell every frame | 91.6% |
| Learned code, every world cell every frame | 86.0% |
| Learned code, the 16 worst-recalled per frame | **89.5%** |
| Learned code, 8 per frame | 89.4% |
| Learned code, 4 per frame | 86.0% |

What this shows:
- **Recognition-ordered admission helps.** It beats writing every cell, because redundant writes cost capacity
  (World-T3's stated reason for its write weight). The budget of 16 is the best measured.
- **The learned-code address costs about 2–6 points** against HaSH's own scaffold. That is the price of Codex's
  frozen-address choice.

## Claim, competing explanations, and what separates them

The same as the T3 run, on the same 48 DEV episodes, requests, levels and noise, with the same statistics.

**Claim:** Vector-HaSH's memory lowers the full system's prediction error on returns to terrain the denoiser can no
longer see, without costing other cells.

| Competing explanation | Separating reading (same weights, same requests) |
|---|---|
| The gain is 3,000 more updates, not the memory | The memory **emptied** (an empty HaSH recalls zero) against the memory intact. If that succeeds, a matched no-memory fine-tune follows as the control |
| The memory helps through its statistics, not its content | A **foreign** memory: another stream's episode, recalled at this stream's places |
| The address map fails at places seen from a different position | Archived cells at an exact written pose against an unseen one |
| A null comes from storage or retrieval, not from uptake | **Supplied evidence:** each archived cell's recall replaced by its pattern at its latest sighting, archived cells only, from the labels' geometry (diagnostic only) |

### Readings

At updates 500, 1,000, 2,000 and 3,000, plus the start.

- **Archived returns** (exact against unseen pose), against emptied, foreign, the supplied evidence and the start.
- **The full loss and every other kind:**
  - the previous view, still and moved;
  - recent returns;
  - new cells;
  - HUD, glimpse and lighting.
- **Recall after an observed change, split by admission** (Codex). Archived cells whose latest observed change was
  admitted before the revisit, against those whose change was never admitted. The labels map each admitted write to
  its world cell. The T3-comparable label (a change seen early enough) is kept.
- **The memory's own coarse recall error**, logged during training.
- **Gate norms and the injection's gradient norm** against the backbone's.
- **Cost:** the full update with the memory against without, at 64 and 256 steps.

## Choosing the budget on real latents (`hash.py replay`, before the run)

Codex: 16 against 8 differ by 0.1 point on one-hot blocks, so the budget is chosen on real coarse latents.

- **Setup:** P1.5's frozen encoder on the evaluation's DEV streams, with the memory alone (no world, nothing trained).
- **Budgets:** 8, 16, and every cell (62), as HaSH writes.
- **Measures:**
  - recall error at archived revisits, against the zero recall and against the cell's own latest sighting, at exact
    and unseen poses;
  - after a change, whether the new content was admitted, and the error either way.
- **Rule (fixed before the run):** the budget with the lowest archived recall error. Results in `run/replay.json`.

## The replay's result and the budget (11-29)

`run/replay.json`: 13,264 archived revisits; recall error is the squared error over the 16 channels, lower is
better.

| Writes per frame | Archived | Exact pose | Unseen pose | Changed, admitted |
|---|---:|---:|---:|---:|
| 8 | 9.55 | 5.42 | 12.79 | 5.45 |
| 16 | 6.79 | 4.49 | 8.60 | 5.01 |
| Every world cell (62) | **6.13** | 4.54 | **7.38** | 5.46 |
| Zero recall / the cell's latest sighting | 13.32 / 3.43 | | | |

- **The pre-fixed rule** (the lower of 8 and 16) picks 16.
- **Writing every cell is better still** (−10% overall, −14% at unseen poses). This reverses the one-hot result, where
  the 16 worst-recalled beat every cell (89.5% against 86.0%); continuous latents gain from averaging more writes.
- **16 is better only on changed cells** (5.01 against 5.46), 6% of archived cells, where fewer old copies linger.
- **The run writes every cell,** as HaSH does. The rule only chose between two compromises, and the user's standing
  instruction for this test is no quality compromise.
- **The cost:** 7.0 s per update instead of 4.4, about 5.8 h for the fine-tune.
- **The recognition ranking is inactive in this run,** since every cell is admitted.

## Coarse-only reruns (11-29, the correct environment)

- **Parity** (`run/parity.json`):
  - zero gates: terms bit-equal, backbone gradients within the floor;
  - the block write with all 62 cells against the fp64 one-at-a-time pseudoinverse: 4.8e-6;
  - causality exact, carry exact;
  - 16 / 16 injection tensors get gradients.
  - A first rerun passed its environment as one malformed variable (zsh does not split an unquoted `$E`), so it ran
    without deterministic Mamba. It is kept as `run/parity_badenv.json`, with the same numbers on these checks.
- **Smoke:** 7.0 s per update, peak 3.65 GiB.
- **Evaluator smoke** (gates opened):
  - the supplied evidence replaces exactly the 339 archived cells;
  - the admission readings work (with every cell written, all 21 changed cells were admitted).

## Checks before the run

(The numbers below are for the first, 81-channel value. The coarse-only reruns are recorded under "Coarse-only reruns" once
they are done.)

**Parity** (`run/parity.json`):
1. **Zero gates.**
   - P1.5's loss terms are bit-equal.
   - Backbone gradients differ by at most 1.5e-5, the run-to-run floor.
2. **The block write against HaSH's pseudoinverse one write at a time in fp64** (same admitted cells; a carried state
   of 200 frames, an episode starting mid-chunk, padding): recall within **2.4e-6** relative.
   - With P in fp32 a fresh episode was off by 1.6e-3. P = I/ε² = 1e4·I, and the update cancels: the same fp32
     cancellation Codex found in HaSH's starting covariance.
   - P is now kept and updated in fp64: 268 MB for 16 streams.
3. **Causality:** a frame's pattern first reaches the next frame's recall.
4. **Carry:** two chunks with the prefix overlap equal one chain exactly.
5. **Gradients:** all 16 injection tensors get finite, nonzero gradients. The bootstrap teacher passes read the memory
   in every layer.

**Smoke** (`run/smoke_log.json`): 4.4 s per update after the first (P1.5: 2.25 s), peak 3.72 GiB. The recall error
falls as the streams' memories fill: 17.2 → 12.6 → 8.0 per cell over three updates.

**Evaluator smoke** (`run/eval_smoke_opened.json`, gates opened):
- the supplied evidence replaced 339 archived cells in 55 requests;
- every foreign memory came from another episode;
- the modes differ, as they must.

**Cost** (`run/cost.json`; 10 updates at 64 steps and 4 at 256, from the same stream state):

| Chunk | P1.5 | With the memory | Added |
|---|---:|---:|---:|
| 64 steps | 2.26 s | 4.42 s | +96% |
| 256 steps | 8.50 s | 18.09 s | +113% |

- **Per P1 pass:** **+15.8 h** on P1.5's 15.2 h, about 8x the +2 h budget.
- **This fine-tune:** 3,000 updates is about 3.7 h. The user accepts that while we test whether the memory works.
- **Where the time goes:** mostly the per-frame dense fp64 update of each stream's 2,048 x 2,048 P (k = 16 writes per
  frame, sequential over the chunk's frames).
- **The exact way to cut it:** Codex's deferred update, which keeps the pending factors and consolidates every 64
  slots. Codex measured it at 0.5-1.9 h per pass, for 2 to 16 writes per frame.
- **Peak:** 3.79 GiB against P1.5's 3.74 GiB.

## Open for review

- **The admission has no learned parameters.** A learned discrete gate would need a learning rule for its choices, and
  no source gives one here (Codex's stateful backend fixes the choices and differentiates the rest). The recall error
  at the address is HaSH's own signal. A learned gate is the next step if this works.
- **Unit weights (Codex).** The post-change readings will show whether stale evidence lingers.
- **The learned-code address trails HaSH's scaffold by 2–6 points** on true blocks. The original scaffold
  path-integrated by the sensed motion is the alternative.
- **Codex's deferred update is not used.** It keeps the pending factors and consolidates P every 64 slots. It is
  exact, and is the first optimisation if this works.

## The run

`run.sh`: train 3,000 updates, then evaluate the start and each save.
- **When:** after the T3 run frees the GPU, once the coarse-only parity, smoke, evaluator smoke and replay pass.
- **How:** launched on its own. Codex: the combined `overnight.sh` would start HaSH even if T3 failed, and could
  report success after either failure, so it is not used.
