# The learned eye fine-tuned into P1.5 (plan, 12-02, for review)

**What it is for.**
- **The goal:** test the eye of AGENT.md decisions 1 and 3 on a world that already works, before it goes into the
  from-scratch demo world and AP1. This is the way the memory was tested.
- **The eye:** a look token inside the denoiser, trained by the information drive.
- **The questions it answers:**
  1. Does the drive teach a selective look?
  2. Does the world stay healthy when that look picks its glimpses?
  3. What does the eye cost per update?
- **What it is not:** AGENT.md says the eye needs "a new world run: P1.5 can't be reused". This tests the mechanism and
  its cost. It is not the final system.

**Settings:** every number is in `config.yaml`, with its source.

## The eye

### What the look token is

- **Placement:** one look token per frame, inside the denoiser (Dreamer 4 §3.3).
- **What it reads:** the physical half of the frame's context-role pass: the periphery, lighting and belief tokens with
  the record read, of this frame and of the temporal window's committed frames.
  - It reads them with the world's own block weights, plus itself.
  - Nothing reads it.
  - It never sees the glimpse: AGENT.md decision 1 puts look tokens "in the pass's physical half, before the crop".
- **How it is computed:** as a separate path that reads each block's physical keys and values, because nothing reads it
  back. It is equal to appending it to the sequence with that mask (check 1 below).
- **A deviation in the reference code:** the Dreamer 4 reimplementation in `third_party` implements either inert agent
  tokens (`wm_agent_isolated`) or full mixing (`wm_agent`). We follow the paper's one-way rule.

### The head and the policy

- **Head:** an MLP (width 256) on the token's final state gives 49 window logits.
- **Uniform start:** the last layer is zero, so the policy starts uniform (AGENT.md: "The eye starts near-uniform").
- **The executed policy:** 0.8 softmax + 0.2 / 49, AGENT.md's floor and the chooser's own formula.

### The information drive (AGENT.md decision 3.4)

- **The reward:** r = ||b(real crop) − b(the same window at the periphery's acuity)||.
  - b is the corrected belief: Mamba's output after the percept token, from the same carried state.
  - This is the definition measured in `20261123_look_information`: creatures 2.4× entity-free cells by day, 2.2× at
    night.
  - Both variants run in one batched belief call.
- **The scaling:** DreamerV3's return normaliser (`embodied.jax.Normalize`, perc 5/95, rate 0.01, debiased), applied to
  the reward minus a running baseline.
  - It runs without retnorm's floor of 1, as AGENT.md says.
  - No entropy term: the floor is the exploration.
- **The loss:** REINFORCE on the executed policy, −sg(A) log π(chosen) (DreamerV3 `imag_loss`), at weight 1.
- **OPEN, the clip:** AGENT.md says "and clipped", but no value exists in AGENT.md (current or its 11-23 history), the
  design log, or DreamerV3. It runs unclipped (`drive.clip: null`) until the reviewers choose a sourced value.

### The gradient boundary (agreed with the user 12-02)

- **What the look loss trains:** the look token, its head, and the shared block weights along the look's own path.
- **What it reads detached:** the world's keys, values and conditioning. So it can't change the world's activations
  directly.
- **The world** learns only from its P1 losses.

### How a training update runs: the sequential look pass

1. **Before the loop:**
   - **Perception:** periphery and lighting for the whole chunk, since they don't depend on the window.
   - **Record:** P1.5's record reads only the periphery (asserted), so it is scanned once.
   - **Context:** the 8 prefix frames enter the denoiser's context in their context role, as they were seen.
2. **For each new frame, in order:**
   - one physical context-role pass gives the look token's logits;
   - draw the window and commit the frame;
   - encode the real crop and the periphery-acuity crop;
   - one batched belief step gives the reward and the next predicted belief.
3. **Episode starts inside a chunk:** each stream reads only its own episode's committed frames. Streams are grouped by
   context length, as `s1.one_step` does.
   - Check 5 below shows this equals the chunked denoiser's episode mask.
4. **The look loss's backward** runs before the world's pass. Its graph (about 1.4 GB at 16 × 64) is freed before the
   world's peak.
5. **The world update:** the world then trains on P1's losses at the chosen windows, unchanged.
6. **The gaze forecast:** P1.5's gaze-forecast head keeps its inputs, with the eye's policy as its teacher.

### Optimiser

- **Continued:** P1.5's groups at their final rates, with their moments.
- **The look module:** a new group with the memory fine-tunes' recipe: 15× the backbone peak, warm-up 100, cosine to
  0.1.
- **OPEN:** that multiplier is our fine-tune convention (World-T3's memory stage), not an eye source.

## The two arms

| Arm | Fixations | Everything else |
|---|---|---|
| Eye | The look pass above | 2,000 updates from P1.5 update 15,625 (checkpoint 10), 64-step chunks, 2 micro-batches |
| Chooser (the matched control) | P1.5's chooser, unchanged, with its own learning | Identical: start, stream, schedule, losses, bootstrap rows, seeds |

- **One loop for both:** both arms run the same training loop and install the same look module.
- **In the chooser arm** the look module stays unused, so the parameter sets match.
- **Checkpoints:** 500, 1,000 and 2,000.

## Readings

1. **World quality, independent of the gaze:** the fixed P1 monitor (`train.monitor`): 2,000 held-out windows at its own
   fixed fixations and noise, G1 by signal level.
   - Read for P1.5, the eye arm and the chooser arm at 2,000, and both arms at 1,000.
   - Comparing the arms separates the eye's effect from more training.
2. **Where the eye looks:** the executed policy on 48 labelled DEV episodes (first 256 frames each, frames ≥ 8), by day
   and night.
   - Lift on creature, entity-free and HUD windows (`20261123_eye_drives`' definition).
   - The mass and the argmax on creature windows when one is in view.
   - Entropy, and the drive by chosen category.
   - **References:** uniform (lift 1); P1.5's chooser, with mass on creature windows 0.525 by day and 0.351 at night
     against uniform 0.204 and 0.231 (eye_drives' first reading).
3. **Cost:**
   - Every update logs the look pass, the look backward and the world update.
   - Every 50 updates logs a CUDA-synchronised per-component split of the look pass: perception and record, prefix
     context, world and look, crops, belief.
   - Also the gradient norms of the look module and of the shared weights from the look loss, against the total.

## What each outcome means

- **The eye's mass on creature windows rises clearly above uniform, day and night:** the drive teaches the selectivity
  it was measured to have.
- **The policy stays near uniform:** either the drive's signal is too weak at this learning rate and length, or the
  token can't express it. The drive's statistics and the head's gradient norms separate the two.
- **The eye arm's monitor G1 is no worse than the chooser arm's:** the world tolerates the eye's data. If it is worse,
  the eye's choices cost the world. The 1,000 and 2,000 readings show the trend.
- **The costs** give the eye's real price, the baseline for the optimisations below.

## Checks

**Done, on the CPU, fp32 (`run/check.json`):**

| Check | Result |
|---|---|
| 1. The look path against an independent full-sequence attention with the look token appended under the mask above | max \|Δ\| 4.8e-7 (world tokens 4.1e-6) |
| 2. The world's outputs when the look token changes | bit-equal |
| 3. The look's logits when the glimpse inputs change | bit-equal (AGENT.md's crop-swap check) |
| 4. Where the look loss's gradient lands | only `denoiser.blocks.*` and `denoiser.look.*` |
| 5. The per-episode streaming step against the chunked denoiser across an episode start | max \|Δ\| 5.1e-6 |

**At launch, on the GPU (`run.sh`):** smoke runs of both arms, the readout and the monitor, before the long runs.

## Cost, and what comes after the ceiling

**Known before this run** (`20261123_step_costs`, frozen P1.5, proxies without agent tokens or the drive):
- **The sequential pass:** 37.3 ms per step at 16 streams eager. CUDA-graph capture brought it to 10.9 ms with exact
  outputs; the capture was measured but never integrated.
- **Watching projection:** about 17.5 h for the full-eye watching run (its 64-stream captured physical-pass proxy, plus the fused
  record and temporal FlexAttention), against 15.3 h for P1.5.

**This run** measures the real look pass, including the token, the counterfactual crop, the belief step and the look
backward, in eager PyTorch at 16 streams. It is the quality ceiling: nothing is approximated.

**Next optimisations, exact ones first:**
- CUDA-graph capture of the per-frame look step (the 11-23 code, `streaming_perf.capture` and the fixed-shape Mamba);
- the per-frame grouping only at episode starts (already so);
- the fused record and FlexAttention (11-23, in P1.5's world update).

**Approximate ones only after the ceiling is shown:** a lagged policy over 64-stream look batches (11-23: −44% per
update against −122%).

## Revision after Codex's review (12-03, the user's go-ahead; Claude)

**What the comparison measures.** The eye arm differs from the chooser arm in three ways:
- the fixations;
- the look loss's gradient into the shared blocks, inside the same global clip;
- the gaze-forecast teacher.

So the monitor reads the effect of **switching to the integrated eye as a whole**. A G1 change alone doesn't say which
crops caused it.
- The gaze and world gradient norms are now logged separately before the clip. The gaze norm is snapshotted after the
  look backward; the world norm is the difference after the world backward.

**Settled values:**
- **Clip ±3** on the normalised drive (Codex: it clips 3 of the 5,659 frozen-world measurements). The clip rate is
  logged.
- **Statistics:** the first batch initialises them; later batches are normalised with the earlier batches' statistics,
  then update them.
- **The look group's multiplier stays 15×.**
- **Length:** both arms run 3,000 updates (the user), with checkpoints at 500, 1,000, 2,000 and 3,000.

**The chooser arm is also the missing matched control of the memory fine-tunes.** No earlier run continued P1.5 with
its chooser for 3,000 updates on this recipe.
- The frame-read continuations were a stage-B recipe of 2,000 updates that saved only the denoiser.
- The chooser arm shares the memory fine-tunes' start, stream, schedule, 64-step chunks, micro-batches and global
  random draws.
- Its checkpoints now carry the chooser's state, so its gaze is scored on the same held-out frames as the eye's.

**Optimisations, behind a paired GPU preflight (`preflight`).** All are exact on the CPU (`run/check.json`):
1. **The world step stops where the eye has what it needs (Codex).**
   - One conditioning for both groups, no glimpse-query attention, and the last block stops after its keys and values.
   - The native token layout is kept.
   - CPU: logits, physical keys / values and look gradients are bit-equal over frames with rollover and an episode
     start.
2. **Only the crops the pass uses are encoded.**
   - Periphery and lighting are computed once.
   - The selected real crop and its nine cells at the periphery's acuity are encoded; no prefix glimpses, since glimpse
     keys are never read in this pass.
3. **Mamba's fixed two-token layout.**
   - This is `20261123_step_costs.streaming_perf.fixed_forward`, with its FP32 angle carry.
   - A lane at an episode start has its carry zeroed instead of a segment index.
- **The preflight:** on one real chunk with an episode start and an opened gaze head, each optimisation alone and all
  together are compared with native.
  - Compared: fixations, both drive branches' corrected beliefs, the carried belief, the policy, the look loss's
    gradients, the world's gradients and the clip norm.
  - A native repeat measures the noise floor.
- **Rule, declared before running:**
  - An optimisation is used iff its fixations are identical and every quantity is within max(1e-3 relative, twice the
    native repeat).
  - If several pass alone but fail together, none is used.
  - The result is recorded in `run/preflight.json` and in each arm's `fast.json`.
- **Not in this pilot:**
  - Codex's BF16 weight-storage reuse: it saves memory, and at 64-frame chunks memory isn't binding. It is needed for
    AP1's 256-frame chunks.
  - CUDA-graph capture of the training pass and tiled look backward: they follow once this run shows what is left.

**The habituation diagnostic (the user).** Does the eye lose interest in what it has just acquired?
- **The probes:** every 8th frame from frame 16 on the readout panel.
- **The fork:** the eye's state is forked before its act. Branch A takes the eye's own window w; branch B takes a window
  sharing no cell with w.
- **At frame t + 1, in each branch:**
  - the policy's mass on w;
  - the drive if w were looked at again (one more fork).
- **Habituation:** mass_B − mass_A > 0. Information already taken: drive_B − drive_A > 0.
- **What is kept:** frames where the player didn't move. Craftax's camera follows the player, so w shows the same world
  cells.
- **Splits:** by w's category and by whether w's creature content changed. Episode-bootstrap intervals.
- **Read at 3,000 and 1,000.** The chooser has no belief-dependent state, so it can't habituate by construction.

**Recorded for AP1, not run here:** Codex's paired next-frame forecast after the true crop against the same crop at
peripheral acuity, both made before the next frame is revealed. Unlike selectivity, it reads whether the detail
survives in belief and improves prediction.
