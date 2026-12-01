# The place memory, simplified: stage A, optimisation, stage B (plan, 2026-11-25, before any result)

**What this tests.** AGENT.md decision 6 as simplified on 11-25 (the user agreed): the loop P1 builds.
- Move: the location code takes the step of the sensed motion.
- Recall: the world's read, by the code, what is seen and recency.
- Imagine: the world, told the command and the committed motion.
- Remember: the store.
- Dreams run the same loop with the motion model's sample.
- Tracking, recognition, trust and repair are shelved, with the training outages and return-like events.
- Earlier results: `20261124_learned_location` (the locked design's runs), `20261125_dream_motion` (Codex).

**Code.** `place.py` (the memory, stage A, gates, profile), `world.py` (the world's side, stage B, readings), and
`config.yaml` (every size and learning setting with its source). The shelved code stays in `20261124_learned_location`
at commit 3616cd54.

## Stage A (`place.py stage_a`)

- **The location code:** InfoNCE over sightings, TRAIN 0-199.
  - "Same place" is the same sensed position at the sensor's declared resolution (Classic: 1 cell; it was a
    quarter-cell rounding).
  - Its spacing sets WIDTH.
- **The motion model:** learned prototypes with offsets and spreads, three restarts on TRAIN 0-169, chosen on
  170-199 by the sampled 16-step position.
  - The prototype count is a codebook size (16), and identical prototypes merge. The 11-25 parity run used the
    tightness rule; in Classic both give the five moves.
- **The view key:** soft targets, TRAIN 0-199.
  - For a query view, 64 earlier views are sampled across its episode. The target over them is proportional to the
    world cells they share with it, in hindsight by the sense.
  - This replaces the ≥ 16-cell positives, the look-alike negatives and the hidden recent stretch.
- **The camera calibration** is the first stage A's.

## Gates (`place.py gates`; bars fixed now)

1. The code's own consistency (loop, order, composition, decoding).
2. **Coverage with the sense:** the right world place is among the read's candidates on ≥ 0.95 of revisit cells
   (held-out TRAIN 270-279 and 12 panel episodes). Occupied slots reported.
3. **The motion model reproduces the parity-checked recipe** on the 120 DEV panel episodes' real inputs, sampled:
   - movement steps right ≥ 0.964 and blocked steps right ≥ 0.965 (within 1.0 point of 97.4% and 97.5%);
   - the 16-step position ≥ 0.85 (within 2.0 points of 87.0%).

Stage B follows only if all three pass. A failure is diagnosed and discussed before any change.

## Optimisation (before stage B; no change to results)

- **The memory step:**
  - remove its host syncs (the read's frame count, the stream batch's per-lane bookkeeping);
  - batch the running calibration's counts;
  - capture fixed-shape pieces as CUDA graphs over history-length buckets (Codex).
  - Checked against the unoptimised path on the same inputs: identical features on panel episodes.
- **The read inside the denoiser:**
  - features stay on the GPU (Codex: 0.26 s per 64-step update);
  - the read's projection at P1's 256-step shape is tiled in time, since it ran out of memory there (Codex).
  - Checked by gradient parity on a few updates.
- **Benchmark against a matched full P1 update:**
  - P1's trainable parameters and micro-batches, at both shapes (16 × 64 and 4 × 4 × 256);
  - reported as hours over P1's 15.31 h, every part counted;
  - the budget is +2 h. If it doesn't fit, the trade-off is discussed before any change in capability. The 25
    candidates stay (Codex).

## Stage B (`world.py train`, then `readings 2000`)

- **Training:** P1.5's denoiser fine-tuned with the read and the motion input, 2,000 updates, the sense always present,
  4 micro-batches of 4 streams. The rest of the world is frozen.
- **Reading 1, revisits with the sense** (120 panel episodes), unchanged from the locked design's:
  - the class-matched revisit-minus-first gain in the surprising context within 0.10 of stage 1's +0.570 (2-16) and
    +0.569 (17-64);
  - guards: first sightings within 0.03 of P1.5's 0.341 and 0.829.
- **Reading 6, the identity swap:** plausible donors from another place are drawn as their class at ≥ empty + 0.30.
- **Reading 4, dreams:** 16 steps from 2 real starts per episode, 4 draws, the same rendering noise and motion draws
  in each matched arm (Codex):
  - **memory against empty at the same sampled motion.** Bar: the paired 95% episode-bootstrap interval at ≤ 16
    steps lies above zero;
  - **recorded motion against memory:** what motion errors cost, reported;
  - **does the world use the motion it is told?** On movement commands, S2's shift reader reads the camera shift
    the drawing shows. With the opposite outcome told, the bar is that the drawing follows the told motion on more
    than half the steps; how often it shows the recorded outcome instead is reported.
- **Cost:** the run's seconds per update, the memory's share, and peak memory, against the benchmark.

## Limits

- One seed.
- A denoiser fine-tune, not P1.
- Encoders and Mamba frozen.
- Uniform glimpses.
- The memory never corrects its location; in Classic the sense makes that exact.
