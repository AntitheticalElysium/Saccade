# The past-glimpse route fine-tuned into P1.5: plan (12-03, the user: "let's run this")

**The question:** given the route, do the world's physical predictions use what the eye saw in earlier frames? If
they do, does the gain from a look behave the way an eye's credit should?

**The route** (AGENT.md decision 1, 12-03; `denoiser.past_glimpses`): in the temporal layers, physical queries read
every key of the window's earlier frames, glimpse keys included. They never read their own frame's glimpse keys. This
is TEACHING 10a's strictly-past fallback. Its trigger: `20261203_predictive_eye` found no gain through the belief
(−0.00122 nats [−0.00313, +0.00047] on stationary night creatures).

**What the route can and can't change.** The physical stream outputs each cell's coarse periphery code (16 numbers)
and the lighting. Full-resolution pixels outside the glimpse come from `TSP.predict(belief, p, v)`, which reads the
global belief and the cell's coarse code, not the denoiser's per-cell state. So the route can improve the predicted
coarse frame. It reaches the drawn pixels only through the coarse codes it generates.

## The arm

- **Recipe:** `20261202_eye_finetune`'s matched continuation (its "chooser" arm), with the route as the only change:
  - P1.5 `ckpt_10`, its streams, its chooser, its losses and seeds;
  - its optimizer moments continued (backbone 1e-5, encoder 3e-6);
  - 64-frame chunks, 2 microbatches;
  - 3,000 updates, saved at 500 / 1,000 / 2,000 / 3,000.
- **No control arm (the user).** The chooser arm's checkpoints (route off) already exist at the same updates. They are
  read as a free reference for the world's overall loss.
- **Parity, before training:** the runner with the route off reproduces the chooser arm's logged update 1. Every loss
  term must match bit for bit.

## Cost (measured before training)

- **The route:**
  - Whole-update time and peak memory, route off against on: two 30-update runs, the median of updates 6–30.
  - **Expected about zero:** the keys are already in the window and the route changes only the attention mask.
- **The credit's extra pass:** the time of one more G1 forward over the chunk without gradient, measured inside a
  training update against the whole update. Bootstrap teacher passes are included, so it is an upper bound.

## Readings (declared now; `route.py readout`)

**Panel:** the eye panel's 48 DEV episodes (`E.readout_panel`, 256 frames), with uniform fixations from
`default_rng([120330, episode])`. Probes start at frame 16 and repeat every 8 frames while t + 5 is inside the episode.
At each probe frame t, three windows (Codex's `20261203_predictive_eye` panel):
- one uniform window;
- the bottom-left HUD window;
- the map window covering the most creatures, when there is one. The simulator labels pick it; it is a diagnostic only.

**The measurement:**
- **What changes:** only the glimpse at frame t, the real crop against the same window at the periphery's acuity
  (Codex's blur). Same fixation, same history, same draws.
- **What stays the same (the user's point):** every later frame's real glimpse at the same fixation, in both branches.
- **The world's prediction:** frames t−8..t are entered into the context one by one (`context_pass`, as in a dream).
  Then for k = 1..4:
  - the forecast of frame t+k is the sampler's first call from pure noise;
  - the real frame t+k is then entered.
- **Error:** squared error of the forecast's periphery codes against the real ones, per cell, plus the lighting.
- **Native sampler at t+1:** the full sampler's coarse frame (2 seeds), and the pixels TSP draws from it in the probe
  window.

**The branches:**
- **The route alone:** the belief stays the sharp branch's.
- **The total:** the belief also follows the branch.

At the P1.5 start with the route off, the route alone must be exactly zero: a check of the readout.

**Habituation:** a second probe set looks at the same window at t and t+1. Four branches: sharp or blurred at t, times
sharp or blurred at t+1.
- **The t+1 look's credit:** its gain on frames t+2..t+5.
- **Habituation:** that credit after a sharp look at t is smaller than after a blurred one.

**Readings:**
1. **Is the route used?** The route-alone gain (blurred minus sharp error) at:
   - the occupied, unmoved creature cells of night creature windows;
   - uniform windows' own cells;
   - the whole map, per k.
   - **1b, added 12-03 (the user, before any readout ran):** the same readings on reading C. C is TSP's
     full-resolution drawing of every cell from the forecast coarse frame, scored against the real frame. It is in nats
     per RGB value, as in Codex's `20261203_predictive_eye`. Reading 2 is also reported on C.
     - **It complements B:** B can't see what the coarse codes don't carry (digits, identity beyond a blob). C is
       measured with TSP unchanged, so it shows how much of the glimpse reaches the drawing through the route, the
       coarse codes and the belief.
     - **Its ceiling:** TSP from the real coarse frame. There the route alone is exactly zero, because the belief is
       held and the coarse codes are real.
     - **The gap that leaves for the route:** forecast minus real, on the sharp branch.
     - **Read as paired differences:** the forecast is the first denoising call's estimate. Drawing it is a paired
       comparison, not the quality of a dream's frame (the smoke test: about +2 nats per value against the real coarse
       frame).
2. **Does the credit habituate?** As defined above, overall, on night creatures, and on pixel-identical HUD repeats.
3. **How the credit ranks windows:** the route-alone gain over all 81 cells and k = 1..4, by window kind, day and
   night.
4. **Does the world get worse?** The fixed monitor's G1 against the chooser arm at the same update.
5. **The untrained route:** readings 1 and 4 on P1.5 with the route switched on before any training.

**Statistics:** paired, with 95% episode-bootstrap intervals (Codex's `Panel`, 5,000 draws). Readings are reported
with their intervals and competing explanations. Keep, drop or next steps are for the discussion (no verdicts).

**Checkpoints read:**
- P1.5 with the route off (the check);
- P1.5 with the route on (untrained);
- the route arm at 500, 1,000, 2,000 and 3,000;
- the chooser arm's monitor, already measured.
