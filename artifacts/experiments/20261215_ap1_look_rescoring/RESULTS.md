# Results (12-15, AP1 paused 21:06-21:35 after checkpoint 4)

**Setup.** `run/rescore.json`, produced by `rescore.py ckpt_02 ckpt_04 ckpt_03` in 26 minutes.
- **Shared tape:** checkpoint 3's. It was made by eye version 1021, the eye whose looks trained the world from
  checkpoint 2 to checkpoint 4.
- **Parity:** the uniform arm reproduces every logged monitor reading to 1.2e-7 or better.

**Held-out G1, 2,000 windows (lower is better):**

| Looks | ckpt 2 (20%) | ckpt 3 (30%) | ckpt 4 (40%) |
|---|---:|---:|---:|
| Uniform (the logged monitor) | 0.00201 | 0.00213 | 0.00200 |
| Eye v1021, identical tape for all worlds | 0.00184 | 0.00183 | 0.00175 |
| The checkpoint's own served eye | 0.00185 (v1021) | 0.00183 (v1021) | **0.00211 (v2271)** |
| P1.5's monitor (uniform), same frames | 0.00289 | 0.00233 | 0.00217 |

**Readings:**
1. **No degradation under the trained-on looks.** On v1021's looks, the world held level from checkpoint 2 to 3
   (−0.5%), then improved from 3 to 4 (−4.4%). The uniform rise at checkpoint 3 reversed at checkpoint 4, to below
   checkpoint 2.
2. **The first 2,500 updates after the switch were a stall under both look sets.** Over the same frames, P1.5
   improved 19%. This run cannot say whether the switch caused the stall.
3. **The uniform rise is not about the HUD crops the eye stopped training on.** Split by the target frame's look, the
   uniform rise from checkpoint 2 to 3 is even:
   - HUD windows +6.5% (n=588);
   - other windows +6.7% (n=1,374).

   The arms differ in the context's looks: the eight context frames, plus the place memory written over the episode.
   For "other" target windows with v1021 contexts, G1 went 0.00174 → 0.00171.
4. **The eye's looks help held-out prediction, even for a world never trained on them.** At checkpoint 2, G1 is 8.5%
   lower on v1021's looks than on uniform ones. It is also 10% lower for windows whose target looks elsewhere, which
   points to a gain carried by the context. The gap was 14% at checkpoint 3 and 12.5% at checkpoint 4.
5. **The 40% eye (v2271, served since checkpoint 4) picks looks that predict worse than uniform.**
   - **G1 on the same world:** 5% worse than uniform, and 20% worse than v1021's looks.
   - **Where v1021 looks:** the player window takes 18.3%, the corners 3.4-4%, and the HUD 5.4% in total.
   - **Where v2271 looks:**
     - the windows around the player but not on it (2.9-4.1% each), while the player window drops to 1.4%;
     - the status-bar window (centre row 7, column 3) at 9.0%;
     - the HUD at 24.5% in total. Uniform puts 28.6% there.
   - **Why the release still passed it:** its guards (outcome and interior visual likelihood over rollouts) do not
     include one-step G1. From checkpoint 4 on, training uses 80% v2271 looks.
