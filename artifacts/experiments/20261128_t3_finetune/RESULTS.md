# World-T3's memory, fine-tuned into P1.5: results (11-29)

**The setup:**
- World-T3's test-time-training memory, eight banks (one per denoiser layer), fine-tuned into P1.5 for 3,000 updates
  of the full P1 objective, with the optimizer continued. Plan, adaptations and checks: `PLAN.md`.
- Training ran 00:08-02:56 at 3.38 s per update, with a 4.15 GiB peak. It was the third launch: the first two ran out
  of GPU memory at update 2 (`PLAN.md`, change 5).
- **The readings** are on 34 DEV episodes, 2,080 requests and 2,769 archived cells (1,207 at an exact written pose,
  1,562 at an unseen one), with the same requests, levels and noise for every checkpoint.
- **Every number** is the paired change in ramp-weighted denoising error, with a 95% bootstrap interval over episodes.
  Negative is better.

## What the memory does at update 3,000

| Cells (count) | Memory vs emptied memory (same weights) | vs foreign memory | vs P1.5 | Supplied evidence vs the memory's read |
|---|---:|---:|---:|---:|
| Archived, exact written pose (1,207) | **−37.1%** [−43.8, −31.8] | −39.4% [−45.8, −33.8] | −36.2% [−42.6, −31.0] | −1.3% [−4.8, +3.6] |
| Archived, unseen pose (1,562) | +0.4% [−1.9, +2.7] | −4.1% [−7.2, −0.0] | +2.7% [−0.4, +5.3] | **−34.4%** [−38.4, −30.2] |
| Archived, all (2,769) | −15.5% [−20.0, −11.7] | −18.9% [−23.2, −14.7] | −13.8% [−18.5, −9.8] | −24.1% [−27.4, −20.1] |
| Archived after a change already written (191) | −10.6% [−16.0, −5.9] | −15.5% | −9.6% | −18.8% |
| Recent returns, within the denoiser's reach (854) | −17.0% [−25.4, −10.3] | −20.2% | −15.9% | −0.2% |
| Previous view, camera still | −1.0% [−1.4, −0.6] | −1.8% | +0.5% [−0.2, +1.2] | 0.0% |
| Previous view, camera moved | −1.0% [−1.4, −0.5] | −1.9% | +1.7% [+1.0, +2.3] | 0.0% |
| New cells (3,742) | **+4.1%** [+2.1, +5.9] | +0.7% [−1.8, +3.5] | +5.5% [+3.2, +7.7] | −0.1% |
| HUD / glimpse / lighting | −0.2% / −1.2% / −5.6% | | −3.8% / −1.1% / −1.1% | |
| **Full loss** | −2.3% [−3.0, −1.7] | −3.8% [−4.6, −3.1] | **−0.95%** [−1.73, −0.18] | −1.9% |

At signal 0 (pure noise), the archived cells against the emptied memory give −15.9%: −36.2% exact, −1.4% unseen.

## Across the checkpoints (memory vs emptied memory)

| Update | Archived, exact | Archived, unseen | New cells | Full loss | Full loss vs P1.5 |
|---:|---:|---:|---:|---:|---:|
| 500 | −21.0% | −0.4% | +4.4% | −1.2% | +0.8% |
| 1,000 | −29.9% | +0.3% | +5.0% | −1.6% | −0.3% |
| 2,000 | −35.3% | +0.4% | +5.7% | −2.0% | −0.5% |
| 3,000 | −37.1% | +0.4% | +4.1% | −2.3% | −0.95% |

## What it says

1. **At poses it has written, the memory works, and its content is what helps.**
   - At those poses it cuts the error on archived cells by about 37%, against both the emptied and the foreign memory
     on the same weights.
   - The gain grew over the fine-tune, and is still growing slowly at 3,000.
   - The supplied evidence (each archived cell's slot from the latest stored frame that showed it) does no better there
     (−1.3%, not significant): at a written pose the bank already returns what was stored.
2. **At unseen poses it does nothing, though the evidence is usable.**
   - These are 56% of archived cells. Against the emptied memory: +0.4%, not significant at any checkpoint.
   - The supplied evidence cuts the error by 34% at the same cells. The denoiser can use earlier observations of those
     cells; the pose-keyed read cannot return them.
   - That is what the frozen interface audit predicted: a direct read at an unseen pose recalled 41.5%, against 96.2%
     for an aligned donor view. World-T3's memory reads the target's own pose, and its revisits are exact by
     construction.
   - So this result locates the failure in retrieval and alignment, not in uptake or storage.
3. **It hurts new cells.** These are cells never seen in the episode: +4.1% against the emptied memory, +5.5% against
   P1.5. At a cell it has never seen, the read returns the base readout W2⁽⁰⁾ φ(k) or a blend of nearby stored views,
   and the denoiser trusts it somewhat. Against the foreign memory the difference is not significant (+0.7%). So it is
   the presence of an intact read, not its content, that costs here.
4. **The learned write weight became selective, mildly toward novelty.**
   - Its mean rises with depth: 1.27 in bank 0 to 4.3-4.6 in banks 6-7.
   - In the deeper banks its spread is wide (5th-95th percentile 0.0002-12).
   - It is higher for frames at a pose's first visit than at a revisit (bank 6: 5.17 against 4.33).
   - It is higher for frames with new cells than without (5.00 against 4.40).
   - That is the direction World-T3 intends: discount redundant writes.
5. **The whole model is slightly better than P1.5, and that comparison cannot yet be credited to the memory.**
   - **The gain:** the full loss is −0.95% [−1.73, −0.18] against P1.5.
   - **The competing explanation:** 3,000 more updates of the whole model. The separating control is the planned
     matched no-memory continuation (same updates, same stream), which has not been run.
   - **What the same-weights controls show:** the emptied and foreign memories (−2.3%, −3.8%) show that this model
     uses its memory's content. But an emptied memory is outside its training distribution.
   - **Drift:** at update 500 the fine-tune had drifted (HUD +13%, lighting +11% against P1.5), and that drift was
     gone by update 3,000.

## Training health

- **Gates:** opened smoothly to norms 0.12-0.32 by update 1,000 (largest in banks 3-5), then held.
- **The memory's gradient norm** stayed 0.01-0.14, against the backbone's 3-10. The global clip at 1.0 did not starve
  either.
- **No non-finite values**, and no innovation-matrix failures.

## Not established here

- **The benefit over ordinary fine-tuning:** needs the matched no-memory control.
- **Generation:** the sampler's context pass does not yet write the banks. This was teacher-forced only.
- **Unseen-pose retrieval:** needs an addressing and alignment step. The supplied evidence shows that −34% is
  available there.
