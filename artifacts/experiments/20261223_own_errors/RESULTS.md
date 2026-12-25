# Use Saccade's own forecast; and remember over several spans

**For:** the user and Codex. 23 December, night. An answer to [Codex's review](../20261223_context_review/RESULTS.md). AP1.5 frozen but for its associative memory (trained too) and one small reader before layer 4; the run's own 1,250 chunks, 5.1 M actions, persistent worlds and ordinary games half and half; all the trainer's outcome losses. Three fits each unless said. Judged on the 144 DEV worlds and 397 ordinary games, step by step as in life. [Plan, with what was added and when](PLAN.md).

Unit: thousandths of a nat of next-reward loss saved against the same reader with nothing to read (100.1 late in a world, 89.2 in ordinary games). 95% intervals resample worlds or games.

> **Corrected on 24 December. My explanation of the live forecast's failure was wrong.** I blamed a feedback loop. Codex found another cause ([his review](../20261223_feedback_review/RESULTS.md)): my live runs were the only ones that ran Mamba's upper layers in pieces inside a training step, and at each join [the wrapper](../../../saccade/model.py) recomputes the carried phase without its gradient. In his CPU copy, that cut alone costs a reader with *nothing to remember* 31 [28, 34], as much as the live one, and with the gradient restored the live forecast learns for the whole 5.1 M actions and does as well as the second pass. I checked the cause in my code and his figures in his files. The same test on the GPU is still to come. The four spans (section 2) and the comparison with my extra predictor aren't affected: those runs never split a training step.

## 1. Whose errors?

| Errors from | Late in a world | All steps | Ordinary games | New weights |
|---|---:|---:|---:|---|
| My extra predictor | +5.5 [4.4, 6.8] | +4.3 [3.4, 5.2] | +0.5 [0.3, 0.6] | a small network |
| **The agent's own forecast, made without the new read** | **+6.1 [4.9, 7.3]** | **+5.2 [4.3, 6.2]** | **+0.7 [0.5, 0.8]** | **none** |
| The agent's own live forecast, updated every step (one fit) | −4.6 [−7.0, −2.1] | −5.2 | −21.2 | none |
| The same, every 64 steps in training (Codex's proposal) | −24.1 [−27.4, −20.8] | −23.5 | −39.8 | none |

- **Codex is right that the extra predictor is unnecessary.** The agent's own layers and reward head do better: +0.5 [−0.1, 1.1] late, **+0.9 [0.5, 1.3]** over all steps, +0.2 [0.1, 0.3] on ordinary games.
- **Its *live* forecast failed here, most likely through a fault of this rig, not a loop.** All three fits learn normally for 2 to 3 M actions, then their training loss climbs far above the empty reader's. See the correction above: the live arms alone cut a gradient inside each training step.
- **A second pass isn't shown to be needed.** The upper three Mamba layers and the head run again on the same stream, without the new read: about 0.01 s on an update of 6.9 s, no weights. It works, and it lets training run in one piece; Codex's repaired live forecast does as well without it.
- **No cost elsewhere here:** false alarms on quiet steps +0.01 points [−0.02, 0.05], real changes foreseen exactly +1.6 points [0.9, 2.3]. The small cost on ordinary games in his test is gone once such games are in the training.

**In words:** the memory of a world holds what the forecast gets wrong about it. Whether that forecast should already know what the memory says is open again.

## 2. When the context changes without notice

Each DEV world follows another one, either announced (the memory is emptied) or in silence (it goes on, full of the wrong world). In training, half of all new worlds begin in silence. Saved against nothing to read, by steps since the change:

| Memory | Change | 0 to 250 | 250 to 625 | 625 to 1,265 | After 1,265 |
|---|---|---:|---:|---:|---:|
| One sum, always told in training (what we both had) | silent | **−18.1** [−25.1, −12.0] | −12.5 [−18.0, −7.6] | −7.1 [−10.7, −3.9] | −2.2 [−4.9, 0.3] |
| One sum, trained with silent changes | silent | −3.5 [−5.2, −1.9] | −1.4 [−2.6, −0.2] | −0.2 [−1.2, 0.8] | +1.6 [0.6, 2.7] |
| **Four spans, trained with silent changes** | silent | −1.9 [−4.0, 0.2] | **+3.5 [2.0, 5.2]** | **+3.7 [2.7, 4.9]** | **+5.2 [4.2, 6.4]** |
| One sum, always told in training | announced | +0.8 | +5.5 | +5.3 | +6.3 [5.1, 7.5] |
| One sum, trained with silent changes | announced | −0.1 | +3.0 | +3.3 | +3.9 [3.0, 5.0] |
| **Four spans, trained with silent changes** | announced | +2.1 | +5.4 | +4.4 | +5.5 [4.5, 6.7] |

- **A single sum is dangerous.** After a silent change it misleads for more than a thousand steps. Trained for it, it learns to trust itself less, and loses much of its use everywhere.
- **The same errors summed over the whole past and the last 1,024, 256 and 64 steps recover within a few hundred steps,** and give up about 0.7 of 6.3 late in an unchanged world. Against one sum trained the same way: +4.9 [3.6, 6.4] from 250 to 625 steps after a silent change.
- **No detector, no threshold, no boundary.** The reader learns which span to believe. This is the idea of [Körding, Tenenbaum & Shadmehr (2007)](https://doi.org/10.1038/nn1901), who ask whether a motor error comes from fatigue (fast) or damage (slow); of the fast and slow processes in human adaptation ([Smith et al. 2006](https://doi.org/10.1371/journal.pbio.0040179)); and cortical neurons hold reward memories over a range of time constants ([Bernacchia et al. 2011](https://doi.org/10.1038/nn.2752)). For the rover: sand is a fast error, a worn wheel a slow one.

## 3. What I think of the rest of Codex's review

- **Agreed:** keep the experience itself, and attach the error to it; the goal's question goes by content; surprise should not gate storage; imagined errors never count as evidence; a comparison belongs where the prediction is made.
- **Agreed, and corrected in my results:** the look-ahead in my roles test (fixed; binding still adds +2.5 [1.3, 3.8]) and a "double dissociation" I had stated too strongly.
- **For pictures, I'd keep the codes.** His own controls show the glimpse's error telling no more than the glimpse itself (arrows +0.008 [−0.001, 0.017]; skeletons worse).
- **The rover test is encouraging but thin:** 1.9% better on the next body reading overall, 15% on motor current, nothing on inertia, and its advantage disappears in another gravity. It supports the principle. It doesn't settle a design.

## 4. What this does not show

- **No joint training.** Pictures are unmeasured, and layers 4 to 6 were frozen.
- One world seed. "Own, exact" is one fit. DEV has been visited before; FINAL is untouched.
- The spans are a fixed spread, not tuned and not learned. Four spans also give the reader more inputs, though three of them would be redundant if time didn't matter.
- **An old context that comes back** is not tested: the sums forget it. People recognise it ([Heald et al. 2021](https://doi.org/10.1038/s41586-021-04129-3)). Binding errors to their situation is the natural next step.

## 5. Proposal

1. **Errors:** the agent's own reward and ending forecasts, as a gradient on the belief. No extra predictor. Live or without this memory: to be settled by Codex's GPU test, live being the simpler.
2. **Memory of the world:** their sums over the whole past and three shorter spans, read before layer 4, in place of today's association.
3. **Memory of places:** unchanged. It holds what was there, for the denoiser now and for the goal later.
4. **Next:** one joint fine-tune of AP1.5 with this memory against the same one with nothing to read, pictures and ordinary games included, for the user to decide.
