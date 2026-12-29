# The cost of changing memory age to save time

The pilot's plan leaves the second half open. The older schedule switches from 64 to 256 frames per stream after 12.8 million observations. The query design admits only rows *before* each block into Mamba. A length change would therefore also change the recent evidence available to the policy and forecast. Throttling a memory lookup or changing the chunk shape for engineering convenience can silently change this property.

With all 144 existing persistent DEV worlds aligned at zero as in the pilot, 1,214 of 1,252 repeat wakings have the earlier waking achievement in the offered history at length 64. At length 256 that becomes 990. The first reward received at step s+1 settles row s, which becomes available when s+1 is no later than the first observation in the current block. The averaged probabilities under uniform phase are different. These are availability counts only.

**Before scoring the effects.** Use the 5,000-update Craftax model unchanged. Run the held-out histories with the same observed frames, commands, recorded looks, crops, unrelated noise, and the same numerical CPU recurrence in blocks of 64. On each rebuild vary only which previous rows Mamba can read, preserving the absolute clock and allowing all subsequent beliefs and records to evolve. Test the 64 baseline, a 128 cutoff, a 256 cutoff with all four possible alignments of the 64-blocks, and an empty-read control. Whole-world paired intervals. Report actual log loss on later rewards, sleep, first achievement, and repeat wakings including the ones where the earlier award was just made inaccessible. Compare the no-reward bin with the +1 bin. This isolates availability, not the effect of learning through 256 steps or of a different optimizer schedule. No changes to the ongoing maze work.

## Results

I replayed 362,880 real transitions in the 144 DEV worlds under all seven schedules. Every alternative began at the world's start. The bodies receive the same evidence and action tape. The stored states and messages are allowed to respond to each schedule. The block of arithmetic stays 64, isolating the time when new records become visible. Averages over offsets combine the four conditions within a world before resampling, so the effective sample size stays 144. [Computation](blocks.py) · [Full tables](granularity.json)

| Target | Count | 256 aligned − 64 | 256 averaged over offsets − 64 |
|---|---:|---:|---:|
| All later rewards | 181,224 | −0.000065 [−0.000208, 0.000069] | −0.000048 [−0.000170, 0.000069] |
| First waking achievement | 738 | +0.1245 [0.0901, 0.1605] | +0.1402 [0.1085, 0.1743] |
| All repeat wakings | 1,252 | +0.0073 [0.0025, 0.0127] | +0.0034 [0.0003, 0.0070] |
| Earlier waking retained at both aligned lengths | 990 | −0.0008 [−0.0017, 0.0001] | — |
| Earlier waking lost at the longer aligned length | 224 | +0.0556 [0.0341, 0.0775] | — |

These are changes in actual reward log loss, nats. Negative is better. The 224-event group spans 71 worlds. In 38 further repeat events the earlier achievement is absent from even the shorter read. Those 38 help the long schedule on average. The first-event effect cannot be explained by losing access to the earlier award in the same life, since there is no such award yet. It concentrates after the first 256 observations (+0.155 [0.111, 0.202]). Evidence carried across lives can interfere here, as the independent head intervention shows. These data do not decompose that effect exactly.

**Choice.** Keep a regular opportunity for Mamba to read new evidence while testing longer recurrent gradients. Averaging over ordinary steps alone conceals the regression. [Separate implementation test](REFRESH.md).
