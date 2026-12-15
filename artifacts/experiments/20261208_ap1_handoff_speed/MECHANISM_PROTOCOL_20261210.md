# Craftax gaze, memory, and training compute

## Gaze comparisons

The frozen-world sample is the existing 736 held-out Craftax episodes with one interior and one ending window per episode. Evaluation starts from 32 factual uniform looks followed by 32 independently acquired looks on the same real frames and motor commands. Two draws use different gaze randomness, warmup choices, monitoring noise and future visual probes. The instructions to the eye and its temperature stay fixed. The serving head is the earlier 1,500-update bootstrap plus the 64-update 80% branch. The four-store world supplies a separate integration and quality test.

1. Cross 0%, 40%, 80% and 100% learned sampling with the same eye weights. Compare the ordinary visual score, log probability of the observed reward bin, continuation, near-terminal errors larger than one nat, reward Brier score and reward entropy. Episode resampling keeps both draws together.
2. Rotate the 100%-learned fixation tapes among the 16 episodes in each batch. This preserves the number of looks per location, sequence timing and repeats exactly. It disrupts the relation to the receiving scene. Report scene-contingent selection and its effect on prediction.
3. Within each acquired history, run an independent recurrent graph replacing only the current look with the other arm's recorded look and discard that new state. Cross the two factual look histories with the two current crops. Average the two orders for a symmetric attribution of the change in reward log likelihood. This measures the effect of substituting particular observations. Tail-specific averages are descriptive, conditional on the observed large errors and gains.
4. For the pure eye's positive and negative tails, replay both histories and both current crops on CPU with sharp versus 3×3-per-cell blurred pixels. Positions and current peripheral observations stay fixed. Check the sign of the sharp endpoint change against the native GPU results.
5. Quantify the effect of the original common-random-number comparison itself. Replace each learned policy draw with another draw from uniform using identical exposure coins. Compare all policies to a third independent uniform sequence, and compare learned and random exposure at each matched fraction. Use factual Mamba predictions at horizons 1/2/4/8 on matched tapes.
6. Check the independent 5,000-update checkpoint on the same panel at pure learned inference. Record the contrast with its own previously scored 80% and uniform policies.

The original 736-episode selection and thresholds predate this study. The tail and illumination strata are exploratory. Simulator labels are used only after a forecast has been made to describe the scene. The label join checks that actual rewards equal achievement increments plus 0.1 times the health change.

## Integration and biological comparison

Use the staged four-store world/eye path, advance actual fast-weight states, and compare the trained four-store checkpoint's native versus optimized updates through the 64/256-step transition. Measure memory against its own empty read on old and new terrain. Keep the perceptual experiment, the integrated world pretraining phase, and the planned motor and life stages explicit.

Compare rapid binding, recall, and replay from the complementary learning systems literature to the actual implemented connections. Test the effect of replacing archive content on a matched return, on Mamba via a generated observation, and on the following fixation. Estimate pre-look input dependence on real held-out scenes through matched component substitutions.
