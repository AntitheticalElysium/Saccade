# Sequential sparse reads trained by prediction

Use the already trained C-800 reader as the starting point. Hold its
representations and two immediate observations fixed for this comparison.
Replace the two historical observations per query group with two learned
hard choices from the full causal archive. The second choice sees the
native attention state produced by the first. Neither training nor
selection receives a coverage, novelty, age target, spatial-match label,
or teacher selection. Native memory inputs and their trained relative
position and time embeddings are preserved.

Compose exact native attention from each observation's log normalizer and
value expectation. Fit a trainable query residual conditioned on the
current native read. Start with native attention competition and use
straight-through categorical choices during training. Only the completed
two-choice trajectory is evaluated by the denoiser, against the real
percept with the ordinary ramped flow loss. Full archive moments can be
cached on replay for the mechanism test.

Compare hard unassisted retrieval on held-out episodes with the unchanged
two-plus-two reader and the same sequential architecture at initialization.
A usable result requires reduced archived-revisit prediction loss with
preserved aggregate prediction at the same visible budget. Check a fresh
split sample and price the equivalent sparse serving path before calling
the fix established. The fixed recent observations are held constant to
isolate historical retrieval.

The learned arm omits the inherited FrameScore term from attention as well
as selection. That term takes engineered coverage features. Relative-time
embeddings, the latent pose inputs and the native content projections stay.
The original reader uses its original weights and bias in the reference arm.

## Matched reader adaptation

The frozen sequential query improves archived loss against its
initialization and remains above the reference on full percept loss.
Evaluate original picks with the clean read to localize the regression.
Then train C's existing memory output projection, spatial stack and
percept heads on the same task loss using the ordinary cached inputs.
Run 1,536 updates with and without query-residual updates, from the same
starting weights and sampler seed. Both models use the clean reader and
sample the same two-step policy class. The fixed query control measures
what can be gained by adapting the reader alone.

## Learned replacement for the removed frame bias

The fixed-pick assay measures a +4.40% aggregate penalty solely from
removing the old frame bias. The larger spatial-stack adaptation overshot
on validation. Freeze the predictor again and give the native read a
zero-initialized query-key logit adjustment and a learned relative-time
logit adjustment. Their only supervision is the same percept prediction
loss. Keep the sequential query and two historical choices. Measure at
768, 1,536 and 2,304 updates. If the result passes, use the held-out sample
drawn with seed 721419 after excluding all 48 episodes from the first DEV
sample.

## Preserve the learned part of the original reader

Zeroing FrameScore also removed its learned confidence from time, stored
percepts and belief. Evaluate the existing confidence head using just those
native inputs and no coverage inputs. Reuse the same cached moments by
adding this learned scalar to their log partitions. The native selector
still uses hard, sequential choices over the entire causal archive. Fit
the same small query and time calibration by G1, with the world frozen.
Compare the initialized and learned versions at updates 0, 768 and 1,536.
