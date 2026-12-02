# Direct place-addressed fast weights with layer-specific values

Test the proposed factorization before changing Saccade's architecture.
Share HaSH's frozen sparse place keys and a single regularized inverse
covariance across all eight streams of output values in a denoiser, one
output per layer. Layers retain separate learned T3 value bases and
injections. Use unit write weights for this test, as in HaSH. A shared
learned weight with per-layer payloads is a separate question.

1. Check that concatenating the eight value streams and using one
   covariance reproduces independent identical-key, identical-weight
   ridge banks, including gradients with respect to the shared keys and
   shared weights.
2. Replay the original frozen T3 DEV requests. Take each layer's actual
   projected contextual values, bind each calibrated world cell's
   values to its learned phase address at write time, and read its
   address at the target pose. Use the same five-step write lag.
   Write all cells and leave the remaining nonspatial tokens on the
   native path. No donor history or read-time alignment enters the
   new bank. The intervention substitutes target-frame values only.
   Earlier context and production of stored values use native T3.
   Compare with the native read and the existing supplied-value control,
   including exact and unwritten poses, new cells and full loss.
3. Time the shared bank implementation by itself in the real replay.
   Check the current full 62-write HaSH update against its matched
   no-memory path at the native 64- and 256-step shapes. Separate
   integrated training, observed replay cost and any extrapolation.

The frozen transplant can show whether the two interfaces already work
together. It does not validate joint learning, learned sparse admission,
an imagined-motion path, or replacing the native T3 bank for the context
pass. No full pretraining run is needed for these tests.
