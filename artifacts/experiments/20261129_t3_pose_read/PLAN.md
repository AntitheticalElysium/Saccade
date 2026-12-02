# Localizing World-T3's shifted-view failure

Use the finished T3 checkpoint, its original DEV requests, and only writes that were
available at the request. Do not train or change the world. This diagnostic asks
whether the limitation comes from Saccade's position code, the projected key and
ridge read, or the mapping between screen slots across views.

1. Check whether the frozen position code and learned camera offsets recover
   correspondence to the latest historical sighting. Check how much one written
   view can supply, how the raw and projected cosine rankings prioritize such
   views, and how much the ridge coefficients actually weight them.
2. Replay the measured write weights and frozen keys with one-hot terrain as a
   diagnostic value. Separate a native query at the target pose, querying a
   written donor without changing the output slots, and changing only the slots
   of that same read. Compare the trained keys with unprojected phases at
   matched feature scale. Report the matched donor-covered cells for all arms.
   Count how common these targets are on TRAIN, excluding the monitor episodes.
3. If the GPU is free, test the same intervention on the actual eight trained
   banks and denoiser. Use an oracle to choose an available donor, and compare
   the same recovered latent read supplied at unchanged and aligned slots.
   Also supply the observed value from that same donor at the aligned slots.
   Hold the rest of the denoiser input, state, diffusion noise, and scored cells
   fixed. Reproduce the native read. Treat donor choice as a diagnostic,
   not a deployable retrieval rule.

All geometry and terrain labels are evaluation-only. The replay will not
establish closed-loop performance or solve shifted-view retrieval in production.
