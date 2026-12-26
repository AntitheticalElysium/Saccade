# Why is the comparison for earlier lives noisy?

The initial split at current light level 0.5 showed opposite results for bright and dim returns at checkpoint 2. This is an exploratory examination of those same scored cells before any checkpoint 1 results. Use the last unobscured observation, never an occluding creature, to classify the light in the source. Check low-to-low, low-to-high, high-to-low and high-to-high, whether there was ever a same-light observation of the latest terrain, and whether the current frame is in the first eight observations of a life. Repeat on checkpoint 1 when available. Inspect overlap between changed places and life boundaries and robustness of the error on bright targets to removal of rare errors.

If useful, check how much of the shift comes from the real-code reader floor, target noise level, light phase and relative age. A correlation with source illumination does not establish reliance on a particular memory. Conditioning on outcome cohorts cannot by itself tell the reader from the representation it inherited. These are additional observations outside the original claims.

## Split confirmed across ages, subject to one trajectory

| Unchanged returns from an earlier life | Cells | Pilot / AP1.5 at 2,500 | At 5,000 | Direct reads off at 5,000 |
|---|---:|---:|---:|---:|
| First frame, bright | 1,656 | 1.410 [1.290, 1.540] | 1.539 [1.416, 1.677] | 1.008 [0.978, 1.038] |
| First frame, dark | 1,583 | 0.682 [0.591, 0.785] | 0.590 [0.496, 0.689] | 0.917 [0.898, 0.940] |
| After first frame | 13,784 | 1.115 [1.042, 1.197] | 1.001 [0.867, 1.148] | 0.902 [0.885, 0.918] |

The average ratio for the full earlier-life group at 5,000 was 1.083 [0.933, 1.230]. Pooling bright and dark resets cancels effects of opposite sign. The bright disadvantage largely disappears when the spatial path is withheld and also occurs on the pure-noise input. The reset is special because the camera has no preceding frame from the same life. A general recommendation to keep or remove old experience on all later-life frames is not supported.

Operationally, evaluate three separate quantities next time. The terrain a new body expects before seeing anything, the evidence available once it actually senses the current lighting, and the appearance decoded under that lighting. Keeping the illumination input to the evaluation decoder identical in the real-code and forecast cases is useful for one question. It cannot establish the ability to predict illumination. Adjudicate whether the desired observation at respawn is a forecast or a reset anchor. Preserve the clock only to the extent the agent can measure or infer it. Do not feed simulator light as an extra cue to fix a benchmark.

[2,500](light_1.json) · [5,000](light_2.json) · [Graph](craftax.png)
