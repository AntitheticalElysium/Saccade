# Paired decision tables

Each 95% interval resamples entire episodes. All repeated draws and continuation seeds for an episode move together. The two continuation seeds began from one pretrained backbone. These intervals describe the sampled episodes, with training-seed uncertainty addressed separately by the per-seed rows in [the detailed benchmarks](BENCHMARKS.md).

## Scene motion on the same sampled trajectories

| Writer | Commit agreement | Native | Corrected | Change in pp |
| --- | --- | --- | --- | --- |
| ridge | Step, peripheral features | 92.9% | 96.5% | +3.58 [+2.56, +4.71] |
| ridge | Step, terrain logits | 94.0% | 97.6% | +3.58 [+2.58, +4.72] |
| ridge | Step, both confident | 88.5% | 92.1% | +3.63 [+2.62, +4.72] |
| ridge | Steps departing from recorded movement | 74.7% | 97.9% | +23.17 [+16.19, +31.09] |
| ridge | Cumulative endpoint, both readers | 51.8% | 72.7% | +20.90 [+16.02, +25.98] |
| ridge | No camera disagreement in 32 steps | 49.4% | 72.7% | +23.24 [+18.16, +28.71] |
| ridge | Through first sampled termination | 93.1% | 96.5% | +3.43 [+2.44, +4.54] |
| mub_min | Step, peripheral features | 93.9% | 97.8% | +3.88 [+2.94, +4.89] |
| mub_min | Step, terrain logits | 94.8% | 98.6% | +3.78 [+2.87, +4.75] |
| mub_min | Step, both confident | 91.2% | 94.9% | +3.74 [+2.84, +4.68] |
| mub_min | Steps departing from recorded movement | 77.1% | 99.4% | +22.28 [+15.85, +29.47] |
| mub_min | Cumulative endpoint, both readers | 54.9% | 79.7% | +24.80 [+19.34, +30.47] |
| mub_min | No camera disagreement in 32 steps | 51.8% | 79.9% | +28.12 [+22.27, +34.18] |
| mub_min | Through first sampled termination | 94.1% | 97.8% | +3.72 [+2.84, +4.66] |

The camera rows use the displacement integrated by the place memory as the reference. For an endpoint, each visual reader accumulates its own estimated displacements over the full 32 steps. Both must end at the memory address. Steps departing from the recording are a subset of the sampled paths. These are measures of internal consistency.

## Archived terrain by source of movement

| Cohort | Source | Scored occurrences | Ridge | Compact | Gap, pp | Gap without cue | Change in gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ordinary DEV | sample | 10677 | 95.4% | 95.6% | +0.17 [-0.22, +0.57] | +0.21 [-0.41, +0.88] | -0.04 [-0.47, +0.35] |
| Ordinary DEV | native_sample | 5264 | 95.3% | 95.3% | +0.02 [-0.46, +0.52] | -0.19 [-1.12, +0.78] | +0.21 [-0.50, +0.90] |
| Ordinary DEV | record | 5332 | 95.7% | 95.6% | -0.19 [-0.76, +0.32] | +0.60 [-0.72, +2.02] | -0.79 [-2.09, +0.33] |
| Higher-load DEV | sample | 6228 | 77.1% | 83.3% | +6.25 [+2.53, +10.57] | +6.05 [+1.86, +10.86] | +0.19 [-1.00, +1.37] |
| Higher-load DEV | native_sample | 3020 | 77.2% | 83.6% | +6.49 [+2.41, +10.72] | +5.23 [+0.07, +10.41] | +1.26 [-0.14, +3.05] |
| Higher-load DEV | record | 3904 | 78.8% | 84.0% | +5.20 [+1.51, +9.90] | +4.43 [-1.63, +10.40] | +0.77 [-4.00, +4.89] |
| Higher-load DEV | engine | 1492 | 78.9% | 83.5% | +4.62 [+2.43, +7.76] | +0.27 [-9.97, +9.73] | +4.36 [-4.79, +14.92] |
| Highest-load monitor | sample | 4563 | 75.3% | 81.7% | +6.42 [+2.53, +10.87] | +7.25 [+4.43, +10.87] | -0.83 [-2.80, +1.00] |
| Highest-load monitor | native_sample | 2268 | 75.5% | 79.3% | +3.75 [+1.12, +7.30] | +4.59 [+2.28, +7.91] | -0.84 [-1.76, +0.38] |
| Highest-load monitor | record | 2980 | 68.6% | 74.0% | +5.40 [-1.52, +12.91] | +4.40 [-7.49, +15.38] | +1.01 [-3.30, +6.42] |
| Highest-load monitor | engine | 1432 | 79.8% | 85.3% | +5.45 [+0.09, +12.98] | +6.77 [+0.76, +14.74] | -1.33 [-2.83, +0.27] |
| Fixed slow worlds | sample | 4514 | 80.5% | 77.9% | -2.59 [-8.98, +3.26] | -2.08 [-9.02, +3.06] | -0.51 [-1.85, +1.24] |
| Fixed slow worlds | native_sample | 4495 | 79.5% | 76.9% | -2.56 [-8.85, +3.94] | -3.65 [-9.70, +2.46] | +1.09 [-0.37, +3.48] |
| Fixed slow worlds | record | 5960 | 72.5% | 71.0% | -1.51 [-9.09, +6.38] | -4.61 [-15.01, +6.17] | +3.10 [-1.82, +9.27] |

The first two numeric columns are terrain classification accuracy after the cue. Each gap compares compact with ridge in percentage points. The change in gap subtracts the native gap from the conditioned gap. The earlier terrain is the last real observation before the branch. The compared arms always see the same scoring locations.

## Frozen backbone, only the bank swapped

| Fixed slow world | Seed | Ridge memory | Compact memory | Gap, pp | Change in gap |
| --- | --- | --- | --- | --- | --- |
| ridge | 73034 | 77.2% | 76.1% | -1.11 [-6.65, +3.12] | -6.42 [-16.08, +0.54] |
| ridge | 94673 | 74.9% | 73.1% | -1.81 [-6.97, +5.31] | +2.08 [+0.48, +5.52] |
| mub_min | 73034 | 85.2% | 83.4% | -1.81 [-8.64, +4.37] | +0.18 [-0.82, +1.71] |
| mub_min | 94673 | 84.7% | 79.1% | -5.63 [-14.06, +1.76] | +2.37 [-0.48, +7.13] |

Each row holds perception, the denoiser, visual-motion coefficients, gaze head, terrain probe and motor prior fixed. Each writer supplies a movement tape once. Different rows can have different source movements.

## Each world generates its own path

| Writer | Measure | Native | Corrected | Paired difference |
| --- | --- | --- | --- | --- |
| ridge | both_readers_end | 57.8% | 69.5% | +11.72 [+6.25, +17.97] |
| ridge | visual_consistency | 95.6% | 96.7% | +1.10 [+0.49, +1.81] |
| ridge | endpoint16 | 62.5% | 64.1% | +1.56 [+0.00, +3.91] |
| ridge | end_pose | 38.3% | 39.8% | +1.56 [-1.56, +4.69] |
| ridge | exact_path | 34.4% | 35.2% | +0.78 [+0.00, +2.34] |
| ridge | ended | 7.8% | 7.8% | +0.00 [+0.00, +0.00] |
| ridge | actual_pixel | 0.0430 | 0.0451 | +4.74 [-1.55, +11.35] |
| mub_min | both_readers_end | 60.9% | 76.6% | +15.62 [+8.59, +23.44] |
| mub_min | visual_consistency | 96.4% | 97.5% | +1.17 [+0.71, +1.73] |
| mub_min | endpoint16 | 65.6% | 65.6% | +0.00 [+0.00, +0.00] |
| mub_min | end_pose | 42.2% | 43.8% | +1.56 [+0.00, +3.91] |
| mub_min | exact_path | 35.2% | 35.9% | +0.78 [+0.00, +2.34] |
| mub_min | ended | 7.0% | 7.8% | +0.78 [+0.00, +2.34] |
| mub_min | actual_pixel | 0.0537 | 0.0553 | +2.93 [-0.02, +6.13] |
| both | both_readers_end | 59.4% | 73.0% | +13.67 [+8.59, +19.53] |
| both | visual_consistency | 96.0% | 97.1% | +1.14 [+0.66, +1.72] |
| both | endpoint16 | 64.1% | 64.8% | +0.78 [+0.00, +1.95] |
| both | end_pose | 40.2% | 41.8% | +1.56 [+0.00, +3.52] |
| both | exact_path | 34.8% | 35.5% | +0.78 [+0.00, +1.95] |
| both | ended | 7.4% | 7.8% | +0.39 [+0.00, +1.17] |
| both | actual_pixel | 0.0484 | 0.0502 | +3.74 [-0.36, +7.91] |

Use draw zero of the native and corrected self-fed runs with aligned commands and random draws. Their paths can diverge. End pose and exact path compare to the recording. Actual pixel is the relative change in raw replay error against the recorded video, including divergent positions. Each other entry is a difference in percentage points.

## Pooled quality and dynamic changes

| Source | Outcome | Count | Cue effect on ridge | Cue effect on compact | Compact vs ridge with cue |
| --- | --- | --- | --- | --- | --- |
| sample | camera | 16384 | +3.58 [+2.56, +4.71] | +3.88 [+2.94, +4.89] | +1.31 [+0.29, +2.61] |
| sample | agreement_unconditional | 16384 | +3.63 [+2.62, +4.72] | +3.74 [+2.84, +4.68] | +2.78 [+0.94, +4.94] |
| sample | terrain_archive | 21468 | +1.15 [+0.43, +2.22] | +1.01 [+0.52, +1.60] | +3.26 [+1.70, +4.99] |
| sample | pixels | 10998 | -3.17 [-5.35, -1.50] | -7.02 [-11.21, -3.29] | -2.69 [-20.37, +16.61] |
| sample | archive_rgb | 14255 | -9.65 [-17.22, -4.00] | -15.83 [-24.45, -5.58] | +4.51 [-11.14, +29.23] |
| sample | mob_rgb | 12166 | -0.65 [-1.29, -0.20] | -1.66 [-3.48, -0.22] | +7.84 [+1.03, +16.60] |
| sample | appeared_rgb | 5572 | -0.54 [-1.21, -0.05] | -2.04 [-3.90, -0.30] | +5.96 [-1.68, +14.99] |
| sample | vanished_rgb | 5402 | -4.23 [-10.01, -0.99] | -14.11 [-21.95, -3.81] | -14.07 [-41.62, +28.18] |
| sample | new_rgb | 98562 | -0.24 [-1.40, +0.82] | -0.62 [-2.42, +0.98] | +4.31 [-9.22, +17.81] |
| sample | fine | 10998 | -1.22 [-2.30, -0.32] | -6.92 [-11.25, -3.11] | -4.59 [-19.96, +10.16] |
| sample | reward | 10602 | -1.34 [-2.66, -0.35] | -1.31 [-4.04, +0.93] | -9.97 [-17.02, -2.75] |
| sample | change_factual | 9647 | +1.70 [+0.71, +2.77] | +1.95 [+0.71, +3.20] | +1.71 [-1.05, +4.50] |
| record | camera | 8192 | +6.60 [+4.66, +8.70] | +7.29 [+5.31, +9.46] | +1.12 [+0.15, +2.29] |
| record | agreement_unconditional | 8192 | +6.43 [+4.45, +8.59] | +6.97 [+4.98, +9.16] | +2.31 [+0.74, +4.14] |
| record | terrain_archive | 12216 | +3.13 [+1.33, +5.30] | +3.27 [+0.76, +6.18] | +2.90 [+0.65, +5.42] |
| record | pixels | 8192 | -11.51 [-20.22, -4.85] | -18.64 [-29.83, -8.33] | +10.65 [-6.30, +31.91] |
| record | archive_rgb | 12216 | -31.25 [-44.08, -16.38] | -33.45 [-48.02, -8.79] | +20.88 [-11.19, +62.45] |
| record | mob_rgb | 9136 | -3.35 [-6.14, -0.66] | -5.80 [-10.71, -1.06] | +15.31 [+7.47, +26.20] |
| record | appeared_rgb | 4360 | -3.76 [-7.13, -0.73] | -6.92 [-11.93, -1.32] | +12.61 [+4.87, +22.71] |
| record | vanished_rgb | 4292 | -20.00 [-35.78, -5.48] | -31.23 [-45.19, -10.33] | +0.02 [-30.77, +40.22] |
| record | new_rgb | 104112 | +4.57 [+0.10, +10.47] | +2.55 [-4.77, +15.13] | +8.49 [-8.28, +30.20] |
| record | fine | 8192 | -11.26 [-18.62, -5.33] | -20.67 [-33.98, -8.05] | +11.25 [-3.93, +28.16] |
| record | reward | 8192 | -3.12 [-8.19, +1.95] | -4.91 [-11.95, +0.44] | -5.38 [-12.31, +1.46] |
| record | change_factual | 7276 | +8.66 [+4.88, +12.92] | +8.80 [+5.23, +12.62] | +4.26 [-0.61, +9.41] |
| engine | camera | 3456 | +7.20 [+3.89, +10.74] | +9.20 [+5.63, +13.10] | +1.30 [+0.11, +2.77] |
| engine | agreement_unconditional | 3456 | +8.68 [+4.73, +13.10] | +9.43 [+5.70, +13.44] | +3.56 [+0.07, +7.95] |
| engine | terrain_archive | 2924 | +1.30 [-0.57, +3.95] | +2.87 [-0.35, +7.91] | +5.03 [+2.15, +8.87] |
| engine | pixels | 3456 | -18.00 [-33.33, -3.89] | -21.05 [-37.70, -2.90] | +9.57 [-18.90, +51.47] |
| engine | archive_rgb | 2924 | -2.25 [-16.17, +12.32] | -34.47 [-60.11, +4.30] | -2.44 [-30.92, +46.90] |
| engine | mob_rgb | 4972 | +0.54 [-2.36, +3.55] | -2.44 [-7.83, +2.52] | +20.13 [+3.73, +46.90] |
| engine | appeared_rgb | 1972 | -0.37 [-3.15, +2.04] | -4.19 [-9.59, +0.57] | +6.78 [-4.91, +26.84] |
| engine | vanished_rgb | 1976 | -5.35 [-30.20, +13.60] | -26.75 [-58.30, +17.49] | -22.74 [-63.39, +59.56] |
| engine | new_rgb | 17380 | -0.69 [-8.81, +16.01] | +3.70 [-10.40, +27.74] | +3.11 [-6.82, +7.33] |
| engine | fine | 3456 | -16.38 [-29.87, -3.18] | -15.24 [-28.37, -1.47] | +16.84 [-10.48, +51.75] |
| engine | reward | 3456 | +2.38 [-0.47, +6.16] | +0.82 [-2.61, +4.79] | -2.84 [-13.26, +7.56] |
| engine | change_factual | 1852 | +4.75 [-2.30, +11.55] | +6.32 [+0.02, +12.98] | +1.24 [-6.74, +9.15] |

Camera, unconditional agreement, archived terrain and changed-cell accuracy are percentage-point differences. All other deltas are relative error or negative log likelihood in percent. For sample rows the pixel comparisons use common poses matching the recorded position and reward uses a matching path prefix. The engine and record controls also have true pixels after divergent commands or failed camera registration. Counts include the same roots revisited under multiple policies or seeds. Sample and record include all three cohorts. Engine uses only the two higher-load cohorts.

In the cohort tables, sample uses the corrected motion-generating world, native_sample uses the original, record supplies recorded movement, and engine supplies executed movement from the alternative command sequence.
