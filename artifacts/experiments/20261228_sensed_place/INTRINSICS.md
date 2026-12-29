# If even camera calibration is missing

Our main optical comparison knows what ray each sensor element measures. This is ordinary equipment metadata for a designed robot, but not a safe assumption for unknown public video. [Gordon et al.](https://arxiv.org/pdf/1904.04998) trained camera parameters through reprojection. Their analysis highlights the information that rotation can supply about the camera. No such cue sets a physical distance unit by itself.

Test a deliberately constrained question on CPU, outside the world. On the 27 × 27 coarse RGB stream with a square-pixel lens, a known sensor layout, constant height and a fixed tilt, can natural turns constrain one focal length and one tilt? Hold the known principal point fixed, assume the robot turns around gravity. Fit a different unknown turn amount per pair. **Do not** feed the program the measured movements, the button, a range estimate or a simulator label to decide which pairs look like turns. The program may prefer those pairs where a horizontal displacement accounts for most of the change. Compare the estimate with three different starting focal lengths. Measure sensitivity to more mixed content where translation and rotation are harder to separate.

Evaluate only after fitting, using the metadata and development recordings for a grade on real turns with negligible translation. Report the absolute change in the recovered turn and the fraction of recorded movements such a selected view covers. Even a perfect result would not establish arbitrary moving-camera pretraining, per-video scale, in-use localization or access to the destination image at forecast time. The only change under investigation is learning a calibration property from the footage.

**After the first grade**, there are only 102 turns with under 1 cm translation and yaw above .05 rad on DEV. Only three were also selected by the horizontal criterion. The camera estimate is a fit to *mixed* movements. It needs an ordinary-movement check. Keep every parameter as fitted, choose 32 additional ordinary observations per world uniformly regardless of apparent motion, report angular error by path length and strong-turn frequency, and resample entire walks. Treat this as descriptive and not a new independent lens setting. An effective yaw fit need not imply an accurate physical camera.

## What happened with rotations

[Raw calibration](lens.json) · [Mixed-motion check](lens_ordinary.json) · [RGB fit](intrinsics.py) · [Ordinary pairs](lens_check.py)

There were 48,236 candidate displacements on TRAIN. I fit on 1,024 candidates with the lowest residual-to-copy ratio and an equal-size random subset of candidates. From focal lengths initialized at 25, 32 and 50, the first group converged to 40.89–42.20, the second 38.66–39.24. The true value was 38.14. Learned tilt was 4.20–4.50° versus 5.71°. In the small set of 102 near-pure turns, the absolute yaw error with these estimates was .27–.33°, against .48–1.05° keeping the initial guesses and tilt zero, and .36° using the actual camera. On 3,072 ordinary steps from 96 DEV walks the changed lens produced errors over two degrees, also occasionally beating the real lens under the incorrect rotation-only assumption. This is a caution about a good fit. The estimated lens can compensate for neglected motion and for a coarse, partially overlapping pixel grid.

## A more direct test

Learn the two constants **inside the same optical learner** as [the main experiment](RESULTS.md), this time accounting for translation and allowing depth estimates to adapt. Replay the same 2,400 updates and seed. Retain the principal point, pinhole, and planar camera assumptions. Use a default focal length of half the sensor width (32), a second starting guess of 50, zero tilt, and the same cosine-free optimizer schedule. Change the ray code as well as the optical projection so the image branch cannot read the correct lens from a fixed tensor.

Compare two conditions, RGB only and RGB with the imperfect instrument. For each use both variable initializations and a fixed 32 guess against the known lens already measured. Check the lens, range accuracy, drift, and fraction of visible rays, whether or not they improve. For unanchored scale keep the single MONITOR conversion used in the other tests. Both learned-camera and fixed-camera models are graded in the same physical system. The design is exploratory and does not change the commissioned arm.

## Joint camera result

**Learning those two constants recovered the useful distance signal. It did little for the accumulation of motion error from video alone.** The reference camera is 38.136 px focal length and 5.711° tilt. Each learner had 2,400 updates on the same pairs, with the same randomly initialized image and, if applicable, motion estimator. Matrix projection and the network's input rays both use the candidate lens. No clean angle, pose, depth or action was used by the video learner. As in the main comparison, one scale on MONITOR is used to express the unanchored distances in physical units for judging. The old-address grades use each candidate's **own rays on both ends**.

| Motion source | Lens start | Final focal | Tilt | Depth within ×1.25 | 64-step position error | Correct old sample |
|---|---|---:|---:|---:|---:|---:|
| RGB pairs | 32 fixed, zero tilt | 32.00 | 0.00° | 46.1% | 4.41 m | 1.65% |
| RGB pairs | 32 | 38.65 | 5.28° | 73.1% | 4.39 m | 1.85% |
| RGB pairs | 50 | 38.66 | 5.26° | 74.6% | 4.43 m | 1.67% |
| RGB pairs | Known | 38.14 | 5.71° | 73.6% | 4.37 m | 1.70% |
| Noisy local motion | 32 fixed, zero tilt | 32.00 | 0.00° | 73.6% | .56 m | 18.07% |
| Noisy local motion | 32 | 38.59 | 5.07° | 89.7% | .56 m | 26.81% |
| Noisy local motion | 50 | 38.58 | 5.07° | 89.9% | .56 m | 26.26% |
| Noisy local motion | Known | 38.14 | 5.71° | 89.0% | .56 m | 26.9% |

These are paired development tests in one planar environment. The 32 and 50 trials vary the lens initialization, not the seed of the entire network. The unknown scale of RGB-only footage survives this test. A learned focal length in pixels does not determine translation in metres. In contrast, a relative baseline tied to a body can set that unit. Changing the focal length mostly changed distance and where old rays were filed. The active sensor is unchanged in the last four rows, so their identical 64-step drift is expected. The final optical objectives still project roughly 73–74% of the sampled pixels in bounds. The other rays did not get the same color evidence.

I would use the known camera on a calibrated body and consider fitting a small, shared calibration per recording or physical camera where it is missing. Reject an uninformative recording for **that teaching signal** rather than pretending it shows a known body moving through metric space. Observations can still teach the appearance and temporal components. This fit supplies no evidence of general calibration for unknown crops, multiple cameras within a clip, zoom, nonrigid motion, changing pitch or rolling shutters.

[Train](lens_learn.py) · [Evaluate](lens_grade.py) · [Per-condition results and maze intervals](lens_effect.json) · [Known-camera reference](RESULTS.md#3-the-measured-local-results). Run `intrinsics.py train`, `intrinsics.py test` and `lens_check.py` for the rotation-only experiment. For the joint experiment use `lens_learn.py train`, then `lens_grade.py` in a fresh process so the grader's own constants are independent.
