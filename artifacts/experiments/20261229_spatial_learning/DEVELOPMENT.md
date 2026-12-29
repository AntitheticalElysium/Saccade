# What the measurement can teach on its own

[Original comparison](POSITIVE.md) · [Signal definition](LEARNING.md) · [Follow-up rule](METRIC.md). No trained neural context is available to these small fits. No fit here initializes any weight of the continuation. The 24 test walks in shard 20 belong to a separate development part of TRAIN. AP1.6 itself could have experienced these maps. The local fit learned on 240 other walks, each shown with three motion instruments. Its inputs and teacher came from recorded steps, observed RGB and range. A camera walk has only one body trajectory. The three variations of movement error do not count as independent walks.

## Do the observations contain a useful disagreement?

Each fit started from scratch and saw 1,800 updates of six walks by 64 frames. Equal temporal weights. The quantities below are position errors in meters between the camera now and earlier observations more than 64 steps back. The two instruments have synthetic noise calibrated to the approximate size of the previous studies' perturbations, with new draws. At each time the question averages over eligible dates. The table pools those time–date pairs and then weights walks equally.

| Fit | Milder drift | Severe drift | Accurate |
|---|---:|---:|---:|
| Use the reported path | 0.579 | 1.682 | 0 |
| Comparisons hidden during training, movement and proposed dates available | 0.578 | 1.681 | 0.006 |
| With the comparisons, including an independently noisy motion teacher | 0.369 | 1.399 | 0.062 |
| With the comparisons, with recorded relative movement as teacher | 0.376 | 1.437 | 0.021 |
| Same last fit, replace old visual comparisons with another world's | 0.621 | 1.717 | 0.034 |

The measured-motion fit gained 20.3 [16.2, 24.8] cm and 24.6 [19.6, 30.0] cm on impaired walks. It helped all 24 walks at each severity. On clean walks it cost 2.1 [2.0, 2.2] cm. These are whole-walk bootstrap intervals. The corruption level is never supplied. The swapped test changes the 84 comparison channels and preserves the local single-step observations. The control trained without comparisons also withholds the current-view alignment residual, so these two comparisons answer different questions.

**The movement label need not be perfect.** Even with a second degraded instrument as teacher the ability to correct drift was clear on this simulator. The 6.2 cm clean error and impaired calibration are a reason to keep instrument accuracy explicit. This check simulated two independent errors. Copying one faulty instrument to both sides of the loss instead gives a trivial zero adjustment. None of the three gives a result for silent, uncalibrated monocular video. [Training](positive29.py) · [All inputs](pressure_all_1381.json) · [Without sight](pressure_body_1381.json) · [Second instrument](pressure_second_1381.json)

## A short-interval cost almost disappeared

It should be possible to reinterpret a long stretch of uncertain measurements without disturbing two adjacent views by nearly the same magnitude. Under the first fit, two estimates from five steps apart had 20% of the squared code separation of a typical distant pair. We compared three ways to weight the same 12 periods. For each period L and exponent p, the energy assigned to its sine and cosine pair is proportional to L^p. We either fixed p at 0 or 1, or let learning move it from 0. The scale of each date was constant in all versions.

| Recorded motion teaching, mean error in cm | Lag 5–16 mild | Lag 5–16 severe | Lag ≥65 mild | Lag ≥65 severe | Lag ≥65 accurate |
|---|---:|---:|---:|---:|---:|
| Uncorrected path | 6.37 | 16.32 | 57.89 | 168.22 | 0 |
| Equal energy, seed 1381 | 9.90 | 22.90 | 37.60 | 143.66 | 2.12 |
| Energy proportional to period, 1381 | 6.41 | 16.40 | 33.87 | 132.47 | 1.00 |
| Learned, 1381 | 6.36 | 16.21 | 33.52 | 133.28 | 1.28 |
| Equal energy, seed 2227 | 10.61 | 23.90 | 38.11 | 145.80 | 1.26 |
| Energy proportional to period, 2227 | 6.41 | 16.39 | 33.91 | 132.19 | 0.94 |
| Learned, 2227 | 6.37 | 16.28 | 33.63 | 131.83 | 0.88 |

**The learned exponents reached 1.022 and 0.993.** The theoretical argument is in [the fixed decision](METRIC.md). A coefficient near one is consistent with a smooth prior on a trajectory perturbed by accumulating errors. It does not identify a biological circuit or prove the simulated noise is Brownian. The change affects the update and the read together. The improvement on older relations while removing much of the damage to short ones replicated at a second initialization. The error at short intervals remains very close to simple integration. Treat that as protection, not a new source of precise local odometry.

The fixed prior met the short-interval, long-interval and clean requirements. The learned exponent did not save another centimeter on average. I used the fixed version for the world tests. **Uncertainty remains imperfect.** The nominal 95% region for the new fixed fit contained 82.2% and 89.5% of long mild-drift answers in the two runs and 92.7% and 92.8% for severe drift. The first fit's short-lag coverage was only 59.3% and 62.1%. This is dispersion of the relative camera error, not the probability of recognizing a particular surface.

[Code](metric29.py) · [Change to the raw geometry](phase_shape.json) · [First fixed](phase_period_1381.json) · [First learned](phase_slope_1381.json) · [Second equal](phase_equal_2227.json) · [Second fixed](phase_period_2227.json) · [Second learned](phase_slope_2227.json)

## Giving the direct neural hypothesis the same chance

The direct read predicts its spatial coefficients from the post-observation belief, expressed in the current observer's axes and centered on that observation's date. There is an analytic rotation of those coefficients into the reporting frame. Without it, this arm alone would need to know the absolute phase of twelve arbitrary clocks. The compact update writes against a difference and already has that symmetry. In all cases the code stores the output in one fixed basis, so the historical judge can read the answer with no knowledge of the frequency weighting. Verified against the local-phase formula and stepped replay. [Implementation](frame29.py) · [Check](frame_check.json)

These are the measurement controls. The denoiser did not train these estimates. The decisive question remains whether the world can benefit from an online correction, learn it, and make use of the general recurrent state.
