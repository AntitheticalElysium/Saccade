# Six matched continuations of the real world model

[Training decision](LOCK.md) · [Tests fixed before DEV](JUDGE.md) · [Forward pass](FORWARD.md) · [Exposure audit](audit_all.json) · [All paired estimates](factorial_study.json) · [Scoring code](factor29.py)

**The compact update learns to place evidence. The unmodified general Mamba output with a direct projection did not. None of these six continuations passes the protection criteria.** The difference between having a useful computation and improving on the original model is material here.

## What changed

Each continuation saw the same 240 recorded training walks, each with accurate, mild and severely degraded odometry. Every fit used the first 960 observations of those recordings, organized into 120 groups, 15 updates per group. These are 691,200 frame exposures per fit, including the repeated walks. Fresh spatial weights. The final trained AP1.6 and its optimizer supply the starting parameters. In each fit the world continues its ordinary losses through Mamba. The encoder, main visual decoder, original output heads, eye, shared keys and loss scales are held fixed. The motor plays no role in this study.

In the first four rows after the parent, the two changes in learning are independently switched on or off. All four have an active structured state and access to the same sensory observations. In the blocked case both the predicted correction (zero) and the uncertainty per step (initial constant) remain fixed. It can still learn to incorporate the measurements in the neural core and can suppress contributions that depend on long or very precise projections. Simply continuing training with that initial discount is a strong control.

The last two rows use both sources of credit. The *local* version omits the learned input from Mamba to the structured update and uncertainty estimate, and leaves the rest of the world intact. The *direct* version asks Mamba for the 48 numbers of the correction via a linear head instead of keeping them between steps. It uses the same time basis expressed from the present observation and the same orientation convention. See [the development controls](DEVELOPMENT.md).

### Scores before the incoming picture

Four draws in each of 96 DEV mazes under each sensor, recording a common gaze sequence. Error in the predicted coarse latent at 6,928 long-absent visual patches, multiplied by 1,000. Lower is better. The 768 frames are selected for returns, not uniform. No estimate in this table uses the observation it forecasts. The table compares whole histories, including their own temporal caches and prior memories.

| World | Severe drift | Mild drift | Accurate |
|---|---:|---:|---:|
| Unmodified AP1.6 | 164.97 | 84.68 | **14.33** |
| Both spatial teaching paths blocked | 57.44 | 43.76 | 35.58 |
| Image gradient only | 57.08 | 48.49 | 42.48 |
| Movement lesson only | 56.41 | 38.89 | 19.96 |
| Both, with Mamba | 55.44 | 39.85 | 19.15 |
| Both, local update | 55.06 | 38.83 | 17.52 |
| Both, direct projection | 55.91 | 46.79 | 42.13 |

A distinct physical test fixes the same earlier ray and its intended later patch. Of 11,349 candidate returns, 9,944 had an earlier source satisfying the original judge. The replay with the reference trajectory puts 9,939 in the correct patch. Percent placed correctly, higher is better.

| World | Severe drift | Mild drift | Accurate |
|---|---:|---:|---:|
| Unmodified or spatial teaching blocked | 17.99 | 44.86 | 99.95 |
| Image gradient only | 20.48 | 47.64 | 73.20 |
| Movement lesson only | 21.51 | 52.89 | 96.79 |
| Both, with Mamba | 21.91 | 54.25 | 96.36 |
| Both, local update | 21.99 | 55.63 | 96.21 |
| Both, direct projection | 18.04 | 43.62 | 80.40 |

All intervals below resample **whole walks** in pairs, 16,000 draws. Primary is severe drift. The other instrument and checks matter for transfer and protection. These are single training starts. They do not measure uncertainty over the training procedure.

## Did the state do anything beyond learning to be cautious?

**Yes, when taught from relative movement.** Hold Mamba's entire real history, memories, timing, earlier denoiser notes and estimated dispersions fixed. At the final query only, apply the location change or use the original reported locations with the same dispersion. The projection still recomputes each patch's geometry. The combined state saved 2.97% [1.07,4.82] of long-return error on severe drift. It also saved 12.66% [10.33,15.02] compared with turning off the denoiser's spatial read at the question. The corresponding mild-drift savings were 8.86% [6.15,11.67] and 36.83% [32.83,40.85]. The placement gain against integrating movement was 3.92 [2.69,5.17] and 9.39 [7.92,10.86] points. The full fit thus clears the mechanism criteria.

**It would be a mistake to credit the full improvement to the location change.** Even the blocked fit with no spatial shift cut the severe error from 164.97 to 57.44. The combined fit's comparison with plain filing on its own history includes both a shift and an attenuation. The [separation of those effects](RISK.md) gives much of the improvement to attenuation. Which earlier ray was monitored matters too. [Same-cell check](SAME_CELLS.md) joins the two judges at 5,921 destinations. Improving one ray's location is not the only way for corrected retrieval to help.

## Which signal taught what?

- **Image credit without the movement lesson** raised placement by 2.49 [0.99,3.95] points under severe drift and 2.78 [0.50,4.80] under mild drift. It also lost 26.75 [25.07,28.42] points when movement was accurate. For long returns, moving addresses improved over the same fit's confidence-only interpretation by 0.58% [−0.56,1.56] and 1.15% [0.03,2.38]. The primary result is unresolved. Against the completely blocked fit it had 10.81% [7.36,14.46] **higher** return error at mild drift. Yet it improved the ordinary severe forecasts by 10.76% [7.65,14.15]. It learned useful responses, including when to reduce the read. These are not sufficient for dependable spatial learning.
- **Adding the movement lesson to that fit** reduced return error by 2.86% [0.94,4.75] on severe, 17.82% [13.88,21.82] on mild, and 54.91% [49.85,59.42] on accurate motion. Movement credit without image credit at the read was already capable of realignment. In that version moving the locations improved over weighting alone by 4.13% [1.83,6.42] and 12.54% [9.36,15.70] on the two impaired instruments.
- **Adding image credit when the movement lesson already exists** improved ordinary forecasts on the drifting instruments by 8.51% [5.87,11.19] and 6.01% [2.75,9.27]. On selected long returns the changes in error were −1.72% [−4.52,+1.17] and +2.47% [−1.74,+6.63]. On accurate motion there was a smaller improvement of 4.04% [1.12,6.92]. The ordinary objective matters, but the results do not establish an additional advantage on the difficult return cases.

The [ordinary gradient experiment](LOCAL.md) and the [gradient directions across learning](COHERENCE.md) are consistent with this. A useful derivative at the right answer is different from a good long-run learning objective. Tested supervision is from the reliable relative instrument behind an impaired reading. None of these fits is an experiment learning geometry entirely from video. [Using the same surface comparison as the target](SURFACES.md) failed.

## Can we assign this to Mamba?

The active update improves error at 256 steps from 1.326 to 1.115 m on severe drift and from 0.449 to 0.325 m on mild drift. The local version achieves 1.128 and 0.311 m. Direct expression gives 1.334 and 0.472 m. With reliable motion the direct expression introduced 14.9 cm of error at this delay. There is no large benefit for representing the complete error field on demand through the output of Mamba. The separate [representation test](INSIDE.md) asks what else can be decoded.

The Mamba-assisted update did beat its local counterpart on the ordinary and recently visible forecasts under drift, but not on the long returns. See [the contrast](PRESERVE.md). Withholding specifically the external moment memory input of Mamba while leaving its recent recurrence and the physical estimate intact changed long-return error by less than 0.1% on both impaired instruments. Resetting the mixers before every observation for the spatial side did not cost these outcomes either. With accurate movement, however, losing that neural history hurt the combined fit. Even then the separately trained local estimate gave lower forecast error. Support for the stronger recurrent interpretation requires all of the [original conditions](JUDGE.md).

## Does later experience revise the space between hidden objects?

In 9,397 eligible DEV questions, the mean separation error in the combined fit under severe drift was 90.73 cm from the original reports, 84.20 cm at the point both targets were gone, and 83.52 cm at the later question. The last change is −0.68 cm [−2.54,+1.19]. With only the last question per object pair and gap, 1,387 cases, it is −1.08 cm [−2.76,+0.62]. Mild drift gives +0.39 cm [−0.59,+1.41] for the full set. In the 676 mild cases where later comparison inputs contained neither object's pixels it got worse, +4.88 cm [1.21,9.41]. Even asking about the actual chosen ray endpoints instead of object centers did not clearly show a gain in the full severe set. Do not infer improved mutual placement from improved pointing. Follow-ups use [a change of sensor](AFTER.md) and [selective later evidence](RECONSIDER.md).

## Why the protection criteria failed

The combined fit gave 33.67% [25.23,43.88] higher clean-motion long-return error and 10.46% [6.23,16.28] higher ordinary error. The corresponding numbers for the local fit were 22.29% and 7.15%. Next-reward error rose in **all** continuations, even when neither new source of credit was used. The targeted investigation is in [PROTECT.md](PROTECT.md). See [full guard](guard_study-joint.json) and [local guard](guard_study-local.json).

For context, the previous separately fitted linked estimate, used just at the final question on unmodified AP1.6 histories, yielded 62.06 on severe, 37.98 on mild and 14.36 on clean. It uses multiple training stages and a separate calibration. The new world continues with the new interpretation throughout, including its past contexts. The same-history [crossed test](CROSS.md) distinguishes their location and reliability estimates. Neither comparison warrants claiming a general win over the prior system.
