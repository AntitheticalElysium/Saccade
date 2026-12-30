# Make the two hidden-site tests on both new worlds

The 7,200-update direct learner has now been judged on ordinary questions and did not show useful correction. The corresponding structured learner has finished its TRAIN checks. It is improving on reported displacement. To avoid assuming that good current localization resolves the old pair, repeat the [same original interventions](HIDDEN.md) in these two fully new worlds. No decisions are based on selected epochs. The combination of training conditions, instrument discrepancy and exposure here is different from the continuation on which these tests were first run.

1. Keep the [same two independent sets](repair_set.json) of original sensor-recovery questions and the original chronology under both models. Compare with holding and with continuing the bad instrument. Keep the strict tests.
2. In the structured model only, remove the [same chosen later geometric inputs](../20261229_spatial_learning/RECONSIDER.md) from the active coordinates. Recompute all subsequent geometric updates. Verify exact correspondence with the original evaluation and the second implementation.
3. In *both* models withhold the selected comparisons at the **neural input** only. Verify unchanged prefixes, original fields, null intervention and numerical parity with the prior intervention at its original input location. Keep the actual archive and other routes to these observations intact. Do not infer a failure of all recollection from a failure of this specific input.
4. Measure whether each learned coordinate update depends on the Mamba state and on Mamba's memory of earlier encounters. Use the already computed direct head, no-feedback, single-step, denied moment and exchanged controls. These are perturbations of learned systems, not substitutes for a refit without access. They answer whether an information route is needed at evaluation, not what would happen had it been absent at birth.

Keep the original joint requirements. Net improvement compared to holding has to repeat with useful evidence and on independent walks, including the ray reading. The other numerical outcomes remain descriptive. In particular, a loss of information when a densely trained estimator is denied inputs does not by itself imply that those inputs taught it to revise a relationship.

## Which later observations changed the answer in the newly trained world?

[Same-case proof](later_world_check.json) · [Implementation](later_world30.py). Withholding a comparison at the sensor projection reproduced the earlier neural interventions, 24 output arrays per checked model. The unaffected prefixes agreed exactly. In the explicit update, the original dense fields agreed exactly against the matching judged files. The weights were fixed throughout.

### Structured calculation

Average change in absolute error in the distance between the two missing objects, in cm, from **retaining** the late input relative to the indicated comparison. Negative favors retention. "Neural route" changes the measured input to Mamba only. "Active coordinates" changes the write to the 48 coefficients only, recomputing subsequent corrections from the resulting estimate. Across both interventions every older camera, observed image and real movement is fixed.

| Panel | Final vs hold | Active coordinates vs withholding | Neural route vs withholding |
|---|---:|---:|---:|
| [Severe DEV, 723](revised_development-youngjoint_dev_poor.json) | −3.60 [−6.49,−0.62] | −0.74 [−1.80,+0.24] | [+0.041 [−0.028,+0.149]](neural-development-youngjoint-dev_poor.json) |
| [Other severe, 711](revised_development-youngjoint_probe_poor.json) | −1.46 [−4.58,+1.99] | −0.16 [−0.60,+0.26] | [−0.009 [−0.027,+0.009]](neural-development-youngjoint-probe_poor.json) |
| [Mild, 803](revised_development-youngjoint_dev_good.json) | −0.08 [−1.40,+1.37] | −0.18 [−0.45,+0.11] | [−0.005 [−0.022,+0.012]](neural-development-youngjoint-dev_good.json) |

The neural route changed the **line vector** itself by 2.59, 1.67 and 1.56 mm respectively. None of these tests provides a reproducible improvement through the neural route. The cases were selected using physical overlap without considering the error the learner made. In the severe panels the ray-endpoint change against holding was −3.13 [−6.07,−0.10] and +0.12 [−3.27,+3.77] cm. The strict groups include some unfavorable changes. In particular, the second severe ray estimate deteriorated by 14.43 [1.74,26.93] cm on the 46 strictly isolated cases. We do not use that small group to select a model.

### Direct calculation

[DEV severe](neural-development-young-dev_poor.json) · [Other severe](neural-development-young-probe_poor.json) · [DEV mild](neural-development-young-dev_good.json). These changes are very small. Keeping the sensory comparisons in the general neural stream changed the inferred vector by 0.97, 0.95 and 1.16 **millimeters** on average. The resulting change in absolute center separation error, intact minus suppressed, was −0.16 [−0.34,−0.01], +0.12 [−0.06,+0.33] and −0.01 [−0.16,+0.16] mm. It changed sign between the two severe sets. Error against holding on those sets was +0.46 [−0.21,+1.09] and −0.04 [−0.79,+0.69] **centimeters**. The initial favorable contrast at a fraction of a millimeter does not establish a usable correction through the direct output.

### Suddenly accurate motion does not fix old positions by itself

[First panel, structured](repair_development-youngjoint-first.json) · [Second, structured](repair_development-youngjoint.json) · [First, direct](repair_development-young-first.json) · [Second, direct](repair_development-young.json). These are the two existing matched movement-switch panels from [HIDDEN](HIDDEN.md), with a common state at the switch, no pose reset, no warning, and motion made accurate *after* that step. The important reference for attributing change to the new sensor is **continuing the bad instrument on the very same walk**.

| Model and panel | Qualifying questions | Reduction in observer-relative error vs continued drift | Gain in hidden separation vs holding | Gain in hidden separation vs continued drift |
|---|---:|---:|---:|---:|
| Direct, first | 988 | 50.36 [34.91,64.69] cm | −1.67 [−4.20,+0.53] | −0.04 [−0.09,+0.01] |
| Direct, second | 1,283 | 57.07 [39.48,75.57] | +1.28 [−0.16,+2.47] | +0.02 [−0.01,+0.07] |
| Structured, first | 988 | 50.02 [34.50,64.00] | +9.33 [+5.41,+13.54] | +1.60 [−0.80,+3.91] |
| Structured, second | 1,283 | 54.11 [35.75,71.20] | +1.36 [−2.14,+5.24] | +2.16 [−2.95,+7.97] |

All values are cm, paired over whole walks. With the last available question on each of 130 distinct pairs, the first structured panel **did** show reduced separation error under both comparisons (7.08 and 2.49 cm) and the same direction on rays (4.01 and 2.15 cm), with all four intervals excluding zero. The 146-pair second panel had center gains of 1.00 [−1.47,+3.63] and 2.86 [−1.71,+7.78] cm. Its two ray intervals also spanned zero. The full experiment supports improved localization. A small retrospective change is plausible. The magnitude is uncertain and it does not clear the repeatability test.
