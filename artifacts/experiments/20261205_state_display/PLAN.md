# State-based display smoke and qualification

Use the existing AP1-P v2 player tracker, fit an optional state head to frozen periphery tokens, and test on disjoint games. The display uses abstract markers and two coarse learned fields in the observation coordinates. Training may use archived image-derived labels and metadata. Runtime gets the current committed tokens and sampled outcomes. The runtime UI does not call the source simulator, copy its layout or artwork, modify the world, or infer events from keys.

Fit threat classes and positions, phase, lives and the two display fields on CPU. Fit display thresholds on separate TRAIN games, check coverage and accuracy against held-out factual labels, and inspect saved native v2 dreams. Validate the compositor with exact fixtures, including unknown states, overlap, score accumulation and frame boundaries. Check that fixed commands with and without rendering leave the world trajectory identical. Test a genuine short CPU rollout if the existing Mamba reference backend runs. Keep existing training untouched and treat unvalidated future checkpoints as a reader-refit requirement.

## Position follow-up

The first heatmap reader misses many visible threats and produces false detections. Compare it with a single categorical position or absence per identifiable threat and a continuous subcell offset. Use the same input frames, fit/calibration episodes and held-out panel. Match both versions with an 8-pixel tolerance on the exact annotated location. Leave the multi-instance vulnerable mode head in place. Calibrate the existing player tracker on TRAIN, testing the visible-player hit and absent-player false-positive rates on DEV.

## Presence and field follow-ups

The first rendered scene showed little variation in structure. The factual wall pixels are predominantly dark blue rather than full blue. Refit the existing structure layer to the proper coarse density, and compare mean absolute error against those corrected labels on the same dev selections. Preserve the independent resource layer.

Fit separate player and vulnerable-mode presence reads using the already saved label arrays. Fit thresholds on reserved TRAIN episodes, allowing up to 0.5 points of factual presence recall loss. Measure false appearance and recall over all DEV frames. Ship each presence check if DEV false appearance falls and factual presence recall stays within one point. DEV is used for selection. FINAL is untouched.

After inspecting presence counts, also require a reduction in total factual presence errors. This keeps the player tracker without the extra presence check because the latter removes many more true appearances than false ones.
