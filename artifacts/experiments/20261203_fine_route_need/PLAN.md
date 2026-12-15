# When does the denoiser use an informative past glimpse?

Use one CPU-only analysis of the frozen 3,000-update past-glimpse route.
The ordinary held-out panel and the already-run route mask toggle give
the background. Separate native uptake, availability of predictive fine
evidence and competition from existing coarse evidence.

1. Refit the existing local next-coarse reader and its coarse-only
   control on the original TRAIN episodes. Use the route checkpoint's
   source crops, coarse sequence and actual next coarse target. Reuse
   the saved P1.5 blurred belief in this diagnostic reader's inputs.
   Train two independent fine readers. Choose checkpoints on VAL.
   Measure both equally on the routine DEV looks. Declare a witness
   cell when both see lower future error from fine than blur and each
   improves over the coarse reader. For each of the 48 DEV episodes
   take the two strongest witness cells at distinct times. Add one
   uniform-control site per episode where the readers do not agree on
   a fine benefit. The ranking uses the true future and never reads
   native denoiser errors. It conditions the audit on available evidence,
   and is not an estimate of its prevalence or a deployable selector.
2. Replay the native denoiser on those sites with the fine or blurred
   crop only in the last temporal cache slot. Keep the pre-crop history,
   actual action, record and common post-action blurred belief fixed.
   Forecast the common actual next latent twice from fresh identical
   pure-noise inputs. Score the witness cell, its fixed nine-cell crop
   and the rest of the map. Measure the signed change in error and the
   movement of predicted latents to distinguish useful from causal use.
3. Probe the same temporal read in both optics arms. Compare native
   routing against 4x and 16x attention odds on that source glimpse
   alone. Separate competition by masking the nine crop positions in
   the historical physical key slots only, with and without the 16x
   bias. Other physical evidence, including belief and the record,
   remains. Check whether this removal actually worsens the blurred
   forecast. Selectively boosting or removing attention is an
   intervention, not a version of the proposed architecture.
4. Record the local attention mass on this crop for each temporal
   layer under both optics and the changed mass after boosting.
   Match the instrumented native prediction against unmodified native
   forward. Also perturb a spatially shuffled sharp crop at identical
   absolute positions under native and 16x attention as a directional
   control. If a stronger read increases sensitivity only, do not call
   that a trust repair. Look for reduction of absolute sharp error,
   more than the change in blurred error. Report episode-bootstrap
   intervals and distinguish the finite CPU-reference study from
   production generation or joint training.

Keep the live GPU jobs untouched. Restrict CPU threads and save in
this experiment directory. Only the witness readers are fitted.

Separate check of the pre-existing glimpse generator: one held-out
stationary night threat per episode on the prior panel. Hold the real
next periphery, next lighting, crop location, belief and noise common.
Compare the full glimpse sampler with the previous crop sharp or
blurred. The new physical-attention route is disabled so this isolates
the glimpse stream's original attention to earlier crops. Measure
next fine-latent and decoded pixel error at the same target cell.
Showing the next coarse view makes it a conditional test.

Check redundancy with older sharp looks separately on both witness
cells of every even-numbered episode. Blur the entire earlier gaze
history for both branches, including what the shared belief sees.
The selected latest crop is sharp or blurred only in the temporal
route. Keep the periphery and coarse record intact. Match the exact
same sites and noise in the original history comparison.
