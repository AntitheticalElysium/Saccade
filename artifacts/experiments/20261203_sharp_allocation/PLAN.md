# Does choosing a sharp location matter beyond sharpness credit?

Frozen 3,000-update Craftax past-glimpse-route checkpoint. Intervene
at a single look. The physical frame, true earlier history, actual
action and outcome, a common next-frame prediction target, both G1
noise draws and later reward targets are held fixed. The sampled
next coarse input is pure noise. The next real frame is never shown
to the predictor. Use the native reward forecasts at horizons 1
and 3 as an independent task-conditioned readout.

Two selectors, scored separately:
- Argmax of the continued chooser, 720 fixed-time probes from the
  48 original DEV episodes. This selector sees only available
  pre-look evidence. Add a diagnostic night-threat look from that
  same frame on regular probes where a hostile is in a map window.
- A same-episode single intentional look covering a nearby threat
  on an independent night bank enriched for impending harm.
  The oracle chooses using simulator labels for hostile cells in
  the current view, never from next prediction errors. Report the whole bank and the realized
  negative-reward subset. The bank isn't a population estimate.

Compare each chosen window to two uniformly sampled disjoint legal
windows, independently selected before observing results. Both
locations get matched real, blurred, and zero-glimpse interventions.
The zero variant is a diagnostic of location/mask effects and is
out of distribution. Primary sharp-v-sharp comparison is fully
natural. Score MSE over common next-map targets. Score the same
currently hostile cells in the chosen regular crop, and the same
nine chosen cells in the enriched control, in every branch. Keep
reward targets the same across all windows. For the archived route
contrast also vary the past-glimpse write with the selected sharp
belief held fixed. This measures that path separately from the
total combined response.

Decompose the sharp location gain as:
  sharp-location gain = blurred-location gain
      + (sharp-over-blur gain at the chosen window
         minus sharp-over-blur gain at the random windows).

A positive location gain alone cannot identify new fine
information. Changing the looked-at cells can change how the model
represents even the same coarse image. Paired intervals resample
episodes. No model or gaze training. One GPU process with caps.
Leave the live Pac-Man service undisturbed.

Follow-up after the enriched reward gain: enumerate the cheap reward
head over all sharp windows on the exact same histories. Compare the
threat look with a fixed window chosen in five episode-disjoint folds
and with the other folds' average threat gaze distribution. Use the
balanced bank to choose the fixed window, then score both strata.
This checks whether the location gain beats reasonable static biases
once overlap is allowed. It needs neither denoising nor training.
