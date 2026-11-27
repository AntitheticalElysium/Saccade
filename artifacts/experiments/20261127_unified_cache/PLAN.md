# Recent context from the shared observation store

The frozen DEV audit shows that the existing archive reader is worth preserving. Correct old values cut error 53.1% on cells outside the recent window when the archive shows the place. The question here is whether the same observations can also supply the recent temporal read, removing the need for a separate contextualized state write.

## First candidate

Start from the score-split world at update 2000. Keep the two temporal attention layers, their causal masks and time positions, the full recent percept payload, the spatial record and belief, and the existing map reader. Historical donors use a fixed four-frame nomination, excluding the four observations available directly to the recent path. The nomination procedure matches across comparisons and serves as test scaffolding.

Replace the earlier-frame keys and values at each temporal layer with projections of the stored percept, including HUD, lighting and glimpse. Use the denoiser's existing embeddings and temporal projections and a small residual adapter per layer. The current frame uses the native query and self keys. The observation is available as a key only for strictly later frames in the same episode. On self-fed rollouts, recent projection reads the same stored entry as archival access.

The pilot is a 120-update upper bound with an eight-minute hard training cap. Keep perception, belief, spatial record, location estimator and historical frame scoring fixed. Train the denoiser at `1e-5` and the new adapters at `1e-4` using the ordinary shortcut loss. This experiment tests a source replacement at the existing temporal depth. It does not merge the recent and historical attention operations.

## Readouts

1. Verify that changing the current or future stored payload leaves an earlier prediction invariant. Changing an eligible earlier payload must affect it. Check agreement between the chunked and streaming paths.
2. Compare initial replacement and trained replacement to the native checkpoint on matched DEV requests. Report previous-view cells, within-window and longer revisits, first sightings, HUD, glimpse and lighting. Separate the fully noisy target level. Bootstrap by episode.
3. Run the native one-step terrain panel and a short self-fed panel with matched commands, recorded motion and rendering noise. Use raw revisit and first-sighting accuracy. The recorded-motion control isolates history from localization errors.
4. Time the native context commit and the direct observation projection at the same shape. This measures the inference write operation, not total P1 cost.

If the candidate approaches the native checkpoint, a matched native continuation isolates the effect of extra adaptation. If the candidate leaves a material gap, retain the trained temporal path as a recent view of the shared store and investigate the missing history before combining query learning with this migration.
