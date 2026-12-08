# Direct addressing on the learned motion raster

Use the spatial-hash layout from ASH. A bucket stores an index into
the payload, here a T3 donor pose and its screen slot. On this small
bounded 2D replay, use a dense direct-address table and NumPy's
compiled scatter-min and gathers. Adaptively grow the raster from
observed extents. Use Saccade's declared motion-sensor resolution
and decode the learned camera offsets and location code. Keep the
eight RLS banks and the original value format. At each seen place
record the first donor, then use its time to enforce write eligibility.
Use the learned camera footprint as a lookup for recent coverage.
Historical views only supply bank keys and screen slots.

Compare with the staged phase scorer at the same checkpoint, noise,
and requests. Time building and updating the index, routing every
new frame, and gathering bank payloads. Compare exact and shifted
archives, new cells, full loss, and matched donor correspondence.
Quantization and first-donor selection change the matching contract.
Use recorded motion for this validation, without simulator labels in
the router. A sparse parallel hash map is the extension if the raster
is too large for a bounded local map.

First-donor addressing covered all 2,769 labelled archived cells,
with +5.15% denoising loss against the staged reader on that slice.
Test an address table that keeps the earliest eligible occurrence
per camera slot. On the sensor's translation lattice, the phase
score for two reports of the same bucket is a function of the two
camera slots only. Preorder those slots by that same score. Use a
stable compiled integer sort to find each cell's closest preceding
occurrence for the recent-context mask. Test on the same weights,
requests and noise. The candidate set is limited to addresses that
really match at this sensor resolution.

# Precompute the training route

With the location model frozen and motion recorded, the staged scorer
is a deterministic function of the episode and the requested time.
Compile it into a SciPy compressed sparse row table of donor times
and slots. Keep original phase keys at donor times. Index the route
by episode and time during training. Test that every reference
donor, source slot and destination survives, then time lookup on
the same 10,240 real frames. This benchmark measures resident plan
lookup and GPU packet staging. Plan construction is charged once.
An input or availability change invalidates the plan, including
learned pose updates and training that starts a cold bank mid-episode.
