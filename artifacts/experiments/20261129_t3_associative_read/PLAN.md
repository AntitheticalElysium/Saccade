# Reuse Saccade's learned place correspondence in the frozen T3 read

The previous read test used geometry to choose a donor and move its cells.
Here the route receives only measured relative motion, the trained phase
transition and camera offsets, the episode clock, and the codes of past views.
No labelled target cell, geometric overlap, integer shift, novelty score or
historical observation value enters the route. Craftax's motion sense in this
replay is the recorded frame-to-frame displacement.

For each target cell, compare its learned phase address with past cell
addresses. Use the winner's view address to query the existing T3 bank and
return that winner's value slot to the target. Fit an abstention boundary
from an unlabelled two-component clustering of top similarities on TRAIN.
Only past written views can supply a bank read. Store pose metadata, with
duplicate poses collapsed for search. Do not read a buffer of saved images
or add denoiser passes per donor.

Predeclared reads on the original frozen DEV panel:

- Native T3.
- Associative read, using all successful past bank matches. This tests
  whether learned addressing alone suffices.
- The same matches and donor keys, returning the donor's same-index slot as
  a correspondence ablation.
- Let the native local window compete for each query using the same address
  affinity. If a recent observation wins, leave that cell to the native path.
  This route uses neither a coverage count nor a novelty label.

Measure unseen and exact archived cells, recent and new cells, full loss, and
pure noise. Look for an unseen-pose gain without an exact or full loss
regression. After selection, use recorded position labels only to audit
whether selected slots actually contained the requested cells. Report how
many donor poses a request uses. This evaluates recorded motion, the existing
frozen denoiser and the growing pose index. It does not price a bounded
deployment index or test inferred motion.
