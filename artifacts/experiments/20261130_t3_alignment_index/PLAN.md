# Spatial indexing for the learned T3 route

Compare the staged exact scorer with two geometric prefilters derived
from the existing learned code. Decode unwrapped phases with the
location transition's pseudoinverse. A view-centre tree ranges over
the learned camera footprint and rescores candidate views with the
existing phase kernel. A cell-address tree ranges over the learned
same-cell tolerance and compares candidate cells with the same
phase similarity. Both trees are cKDTrees with exact geometric range
queries. Pruning in decoded space is approximate relative to the
periodic learned phase score.

Keep written-frame eligibility, the local window, the trained writer,
bank, rendering read path, requests and noise fixed. Report full,
new-cell and archive quality, exact-pose and shifted separately.
Compare selected routes and the clock time of both search and bank
reads over all newly observed frames. A tree may see geometry for the
chunk when building its index, but it cannot return a future candidate
to any request. Score simulator correspondence only after routing.
