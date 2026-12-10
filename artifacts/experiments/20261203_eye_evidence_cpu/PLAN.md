# Does an acquired crop reduce the next look's drive?

Use the eye readout's 48 held-out episodes, the first 256 frames, the
P1.5 start and eye update 3,000. Run without CUDA. Reuse the project's
CPU Mamba-3 reference. The comparison is paired within each CPU model.
The reference approximates the CUDA kernel's rounding.

At t = 16, 24, ..., 248, fork the same incoming belief and give it
either the real crop or the periphery-acuity crop at the same location.
Give both forks the same actual periphery, lighting, record, outcome and
action at t. Force the bottom-left window, where the eye collapsed.
Also test a visible creature through a map window at every second probe.
These windows are evaluation interventions. The common observed history
uses an independent gaze schedule with the trained eye's 80% point
mass at bottom-left and a 20% uniform component. Replay the HUD test
with uniform histories as a sensitivity check if the conclusion depends
on this choice.

Measure corrected belief displacement at t and displacement before any
observation at t+1. Fit a shared, regularized reader of individual
HUD counter digits using both branches with episode-held-out folds.
Fit the reader to the visible values at t, so it tests retention even
when t+1 changes. Record pre-look digit accuracy and predictive NLL.
Use the unmodified denoiser to forecast t+1 from pure noise, supplying
the post-action belief of each branch, the same observed prefix, and
the known action. Hold all noise draws and the coarse context fixed.
Use a subset balanced by episode and counter change, retain category
and report targeted three HUD cells, all map cells, and the creature
window on its separate probes. Run the native four shortcut steps.

For the drive, at t+1 acquire both the real and the blurred crop from
each branch, on the same window. Measure drive after previous blur
minus drive after previous fine. Positive values mean the acquisition
reduced the later drive. Report unchanged versus changed counter
triples from t-1 to t and from t to t+1. For the primary unchanged
repeat also require the camera to stay put and all six HUD slots in the
window to be unchanged. Report exact crop repeats as a stricter check.
For creatures report stationary unchanged occupancy separately.

Use 95% episode-bootstrap intervals, paired within each checkpoint.
Improvements in the decoder or native forecast establish that crop
content survives or gets used respectively. If those improve and the
repeat drive is flat, the drive fails to price evidence already acquired.
If only the belief norm moves, inspect the readout sensitivity before
claiming that useful content survived. A failed forecast alone cannot
distinguish retention from use. No policy/model training is run here.
