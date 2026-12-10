# Predictive eye credit and exposure

Keep Craftax, the current 3x3 per-cell acuity and the saved models fixed.
Reuse the matched same-window fine/blur beliefs from the CPU eye
evidence test. Compare log scores for a real crop at t+1, which neither
branch has seen. Both forecasts receive the same real t+1 periphery and
lighting. Restrict native crop comparisons to stationary views so the
same window measures the same area. Report unchanged HUD slots and
night creature windows separately. This addresses conditional future
fine detail beyond the next periphery. The earlier four-step forecast
tested prediction before the next periphery was available.

Use the native TSP and pixel likelihood, two branch predictions per
row, with episode-bootstrap intervals. Also score the true creature
cells separately to expose dilution from the rest of the crop. Compare
this credit with the current repeat drive on the same rows. This is an
evaluation of the available readout and reward. It does not fit a policy.

From the existing natural DEV census measure the incidence of night
creatures and expected exposure under uniform gaze, the original chooser,
and the collapsed eye's observed fixed-window-plus-floor policy. Count
map-only creature windows and report how much remains if HUD overlaps
are included. These are estimates on the DEV tape under matched
counterfactual policies, not reconstructed TRAIN draw counts.
