# Pac-Man action and horizon audit

Measure key coverage, command persistence and held-out action information with direction inferred only from frames preceding the outcome. Use cached real positions, verify split ordering, and compare v1 at native two game updates and aggregated six with v2 at native six and aggregated twelve. Report how often aggregation collapses multiple distinct keys. Geometry and action phase use recorded inputs.

On the saved v2 checkpoints, compare the recorded key against removing or replacing it with matched real prefixes, target frame and diffusion noise. Localize the teacher-forced effect to the player's cells and separate actual direction changes from straight or stationary motion. Use the exact recorded a[t] for t to t+1. Replace the key in both Mamba and the denoiser, then isolate the direct denoiser route. Measurements are a precondition for explaining the longer held-key failure. No long Pac-Man retraining.
