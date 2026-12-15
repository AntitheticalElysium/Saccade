# P1-F1.5 independent pre-launch audit

Review only. No training launch, no edits to Claude's source, no competing GPU job.
Generation-regression/repair work stays on hold.

1. Inspect the per-layer spatial cache, temporal slicing, sigma/preconditioning and frame ownership against the
   exact uncached source at a4f2c2a2. Check saved GPU evidence and its source pins.
2. CPU, nonzero weights and full denoiser dimensions: compare actual complete cached and uncached cascades, their
   gradients (including memory and physical conditioning), and successive frame commits/reset. Empty and saturated
   history caches; varied legal fixations, common draws. No semantic-quality inference from these checks.
3. Run the complete CPU suite. Inspect the new random-stream launcher's config, identity, environment and resume
   checks. Test its wiring with a CPU stub rather than secretly launch training.
4. Inspect Claude's actual GPU preflight outputs when available, including both chunk sizes and diagnostics/monitor
   memory. A successful process exit is not a substitute for reading the comparison fields.
5. Require a fixed endpoint/reading plan before launch; cascade evaluation may be implemented during training,
   but endpoints should not be selected after observing the run. Keep old historical comparisons descriptive.
