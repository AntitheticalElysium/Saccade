# Diagnose the hybrid's update-2,000 regression

Start with the saved matched rows. Separate the difference in frozen
empty-memory predictions from the difference in each trained model's
memory contribution. Break down full loss by the disjoint evaluation
groups and inspect the given-value controls.

Replay both realized checkpoints without optimizer updates:

- On trained T3, write with unit weights using its own frozen keys and
  projected values. Separately zero non-world memory slots. Combine
  those interventions as a check on their interaction. Keep values from
  the original clean-context path fixed and apply each read throughout
  the evaluation window. Include zero injection so the comparison with
  the hybrid's empty arm also removes T3's learned pose-only prior.
- On the hybrid, test half and twice the native read across the same
  window. At exact written poses, supply archived cells from the last
  observation at the same camera pose, for comparison with the existing
  latest-observation-per-cell oracle. Keep the same checkpoint, other
  slots, and noise. Measure actual residual amplitude by layer.
- On four predetermined hybrid chunks, rerun its actual projected
  values with the previously verified scheduled bank. Compare reads,
  carried weights, and covariance with the new differentiable forward
  path. Reuse the dense adjoint preflight as the gradient check.

These are matched inference interventions. They can bound individual
changes within the realized checkpoint. They cannot determine which
single training-time change produced different learned values or heads.
No tuning, retraining, or checkpoint mutation is needed.
