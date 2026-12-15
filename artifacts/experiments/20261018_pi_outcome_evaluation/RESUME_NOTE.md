# Durable resumption, 2026-10-18

After a new user “Continue”, exec session24623 was no longer present. At18:40 Sydney, host `ps`/`pgrep` and `nvidia-smi` showed no evaluation/training process; the GPU was idle except graphics. `evaluate.log` last reported PI1 root130,16:40:21 Sydney, without a Python exception. The cause of termination is unconfirmed.

Before resuming, all34 hashes in `evaluation_pi_s1_progress.pt` matched current sources, checkpoints, input caches and readers. Saved outputs for all130 roots were finite. The evaluator's root-index RNG tape is stateless; saved root130 therefore does not require carrying a live generator state. D's completed result and PI1's130 completed roots are reused. No experimental source, cap, criterion or data split changed.

The same evaluator now runs in transient user unit `codex-pi-outcome-eval-20261018.service`, invocation `e350dd34e3d04f689ac78bc38e114704`, with the same four-thread environment, working directory and appended log. No timer, recurring automation or training was created. The unit is collected after completion. A first launcher call used an unsupported option and exited before starting a service; it was corrected to `--setenv`.

The original extractor's failed scalar-hash finalizer and fitting-import failure remain described in EXECUTION.md. `reader_checks_final.json` repeats only the cheap synthetic checks against the final fitter source; the historical `reader_checks.json` is retained with its earlier source identity.
