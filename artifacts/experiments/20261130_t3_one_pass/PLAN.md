# Train T3 writes in the scored shortcut pass

Start with the existing eight banks, learned weight, and rollout
context writer. For training, use the ordinary shortcut inputs to
produce each bank's writes. Multiply the existing scalar weight by
the physical signal ramp used in the frozen replay. Keep the target,
denoising weights, bootstrap draws and eligibility unchanged. Detach
the source hidden state at the value projection, as in native T3.
Read the earlier writes before continuing down the same layer.

Checkpoint each denoiser block. Store the detached-input bank
adjoint's tensors independently of the block checkpoint and reuse
the already-computed read in recomputation. Run
the detached teachers with the scored pass's cached reads. Verify
split-block output/gradient parity, one bank solve per layer, causal
write admission, carried write multipliers and nonzero bank gradients.
Time both P1 shapes. Bound all GPU jobs and serialize them.

The first split-checkpoint version ran out of GPU memory in the
64-step backward pass. Full-block checkpointing avoids retaining
an extra full hidden tensor at each split.

The first parity probe rejected a small positional gradient difference
without printing its magnitude. Measure relative L2 over the complete
gradient and over each bank tensor, with the autocast cast cache off in
both arms. The largest per-tensor percentage came from gradients near
zero, so also compare both graphs in FP32 and require the original
2e-6 absolute / 1e-3 relative elementwise parity there. Require the
0.8% relative L2 across the full BF16 gradient and report individual
bank deltas. Keep exact loss, carry and causal prefix equality and
all 96 bank gradients as separate checks.

After smoke, adapt the native update-3,000 checkpoint for 160 short
updates. Continue P1.5's backbone optimizer and initialize fresh
moments for the memory group, as the saved T3 checkpoint has weights
only. Compare with the frozen starting writer on the same DEV
requests and draws, with empty controls. Test noisy writes at the
training law and high-signal writes at the existing deployment law.
Score exact and shifted archives and full loss on both input laws.
An improvement in the ramp replay with a retained deployment gain
supports the method. The short adaptation is not a P1-from-scratch
claim. Training and evaluation are teacher forced.
