# Matched PI history-training control

Registered 2026-10-19, before any world optimization for this study. User authorization: finish the two localization
diagnostics, then investigate memory and stochastic generation autonomously. The completed 31-observation frozen control
does not improve resource accessibility, despite extra counter-history evidence. Test whether *training* with older
history learns consequential memory, before replacing Mamba or adding a spatial memory module. This is not an application
of either published method named LongMamba.

## Question and separating contrasts

Continue each existing plain PI u3000 seed in two arms: **short15** and **long63**. Same initial checkpoint per seed, frozen
Raw encoder/cache, train episodes/rows, targets, outgoing actions, loss, noise, optimizer, effective batch and update count.
Only the recurrent backbone's available observed history differs. For long-trained weights also evaluate with history
reset to the latest 15 observations. A gain that survives this reset is not attributed to remembering the extra history.
PI_ENTER and actor training remain excluded. No original experiment file/checkpoint is overwritten.

The target is coherent, decision-useful imagination. A long-context teacher score alone is not success. Distinguish resource
clock memory, spatial retrieval, native consequence generation and self-fed performance.

## Data and objective

- Existing 19,789 Raw 64-frame TRAIN cache, manifest/ledger/source hashes checked. Reuse the outcome study's episode hash
  partition: fold<8 FIT for continuation, CAL unused, fold9 AUDIT for training-distribution diagnostics. The original
  checkpoints previously saw world TRAIN, including AUDIT; only DEV is world-held-out. No sealed evaluation sets.
- Uniform sampling of FIT 64-frame rows, including the ledger's terminal endings; no event/semantic-label resampling.
  Every arm predicts exactly the same **15 suffix transitions**, frames 48→49 through 62→63. Short sees frames 48..63;
  long sees 0..63. Early long frames provide context, not additional prediction targets. This is a new matched continuation
  recipe, not a claim of exact original D/PI sampler reproduction. Report its event/terminal exposure and target count.
- Preserve PI's original point D objective, inferred-swap prior CE, edit BCE and scroll CE. Compute belief with the selected
  history, then apply the existing afterstate/loss recipe to its identical final 16 frames. No semantic labels or readers
  enter optimization. Supervised diagnostic probes remain separate.
- Preserve the existing 16-row time table: the last 16 rows use native indices 0..15; older rows reuse index 0. No new
  parameters or carry equations. This aliasing is declared and can limit a negative result. Train with gradients through
  the complete observed prefix; do not silently detach a burn-in state or treat longer teacher context as H16 self-feeding.
- Fresh canonical phase AdamW per arm, retaining constructor-created no-decay flags: lr 1e-4, warmup 1,000 updates,
  weight decay .01, clip 1. BF16/IEEE training, TF32 disabled. Four microbatches of four, average their complete objectives
  and clip/step once: effective 16 rows /240 target transitions per optimizer step. Both arms use identical microbatches.
  This microbatch mean is explicit; it is not relabeled as the original global-B16 gate/scroll reduction.
- Seed pairs inherit PI s1/s2 and share row/noise streams within pair. Save full optimizer, CPU/CUDA/sampler RNG states
  every 25 updates and model snapshots at 0/500/1,500/3,000. Primary budget 3,000 (720,000 target transitions per arm),
  with staged diagnostics at 500/1,500. Stop for nonfinite computation or invalid mechanics. Do not select a winner, change
  hyperparameters, or expand to 36k/42k from DEV results. Report a negative at its actual budget.

## Checks before launch

1. Starting checkpoint/module identity; identical parameter and no-decay group names; zero world BN.
2. Short-history loss/statistics and parameter gradients match the original PI loss on the same B4 frames/noise; the
   history wrapper's native input is exact. Verify dummy future cannot affect an earlier belief.
3. An old-prefix gradient exists in the long arm; it is not cut by checkpointing/carry handling. This is a mechanism check,
   not evidence of learned useful memory.
4. One complete update fits available GPU memory. Interrupted/resumed versus uninterrupted two-update smoke: sampler/RNG
   states exact; max parameter difference ≤1e-6, the previously measured canonical numerical tolerance. Preserve failures.
5. Training source and input identities fixed before the real jobs; no other GPU run interrupted or killed.

## Evaluation

Reuse the opened 200-episode panel. Full 63-observation context is available for **145 roots with original t≥62**, selected
only by availability. Recover their 79 recorded frames (62 past + current +16 future) and exact states from existing
support-v2 episodes. Replay labels must reproduce every existing 32-frame overlap; sentinel renders must match stored
pixels exactly. Encode all arms with the same frozen Raw path. Compare overlap to old normalized FP16 tokens with max
absolute tolerance .002 (historical encoder-cache numerical bound), and retain the measured discrepancy. No new forks.

Use matched FP32/IEEE frozen evaluation for every checkpoint/arm, no BN updates, identical native chance tapes where
sampling is required. Re-evaluate u0 on this exact cohort; do not compare its aggregates to the earlier 200-root cohort.

- **Resource memory:** one-step drink/food decrement AUROC/AP and delta MSE, actual event counts, against exact current
  copy and fitted true-successor positive controls. Primary native output; a fixed anchored belief readout, fitted only
  on FIT, diagnoses learned information hidden by output generation. Phase-identifiable versus ambiguous history is an
  evaluation stratum, never a training label.
- **Spatial retrieval:** entering terrain already seen before the latest 15 observations, versus recent revisits and
  never-seen cells. Read at the correct *next-view* world position using exact replay for evaluation. Require unchanged
  last-seen/target terrain; exclude the player cell. Compare real-token ceiling, short, long and long-trained-reset15.
  Report camera accuracy and common-camera sensitivity separately. Labels are not fed to the model.
- **Recursion:** u0 and u3000 H1/H4/H8/H16 self-fed native rollouts, same actions and noise, mob occupancy/path scores,
  danger, resource/health increments and endpoint errors. Both readers, with reader-TEST/bright sensitivities where powered.
  A teacher benefit that vanishes in recursion is recorded as such.
- Pair 4,000 bootstrap draws by independent episode. No claim of action decision value from pooled event AUROC. No actor
  pilot is automatically unlocked by a proxy improvement.

Operational memory support requires a replicated drink-discrimination gain of at least .05 with interval above zero,
proper-error improvement, and loss of that benefit on the same long-trained weights after the history reset. Spatial
retrieval is a distinct requirement; clock success does not establish it. Smaller/mixed effects remain descriptive.
Stochastic innovation remains a separate support limitation of PI's permutation operator even if memory improves.
