# Frozen eye replay with its own observation history

Use the existing 3,000-update Craftax checkpoint and the two
already-fitted joint scorers. Keep those weights, temperatures,
the 20% sampling floor and all body actions fixed. No fine-tune.
When a policy picks a crop, its actual sharp pixels update that
policy's own Mamba carry and the denoiser's streaming context.
Every policy gets the same past before the fork, with shared
random draws across policies. The next real coarse image is
available only to the visual scoring fork, not to the previous
look. The two forecast probes at each scored step have independent
uniform windows and fresh, shared denoising noise.

- Choose fixed comparators on 24 additional TRAIN episodes
  disjoint from the scorer's training and validation episodes.
  Replay the five fixed windows in the shortlist (the first two
  windows in the previous reward and visual rankings, plus the
  bottom-left look), with the same exploration floor and carry as
  the candidate. Choose a fixed window independently for each of
  visual and reward loss on this calibration replay. Retain the
  original center and the frozen previous chooser as comparators.
- Natural reading on 64 fresh DEV episodes, excluding the previous
  scorer DEV panel. Run 128 consecutive own-look steps, starting
  at an independently sampled time in the first 256 frames, after
  a common randomized history from episode start.
- Event reading on 64 different DEV episodes selected for a
  negative reward. Replay 40 consecutive steps with the anchor
  between steps 16 and 31. Score the known negative anchor and
  the rest separately. Event selection enters evaluation only.
- Compare both scorers, the chooser, uniform and selected fixed
  alternatives. On the natural tape replay an adversarial control:
  permute the first joint scorer's per-step policies within each
  episode and illumination band. Rebuild the carry using the
  control's own looks. This preserves window frequencies and
  confidence within each group and mismatches the scene.
- Primary visual reading is the full native glimpse sampler given
  the actual next periphery/lighting, with the same target crop in
  every arm. Score every eighth step and additionally at event
  anchors. A next-map first-shortcut estimate from pure noise is a
  secondary reading without the actual next view. Score
  next-reward NLL and negative-reward Brier every step.
- Entity labels are evaluation only. Measure ordinal coverage
  after burn-in, time since the last acquisition, same-slot
  follow-through using realized past looks, and next-window
  reacquisition against a common previous chooser look. End
  matching at despawn, invisibility or a greater-than-one-cell
  jump. Report day and night and separately test the second half
  of the natural clip for late drift or collapse.

A conservative positive result for a fine-tune would require
replicated visual gains versus both old chooser and the
closed-replay selected visual fixed look on regular scenes,
stable signs across the two independent probe draws, and no
consistent reward penalty. Following should exceed the
scene-shuffled policy if it is claimed as a learned capability.
The event bank and first-call map score are diagnostics.
Use paired episode intervals and report all endpoints even if
the action changes from the original working hypothesis.

No production, Pac-Man or fine-tuning jobs are launched or
modified. Only one replay service at a time on an idle GPU.

Adversarial spatial check after the natural reading: replay the
same sampled gaze traces and score fresh next crops drawn from a
disjoint 3x3 tiling of the screen. Each cell then has the same
chance of being tested. Uniform sampling of all 49 legal windows
otherwise oversamples central cells. Also report the original
draws whose crop lies completely outside the fixed center.

Also phase-shift the first head's sampled looks within each
contiguous illumination run. Move its probability trace with the
looks and replay the shifted sequence as its own history. This
keeps the actual gaze counts and almost all adjacent gaze pairs,
while mismatching the visual scene. Frame shuffling alone can
penalize a policy simply by breaking dwell or pursuit sequences.
