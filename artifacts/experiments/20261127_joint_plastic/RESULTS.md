# Natural-play joint continuation and matched histories

Both continuations completed 80 updates from the same P1.5 denoiser and trained plastic layer. The joint arm resumed the denoiser's AdamW moments at its final learning rate, 1e-5. The initial joint launch stopped before training because the gaze head was removed before matching the optimizer groups. Restoring the original parameter ordering resolved it. The denoiser moved by 0.046% in relative parameter norm. The encoder and belief were frozen.

The matched test uses 23 drink events across eight DEV episodes. Each slow history keeps its context, current digit, command and noise fixed when the fast state is swapped. The table shows the changed-rule slow history. Each probability is measured over eight draws per event.

| Arm | +2 with native-rule fast state | +2 with changed-rule fast state | +2 vs +1 logit-margin change |
|---|---:|---:|---:|
| Existing layer | 3.26% | 2.72% | +0.0014 |
| Frozen denoiser continuation | 3.26% | 2.72% | +0.0010 |
| Joint denoiser continuation | 2.72% | 2.72% | +0.0286 |

The joint arm's isolated logit-margin shift is [0.0129, 0.0445]. The episode-paired joint-minus-frozen interaction is +0.0276 [−0.0143, +0.0789]. Its hard-increment interaction amounts to one draw on this panel. Natural read-on HUD loss is 0.007997 frozen and 0.008043 joint. This small pilot shows no reliable improvement in changed-rule transfer from late joint continuation. Early attachment, longer training, and training sequences that reward delayed rule transfer remain separate tests.
