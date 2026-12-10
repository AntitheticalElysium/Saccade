# Train a paired predictor before using its score for gaze

Start from P1.5 and keep the original environment, 3x3 acuity per
cell, checkpoint tokenizer and recurrent history. Train the existing
TSP prediction branch on a common future target with both histories.
The target is the next real frame. The predictor sees the next real
periphery and lighting in both arms, so the measured gain is beyond
the next periphery. This bounded first test uses an existing consumer
and cached matched beliefs. The Mamba CPU recurrence approximates
native CUDA rounding.

Every training case starts from a shared real history with uniform
fixations. At t, a sampled legal window supplies fine and blurred
variants under the same coarse observation, recorded action and
outcome. At t+1 the branches predict all 81 cells against identical
pixels. The target and score are independent of which crop was
acquired. Training uses regular natural frames and uniformly sampled
looks. It uses no simulator labels. Fit the native TSP input/hidden
projection, keep the existing shared RGB/noise head fixed, and use
the native log score. The diagnostic direct arm adds only a linear
read of the raw same-screen fine/blur tokens in their observed cells.
It has the same native TSP training and exposure. This extra read is
an input-availability control and isn't part of the architecture.

Use 96 TRAIN episodes and 16 disjoint TRAIN validation episodes,
192 frames, every four steps from 16. Draw a distinct sample of 48
DEV episodes using the existing eye panel and use 256 frames with
one probe every eight steps. DEV arms are uniform, fixed bottom-left,
and a window with visible creature coverage when available. The last
condition only selects from frame t via simulator labels and is
diagnostic. Report training update 0, 100, 300, 600; choose weights
separately for the native and direct arms from validation NLL only.
Use the same shuffled rows and bounded AdamW schedule for both arms.

Before training the eye, require the native predictor to improve
common-target NLL on held-out natural uniform exposure and on night
creatures that were in the selected crop and remain in place at
t+1. The paired episode-bootstrap 95% lower bounds must both exceed
zero, with at least 60 qualified night probe rows. Report unchanged
HUD repeats to check whether the new reward still favours the old
winner. Direct gain with native failure localizes an uptake gap in
this frozen representation/readout setting, with further adaptation
of the recurrent assembler left open.

Only if the native score qualifies, train the existing look token
on sampled gains using the fixed coverage tape, with the predictor
detached. Compare held-out expected score against the best fixed
window chosen on a separate validation set. Keep the existing GPU
queue undisturbed. Collect and train the diagnostic in bounded CPU
batches.

Optimizer fallback, specified before the DEV result. If the direct
log-score fit fails to beat the frozen checkpoint's held-out TRAIN
validation NLL, retry both arms with Saccade's native faithful
mean-prediction loss (RGB MSE, frozen likelihood scale), choosing the
checkpoint by the same validation NLL. The first checkpoint at
100 updates showed a large validation NLL increase. This fallback
checks whether the optimizer and fixed scale blocked adaptation.
DEV comparisons retain the original promotion gate.
