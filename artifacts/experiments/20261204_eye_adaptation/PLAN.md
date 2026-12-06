# Can the world adapt to the learned eye's observations?

The user approved a short matched fine-tune after the frozen
own-history replay. Three Craftax arms start from the same
3,000-update past-glimpse-route checkpoint:

1. The first fitted joint scorer (seed 120501, the primary head
   in the previous audit) chooses each new frame's look. Its
   weights, normalization, temperature and 20% floor stay fixed.
   Its input features come from the evolving world.
2. The saved previous chooser, also fixed.
3. The independently calibrated fixed center (window 24), with
   the same 20% exploration floor.

The world adapts by the existing P1 losses. This isolates training
on observations acquired by different eyes. No new gaze loss, no
updates to either scorer, and no policy or motor training. The
existing gaze-forecast auxiliary target uses the *same frozen
chooser* in every arm. Its inputs are the current world's coarse
tokens, as in P1.5. Computing it does not change the chosen looks.

Match 128 updates per arm (131,072 emitted frames), 16 streams,
64 steps per chunk, two microbatches. Save at 64 and 128. Use the
same episode order, recorded actions, initialization, bootstrap
selection, world noise and gaze random numbers in all arms.
Continue the established 1e-5 backbone and 3e-6 encoder rates
with the standard parameter groups and AdamW. The common starting
model checkpoint has no optimizer/stream state. Reset both for
this run, identically across arms. Include the strictly-past
glimpse route and no new place memory.

The learned look is causal. Model features are produced with the
current glimpse absent, and the actual sharp crop at the chosen
window is then committed for subsequent frames. Reset the cache
and Mamba rows on episode boundaries. Carry actual chosen
fixations into next update's context. Before launch, exercise
the three arms, verify shared data/optimizer lineage, and
perturb the current fine slot in the look calculation to check
that the readout does not change.

## Decision after the short run

Evaluate the start and final checkpoints on the previously
declared 64 natural and 64 separate event episodes using actual
eye-dependent history. For each checkpoint run all three test
policies. Compare the natural conditional fine-pixel log score at
two independent uniformly cell-weighted future crops, reward
scores on all natural steps and negative events, and hostile
reacquisition from the same held-out opportunities. A fixed test
policy supplies identical realized views across worlds and
separates world adaptation from the immediate effect of the eye.
The matched native next-map forecast from noise is secondary.
Reproduce the current held-out fine gap at the shared start
before interpreting its change. Read a common visual monitor at
64 to locate training loss regressions.

Call this a positive result only if the learned-trained world
closes the natural fine gap against the center-trained control,
retains the tracking advantage, and maintains natural reward
forecasting. The effect on rare events is reported separately.
Mixed or imprecise evidence remains mixed. The fixed 128-update
run answers early adaptation. A longer continuation is outside
this short diagnostic. All work stays in this directory and runs
serially on an idle GPU.

Post-run forecast attribution. The visual readout is a likelihood,
whose prediction mean and dispersion can both change. Replay the
identical fixed-center look and probe schedule in the learned- and
center-trained worlds. Exchange the two decoded means and scales at
scoring only. Average each effect over both counterparts, so the two
contributions sum to the measured log-score difference. Also score the
decoded means by pixel MSE. This is an exploratory readout of the
observed day/night difference. It changes no world or eye weights.
