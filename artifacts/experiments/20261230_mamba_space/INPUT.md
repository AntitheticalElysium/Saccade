# What reaches the recurrent state before any mixing?

The trained position outputs of the direct restarts moved by similar amounts even with clean instruments. Their input adapters also grew substantially. Before the structured control completes and before the loss or entry-point comparisons, check the measurement **actually sent into Mamba**, distinct from the final forecast. Does the magnitude indicate a rich learned signal, a large near-constant or a narrow direction?

On 24 TRAIN-20 walks, compare each direct continuation, separately the Mamba-assisted recurrence, and the single-objective learners. Compute observation RMS, fraction of uncentered energy explained by a single mean vector, effective rank of the centered covariance and fraction in the leading direction. Measure the fraction of centered variance across different instrument versions of the *same* observations. Compute the same rank before the final input projection. A high rank or high sensitivity to a change in motion does not mean that the learner knows how to correct the error.

On the same prechosen 96 wall comparisons per motion condition as [the replay](PROPAGATION.md), report how much moving the comparison ±25 cm affects the input to Mamba **relative to the size of the delivered token**. Use across and along the observed surface. Report changes of direction separately from changes of scale, since Mamba uses a normalized input with a residual stream. Reference the whole signal and the centered signal. Check the zero-dose replay exactly. The ratio of interest is the typical perturbation response divided by the RMS magnitude of the new signal, not the whole percept or the body projection in the trained agent. This distinguishes failure of the input projection from loss much later in the computation.

Effective rank here is the exponential entropy of the normalized eigenvalues of the centered covariance. Follow the intervention on the real neural state and expressed positions before inferring a useful map. These descriptive measures cannot decide whether suppressing other gradients during training would help.

## Initial observation

[Measurement](input30.py). First pass before any learning-competition or input-position experiment. "Mean" and "first axis" refer to different quantities. The mean uses total squared magnitude. The first axis is the share of the remaining variation after subtracting that mean. Direction is the Euclidean distance between unit vectors sent into Mamba by the two across-surface perturbations in the mild panel, on a 0–2 scale. This is the measurement signal by itself.

| Model | Rank before projection | Rank after | RMS | Mean | First axis | Direction |
|---|---:|---:|---:|---:|---:|---:|
| [Short isolated, first start](input_dose_full_1381.json) | 14.19 | 8.65 | 0.38 | 7% | 31% | 0.717 |
| [Short isolated, second start](input_dose_full_2227.json) | 16.85 | 11.48 | 0.34 | 13% | 22% | 0.685 |
| [Earlier direct fit](input_study-direct.json) | 6.19 | 1.66 | 2.51 | 84% | 89% | 0.026 |
| [Inherited](input_restart-warm.json) | 1.59 | 1.06 | 15.83 | 77% | 99.1% | 0.0073 |
| [Fresh Mamba in mature world](input_restart-reset.json) | 2.00 | 1.05 | 38.85 | 90% | 99.2% | 0.0011 |
| [Doubled state](input_restart-large.json) | 1.91 | 1.07 | 21.87 | 83% | 98.8% | 0.0019 |
| [Entirely fresh world, 7,200 updates](input_development-young.json) | 8.60 | 2.77 | 5.66 | 51% | 66.6% | 0.122 |

The phenomenon is more pronounced in a new Mamba fitted under a mature decoder than in a fully new world. The projected vector in that short restart is large but mostly points the same way. It changes length more than direction with an incompatible wall. A scalar signal can still be useful, and the whole neural computation has many other inputs. This is a finding about the **added input alone**. The isolated and full learners differ in task load, input initialization, number of mixers reached, and other inputs, including interleaving of the commands.

### Follow-up before other integrations

Measure the same signal in the context of what the next mixer actually sees, using the full learned perception, recurrent state, record and real moment memory. Observe the residual before addition and the actual normalized mixer input. Measure the relative size and direction of this projection and whether omitting the measured signal only at that instant would change the direction of the residual. This is a local measurement on the native path, with no propagated changes. Take the same 24 TRAIN-20 walks, two thirds drifting and one third clean by the same rule as the gradient sample. The actual trained GPU forward is the reference. A numerical CPU diagnostic must reproduce its analytic injection and front vs fourth layer checks. Also trace steady-state gain and rank through already saved training ages. Nothing here trains an agent.

### Evolution

[Inherited](incoming_age_restart-warm.json) · [Reset](incoming_age_restart-reset.json) · [Doubled](incoming_age_restart-large.json) · [New world](incoming_age_development-young.json). On the same sensor tape, in the fresh belief within the mature world, input RMS grew from 0.56 at update 600 to 8.13 at update 1,200 and 38.85 at update 1,800. The leading direction accounted for 92.4%, 94.9% and 99.2% of centered variance respectively. On inherited weights the corresponding fractions were 54.5%, 94.0% and 99.1%. With an entirely new world they were 57.2%, 72.5%, 67.7% and 66.6% at updates 1,800, 3,600, 5,400 and 7,200. The fresh sensory world clearly changes how this input is used. The direct estimate still failed to correct movement. Neither the presence of a narrow signal nor a larger number of directions by itself accounts for performance.

### At the mixer itself

I checked the projection from the actual GPU pass directly at the affected mixer. On 24 TRAIN-20 walks the added signal plus the unmodified input exactly reproduced the percept token presented to the fourth mixer. Interleaved action tokens did not change at that point.

| Model | Median size of added signal / size of earlier residual | Median change after normalization / original magnitude of full normalized input |
|---|---:|---:|
| [Inherited](residual_restart-warm.json) | 0.43 | 0.43 |
| [Fresh Mamba, mature world](residual_restart-reset.json) | 0.55 | 0.53 |
| [Doubled](residual_restart-large.json) | 0.36 | 0.36 |
| [New world, direct](residual_development-young.json) | 0.35 | 0.33 |
| [New world, structured](residual_development-youngjoint.json) | 0.36 | 0.35 |

In the full structured world the measurement's RMS was 8.59, with 74.8% of centered variance on the first axis and effective rank 2.46 [before entry](input_development-youngjoint.json). The fully new worlds' input magnitudes relative to the stream are similar. The newly added vectors do not simply disappear on normalization. These are comparisons against omitting the entire added vector. They do not demonstrate that changing one directional feature meaningfully steers the network.
