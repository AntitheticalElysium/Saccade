# F6 gradient and scroll audit

Frozen F6 checkpoints 2 and 10. No world weights updated. The gradient check samples
the next saved chunk on all 16 streams, with stored recurrent carry, prior fixation draws,
and the actual phase's 64 or 256 steps. It differentiates full-loss-denominator token
subsets through belief parameters. These are pre-Adam, pre-clipping gradients and the next
chunk at each snapshot, not historical updates. No model input uses position or body labels.

| Reading | Checkpoint 2 | Checkpoint 10 |
|---|---:|---:|
| Moved-map gradient norm / complete token gradient norm, median across streams | .400 | .584 |
| Food/drink/energy change cells, same ratio | .00331 | .00399 |
| Asleep energy-rise cells, same ratio | .0000885 | .0004032 |
| Number of asleep energy rises across streams | 10 | 50 |

Ratios of vector norms do not partition the update. At checkpoint 10 the moved-map
gradient's median cosine to the complete token gradient is .495. The changed-digit
gradient has median cosine .047. These measurements extend the all-DEV scalar loss
breakdown rather than assuming scalar loss shares are gradient shares.

The alignment diagnostic uses seed 8146 to choose 128 distinct DEV episodes
(39,918 transitions). On 14,629 awake moved transitions there are 804,074 overlapping
map cells. With the actual observed displacement used only for evaluation and exactly
the same destination cells scored for each prediction:

| Source prediction | MSE per overlapping cell |
|---|---:|
| Copy same location | .254350 |
| F6's token forecast | .246166 |
| Copy aligned location using simulator displacement | .133803 |

Oracle transport reduces F6's overlap error 45.6%. This confirms a sizable alignment
component. It leaves a sizable residual and says nothing about the prediction of
entering borders. The overlap accounts for 86.7% of the unaligned moved-map error in
this sample. Neither a learned alignment head nor a timer improvement was tested.

Original saved gradients after HarmonyDream scaling (medians over eight streams):

| Model | Checkpoint | Reward forecast | Visual forecast | Reward/visual norm ratio |
|---|---:|---:|---:|---:|
| F5 | 2 | 2.778 | .310 | 8.95 |
| F5 | 10 | 5.612 | .735 | 7.63 |
| F6 | 2 | 3.906 | .0617 | 63.31 |
| F6 | 10 | 4.539 | .0622 | 72.94 |

Both forecast terms share the G4 multiplier. Near the end of F6, the last 40 logged
updates' median raw visual forecast and reward forecast losses are .09773 and .06035.
The visual loss is larger numerically while its shared-parameter gradient is smaller.
Using the stationary HarmonyDream formula on each separately for illustration would
give visual/reward weight ratios 1.15 (F5) and .76 (F6). This is a scalar calculation,
not a retraining prediction.

Removing every moved-map entry from the saved F6 DEV scalar loss at checkpoint 10
would change the food/drink/energy change share from .9435% to 3.129%. This is an
arithmetic bound for removing that stratum with all other errors fixed, not a
prediction that alignment will deliver this improvement or teach a clock.

Run from repo root with `PYTHONPATH="$PWD" MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu
OMP_NUM_THREADS=2 .venv/bin/python artifacts/experiments/20261114_f6_balance_audit/check.py`.
