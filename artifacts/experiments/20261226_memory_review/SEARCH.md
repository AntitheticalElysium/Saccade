# What the four searches did

[Protocol](../20261225_grown_together/PLAN.md) · [The actual search](../20261225_grown_together/exam.py#L289) · [Launch order](../20261225_grown_together/night.sh)

The search optimizes added offsets to field preferences, sharpness and recency in a *frozen* model. It tries several values for each knob, greedily, applying the same offset to every question of one consumer. It fits on half the sampled worlds and grades on the rest, then reverses the roles. This checks for easy improvements. It cannot establish an upper bound on learned attention or directly test better query content. The scores below are lower-is-better, averaged across the two held-out halves as in the original code.

| Consumer | Unedited | Best found then transferred | Gain |
|---|---:|---:|---:|
| Craftax motor, missed commands % | 70.2 | 71.8 | −1.6 points |
| Maze motor, missed commands % | 52.2 | 54.2 | −2.0 points |
| Craftax world, relative error index | 100.0 | 99.8 | +0.2 points |
| Maze world, relative error index | 100.0 | 100.4 | −0.4 points |

No held-out gain reaches three. The motor halves even wanted opposite changes to the surprise field in the maze. The motor scored up to two windows per sampled world. The search in Craftax still uses the history-sensitive label without filtering sleep. In mazes it started after the teacher correction. The world search used a **latent** loss, normalizing each available category equally on six selected frames from each of 24 worlds. The main visual gate instead used actual coarse color error. The Craftax motor search was retained from the earlier process before the worker split. The two reported means cannot be compared directly to the full awake exam. No Mamba query weights were searched.

**Audit trail.** Both training runs and main checkpoint exams had finished before the first combined weight-search process reached the unit’s 12 GiB host limit. The log at 15:00:42 local time attributes the failure to the OOM killer in that unit. The 24-world record cache and residual motor windows were large. Claude separated the searches, kept the already completed motor result, and limited the stored records to the slices used by the world judge at 9555a2e7. The world lookup still slices exactly those ranges. The “all done” marker in the shell script precedes the last field intervention. I check the specific files and completion status.

## Why I would not clear the key-sharing guard

In Craftax the motor's estimated fraction of the denoiser's progress undone is −5.8% [−14.5, 1.7]. For Mamba the estimate is −6.9% [−30.2, 20.5]. The latter interval does not rule out losing more than a tenth of the apparent benefit of its own gradients. In mazes the corresponding denoiser estimate is −5.8% [−25.5, 8.5]. For maze Mamba it is **177.7% [−326.0, 764.3]**. The denominator is very small. Reading the point mark literally puts it over 10%. Reading it scientifically leaves that interaction unresolved. Neither interpretation warrants claiming a safe pass for every reader. There is equally little basis for saying sharing caused the motor difficulty.

The local gradient estimates, the age comparison to earlier models and a control with separate key projections answer different questions. My recommendation is to keep the common comparison rule, test a route to a compatible visual cue first, and measure shared versus private weights with otherwise matched conditions if deciding whether to make the tie permanent. See [optimizer-scale checks](METHODS.md#identity-and-clock-checks).
