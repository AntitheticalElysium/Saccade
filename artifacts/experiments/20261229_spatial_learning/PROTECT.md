# A better spatial read at the expense of prediction elsewhere?

**After all six original fits and their original parent.** [First matched results](factorial_study.json). The combined model reduced long-return error under mild drift by 52.94%, but on accurate movement lost 33.67% [25.23,43.88]. The local fit lost 22.29% [15.89,30.09]. Every continuation lost more than half again as much on next-reward log loss, including the one with both new teaching paths blocked. On the 96,000 actual transitions with accurate movement the original loss is .001349 nat, the blocked continuation .002757, the combined model .002963. There are only 843 positive steps. The relative comparison alone is insufficient.

The blocked model is a control for **teaching**. It has a trained input of the comparison channels to Mamba and a fixed initial discount of the read. It is not a continued version of the original system without those changes. The following diagnostics are added to explain the failure of the guard. Do not change the 5% decision threshold.

## Where is the harm?

Reconstruct the one-step cost by world, paid steps, unpaid steps, contact and episode time. Check the actual correct and incorrect first contacts in the recorded walks against the previous judge. Include how much of the change in nats is accounted for by rare outliers, and whether the first step after a training boundary is problematic. When only the probability assigned to the realized class is available, do not infer the distribution over unused bins. Repeat on controlled real histories while recording the exact probability assigned to reward 1 and the residual probability assigned to other bins. Reproduce the prior stored cost first. Contrast the parent, first-screen joint, local and blocked networks with and without the learned input at the **first** of the three rounds, changing nothing else. In addition, feed this learned input to the parent. No supervised navigation action enters.

## Separate continued training from the spatial work

A plain continuation has no spatial correction, no attenuation of the original spatial read, no comparison message to Mamba, and no additional losses. Give the same recurrent and frozen weights the same optimizer treatment as in the six main fits. Use the original order. First reproduce the original losses and Mamba learning. One version sees the same stable, mild and severe trajectories as in the study. In a second, the original reliable movement is intact on every walk, including the two repeats. This tests the aggregate cost of teaching on impaired movement. It does not separate increased diversity of measurements from the introduction of drift. The same repeated agent frames remain. The controls are about fine-tuning under this particular optimizer and partial freeze. Neither is training again from scratch.

## A necessary practical control

The local update does not require a new general belief or new weights for the original world. At the **unmodified** AP1.6 checkpoint, run the learned local spatial state without its comparison message entering Mamba, leaving the gaze fixed for the primary comparison. Compare both local observers already available.

1. The integrated local version trained with the image derivative and measured displacement. Here only its new spatial head transfers.
2. The two development observers trained on the identical movement tapes, seeds 1381 and 2227, with the same temporal metric, clipping and teacher, no Mamba, and no image loss. Use the fitted weights without modification except expressing their change of phase basis. Check against their original computation.

This tests whether a separate spatial part of belief can solve the practical problem without introducing the observed neural drift. It cannot show that Mamba understands the geometry or that a different actor uses it. The raw one-step outcome probabilities must be unchanged. Withhold displacement and remove the entire spatial read on the **same** history as well. Compare with the parent using ordinary, recent, long, accurate and event measurements as in the original judgment. Keep the earlier, separately calibrated estimate. Require benefit over simple attenuation on the primary impaired instrument and the previously specified guard. A candidate that passes this more favorable comparison would still need to survive the different sensor faults and a new early-training check. Include no calibration based on DEV and no change to the original runs.

### Initial breakdown with exact action timing

Use actions 0–999 and their produced outcomes 1–1,000. The [original scorer for AP1.6](../20261227_ap16_mazes/read.py#L212-L244) supplies the definition of a first contact. [This reconstruction](reward29.py) independently reads the original recorded bits and actions. It gives the same 841 first correct and 377 first incorrect contacts, with the same labels, and finds another two actual positive steps. It checks the reward tape against every score. [Complete breakdown](reward_breakdown_core.json).

On accurate odometry, compared with the unmodified world, 83.8% of the additional loss in the joint continuation comes from the 95,157 steps when no reward occurred. **69.8% of the total excess** comes from the 841 unrewarded steps immediately before a reward. The loss on those steps rose from 0.0377 to 0.1663 nat. With both spatial teaching paths off, the respective shares were 87.5% and 71.6%. Neither edge of a 64-step boundary accounts for the rise. Removing the single worst walk still leaves a mean extra 0.00138 nat per step in the combined fit.

The probability assigned to the actual positive outcome was below 0.5 on 30 of 843 paid steps in the joint continuation vs 33 originally. The probability assigned to the actual zero outcome was below 0.5 on 38 unrewarded steps vs 15. A change confined to the latter few hard decisions is insufficient to characterize all differences in log loss. These statements use the scored bin only. The separate probability check measures the actual probability on a reward of one.

[Plain continuation](plain29.py) · [CPU match](control_check_cpu.json). A real two-update comparison holds the listener at exactly zero and keeps the earlier spatial read. Against the original two-pass AP1.6 loss it gives identical predicted belief caches, maximum loss discrepancy 0.0000029, relative gradient error below 0.000001 in Mamba. Norms on the four-million-parameter vectors initially used single precision, which could produce cosine just above one. These are accumulated in double precision now.

[Unchanged world](silent29.py) · [State check](silent_check.json). The two TRAIN-only estimators store the time spectrum in the keys. The integrated spatial representation stores its effect in the state. After conversion, all interval scale predictions agree exactly, and displacement questions agree within 0.00000048 m over the 960 steps of both checked histories. Removing the integrated local observer's listener leaves its spatial update unchanged. This is the precondition for testing placement without changing the recipient's ordinary Mamba weights or inputs.

### Preflight in the training precision

The [device test](control_check_cuda.json) compared a pair of plain continuations to the actual original gradient calculation. The forward losses and carried predictions were identical on both checks. The gradients measured one pass vs two were within 0.87% in vector norm, cosine at least 0.99996. The training path is the same single pass used for the other continuations. It is not bitwise identical to two low-precision backwards.

The [reward path](pay29.py) uses the actual pre-percept belief to record the probability of the realized reward and of the positive event, preserving previous outcomes. It reproduced the training one-step loss in both 64-step blocks exactly on the GPU. Withdrawing the listener exactly restored the baseline in the check. Withdrawing the to-be-predicted reward itself had no effect on that forecast. [Device](pay_pre_cuda.json) · [CPU](pay_pre_cpu.json).

### Protecting the older recipient

All transfers in [the unchanged-world study](SMALL.md) reproduce the prior reward forecast exactly. This demonstrates that the spatial address can improve visual prediction without compromising the reward computation. The apparent improvement in impairment cases and the narrow failure of the two movement-only starts led to the separately declared delayed-credit transfer. The subsequent result needs independent replication.
