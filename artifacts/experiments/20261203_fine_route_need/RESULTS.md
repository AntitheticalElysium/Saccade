# Does the frozen world use a useful past glimpse?

The frozen continuation benefits from a glimpse through its belief on
some cases. The direct past-glimpse route changes map outputs, with
little measured marginal forecast gain. The original glimpse generator
also shows a small direct benefit in decoded pixels.

## Evidence available to a separate reader

The two local readers and the coarse-only control were fitted on
4,224 TRAIN looks and selected on 704 VAL looks. They use the route
checkpoint's re-encoded actual fine crop, blurred crop, next coarse
target and eight coarse source views. The common blurred belief is
from the original saved P1.5 tape. No true next view is supplied as
input. The frozen world is not trained.

Across 1,440 uniformly placed held-out looks the two readers' local
MSE falls about 0.78% and 0.66% from sharpening. The 96 selected
cells are a conditional stress test. In this subset the readers'
fine gains are 22.90% [19.17, 26.73] and 21.87% [18.31, 25.54].
Selection uses both readers and the true future. The conditional
readings do not estimate prevalence or imply that the world lacks
that information. Each reader's sharp MSE is about 0.257. The
world's blurred MSE is already 0.08156. Even so, the two sharp
readers beat the world's blurred mean forecast in 10 of the 96
cells individually. On those ten the native fine and blurred errors
are 0.43926 and 0.43966. That subset is a descriptive check
selected after inspecting the native losses.

## Physical forecast with the belief held blurred

Each comparison uses the same histories, true action, coarse
record and two common first shortcut noise draws. There are two
distinct witness-positive sites and one comparison site per
episode, across 48 episodes. Only the source glimpse is exchanged
within a fine/blur pair. The boost changes odds in physical
queries for the source crop's keys at the last historical step.
The removal masks the crop's nine positions from earlier coarse
key slots. Neither manipulation changes the world parameters.
Intervals resample episodes.

| Physical attention condition | Sharp MSE | Blurred MSE | Local gain from sharp, % [95% interval] |
|---|---:|---:|---:|
| Native | 0.08151 | 0.08156 | +0.062 [−0.147, +0.272] |
| Source glimpse odds ×4 | 0.08164 | 0.08186 | +0.267 [−0.087, +0.708] |
| Source glimpse odds ×16 | 0.08300 | 0.08372 | +0.857 [+0.237, +1.437] |
| Mask earlier coarse keys at crop cells | 0.07917 | 0.07920 | +0.041 [−0.411, +0.371] |
| Mask earlier coarse keys and boost ×16 | 0.08159 | 0.08905 | +8.380 [+0.996, +22.262] |

In the two temporal layers the native target-cell query assigns
the source crop a mean 2.27% and 1.17% of attention across heads.
The ×16 intervention raises this to 18.03% and 12.06%. Changing
fine to blur moves the target output by RMS 0.0021 in the native
case. High attention increases the reaction, but the absolute
sharp forecast worsens at ×16 with the normal coarse keys.
In the last arm the big relative gain comes largely from the
degraded blurred reference. Its sharp point estimate is worse
than the sharp forecast with the same coarse mask and no boost.
One episode accounts for 79% of the paired gain in that arm.
Without that episode the relative gain is 1.95%.
Shuffling the sharp tokens spatially gives no detectable loss
versus the correct source arrangement under the native or ×16
condition. The local coarse-key mask itself slightly improves
the blurred forecast, so it fails as a way to force greater need.
Other information, including record and belief, remains.

Exchanging only the belief gives +0.340% [−0.191, +1.011]
local MSE gain on this visual cohort. Exchanging both gives
+0.398% [−0.220, +1.116]. This is a different cohort from the
earlier night-creature result, where belief alone gave +1.139%
[+0.398, +2.009]. The usual next-reward gain on the selected
visual cohort is +0.00141 nats [−0.00021, +0.00362].

## Could earlier sharp looks already answer the question?

On the 48 witness cases from the even-numbered episodes, all
earlier looks are blurred in both branches, including inputs to
Mamba. Only the latest sharp crop varies, in the direct route.
The normal-history crop gain on the same targets is −0.097%
[−0.343, +0.143]. It is +0.130% [+0.028, +0.254] with earlier
looks blurred. The change in paired gain is +0.000211 latent MSE
[−0.000016, +0.000509], and the blurred reference worsens only
0.21% [−0.05, +0.54]. Earlier sharp observations can account
for a small part of the effect. This intervention does not reveal
a substantial unused benefit. The periphery, coarse record and
action history still supply strong evidence.

## The denoiser's original glimpse generator

The new physical route is off for this check. In 48 held-out
night cases with a stationary creature and camera, a paired
native fine sampler predicts that creature's next-cell crop.
Both branches receive the same real next coarse view and lighting
and the same blurred belief. Only the previous glimpse changes.
There are two shared draws of the full glimpse sampler per case.

Decoded pixel NLL at the creature falls **0.00325 nats per
RGB value [+0.00099, +0.00568]**, 0.086% on its absolute scale.
Fine-latent MSE moves slightly in the opposite direction
(−0.156% gain [−0.308, −0.006]). Whole-window pixel NLL gain is
0.00062 nats [−0.00003, +0.00128]. Thus a prior sharp glimpse
can help the fine prediction directly even with the new map
route off, by a small amount in this conditional setting.

## Reproduction and checks

Use `LOC_DEVICE=cpu CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu`
from the repository root. Run the package's `witness`, then
`replay --start 0 --stop 24 --name part0` and
`replay --start 24 --stop 48 --name part1`, plus `glimpse`
and `replay --blur-history --name history_blur`. Collect with
`report`. The native and instrumented smoke arrays match
exactly. The initial serial launch hit its CPU time cap. Two
disjoint CPU shards completed all 144 sites. The packed smoke
reproduced the serial prediction, losses and attention exactly.
No GPU or canonical source changes were used.
