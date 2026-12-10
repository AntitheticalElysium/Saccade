# What the past-glimpse fine-tune establishes

The 3,000-update continuation provides a tight negative result for
the marginal value of making one previous glimpse sharp instead of
blurred on the declared Craftax panel. It leaves the performance of
a jointly trained world from scratch open. This audit reused the
saved checkpoint. Nothing in the trained route or corpus changed.

## Complete crop by belief factorial

On the original 48 DEV episodes, all four combinations share the
real history, action, target and noise. The first letter is the
historical glimpse in the temporal cache. The second is Mamba's
belief after the fine or blurred crop.

| At one step, 141 stable night-creature queries | Coarse error reduction | TSP pixel NLL reduction |
|---|---:|---:|
| Fine instead of blur in the route, fine belief held | −0.053% [−0.232, +0.141] | −0.062% [−0.148, +0.032] |
| Fine instead of blur in the route, blurred belief held | +0.030% [−0.206, +0.269] | +0.033% [−0.078, +0.142] |
| Fine instead of blur in belief, fine cache held | +1.139% [+0.398, +2.009] | +0.385% [+0.118, +0.708] |
| Vary both paths | +1.169% [+0.407, +2.052] | +0.417% [+0.149, +0.731] |

This reproduces the original result and closes its simple redundancy
explanation on the tested target. Without the fourth arm, the total
cannot in general bound a hidden mechanism: interactions can cancel
terms. Here both conditional cache contrasts are near zero.

The route does change the predictions. On those night cells, direct
fine vs blur moves coarse output by about 0.00209 latent RMS with
belief fixed. This is causal sensitivity with little reliable effect
on prediction accuracy.

## Availability of all earlier glimpse keys

Turn the mask off at the trained weights, keeping original looks,
belief and noise fixed. Having all earlier glimpse keys reduces
coarse error on the same night targets by **0.575%** [0.168, 1.033],
and TSP NLL by **0.207%** [0.026, 0.390]. On the full map the
effects are very small with intervals crossing zero. At the
untrained start the night coarse gain is −0.222% [−1.404, +0.861].
The training-by-toggle contrast still crosses zero. The toggle
changes attention normalization as well as the information available
to the read. This result tests the whole route and does not assign
its contribution exclusively to information carried by fine detail.

## Direct reader of the coarse target

Train a fixed per-cell prediction head on raw fine and blurred
tokens at t. Both arms see the same actual eight coarse frames
through t, source lighting, recorded next action and blurred
pre-target belief. They forecast the next coarse frame without
reading any of its observation. This uses the original frozen
P1.5 encoder and cached branch beliefs. It is a diagnostic lower
bound on predictive value at the actual optics.

On 1,440 natural held-out window queries, the two reader seeds
give +0.916% [0.524, 1.326] and +0.833% [0.422, 1.248] coarse
gain from real detail. This is evidence that the corpus has
usable raw fine evidence for a coarse target. On the stable
night subset the same reader worsens by 24% in both seeds.
The broad-read result does not prove a learnable night gain.
The negative subset reading cannot certify absence of information.
Coarse-only absolute mean MSE is 0.06986 in the natural subset.
The crop-trained heads improve it even with the blur variant
(0.06862 and 0.06896). The marginal advantage of fine is a
separate contrast in the same readout.

## The sleep-transition outlier

The original e6, t88, w42 error shift reproduces exactly on the
four branches. Both fine gives 0.00326 map MSE, blur only in
the route gives 0.00328, and blur in belief alone gives 0.70638.
The state is asleep at t and t+1 and wakes at t+2. Energy rises
from 8 to 9 on the first transition. The actual crop is cells
54–56, 63–65, 72–74. The energy digit at cell 66 is outside it.

Ablating sharpness in the health/food/drink row alone reproduces
the large effect through belief. Changing only the map row or
only the inventory row does not. On sixteen fresh common
first-call draws, full fine averages 0.00291 map MSE, versus
0.11943 with both blurred. Fine wins all sixteen paired noise
draws at this one state. Blurring only the body row gives
0.29946. This is a robust model effect on one real history and
does not identify the causal game variable or the individual
digit the belief used. The exact episode id, crop cells and
all per-seed readings are in run/sleep_case.json.

## Context for the review

The final chooser's creature lift belongs to the matched chooser
arm, not a census of informative training crops in the route
arm. Even on that arm creature coverage measures opportunities
to look at a creature. It does not count looks that exceed the
available coarse evidence. Continuing from a mature checkpoint
at its old rate tests trainability under that regime.

A separate saved P1.6 fine-record probe, from 20261203_eye_routes,
altered only one immediate spatial write. It lowered next-step
coarse MSE on a stable hostile cell by +0.53% [0.16, 1.08] with
fine vs blur across 48 held-out cases. Fine RGB error improved
by +0.28% [−0.03, +0.84]. This older world uses a different
checkpoint and cohort. It establishes that an existing fast
local interface can use some fine evidence. It is no matched
ranking against the strictly-past attention route.

The same-width projection diagnostic in that directory also
changes what is readable from 256 dimensions under different
teaching signals. Local fused readout remains much stronger
than the learned global projection. In its separate capacity
control, a learned local hostility feature fits algebraically
into 81 of those 256 coordinates (one scalar per screen cell)
and retains a useful fine advantage on occupied cells, with
an empty-cell cost. This establishes capacity for a useful
local statistic under a different allocation. It leaves joint
use of that code by the recurrent world untested.

## Eye-score check and the decision

The auxiliary offline benchmark used actual P1.5 candidate gains
and the existing look head on frozen pre-look token features.
There were 1,157 TRAIN sites, 430 validation sites and 842 DEV sites
from disjoint episode sets. DEV includes 720 regular sites and
129 actual negative-reward cases, with overlap. Both candidate
branches score the same later target, and the eye has one crop at
inference. The 49-fold read is diagnostic. Bounded centered
regression fits the detached candidate scores, with the same
exploration floor as the earlier pilot. The fixed comparison
chooses its strongest single window on independent validation.
The marginal check scores the same average window frequencies
with the scene dependence removed.

- Belief-change credit selects bottom-left on every DEV site.
- Visual credit reads TSP prediction of the next map conditional
  on the same next real periphery. Against the validation-selected
  fixed look its gain is +0.000425 nats/RGB component
  [0.000028,0.000825] on regular DEV. Against uniform it is
  +0.000123 [−0.000123,+0.000372]. Against its own marginal gaze
  distribution it is +0.000094 [−0.000149,+0.000342].
- Outcome credit is the change in log probability of the actual
  next reward after the recorded action. It improves this score
  over uniform on regular sites by +0.000414 nats
  [0.000112,0.000797], and trails the fixed look by 0.001893
  [0.000847,0.002991]. It also trails the fixed look on the
  damage/negative-reward-enriched subset by 0.033808
  [0.005152,0.067281]. Against its own marginal frequencies the
  effect is unresolved. This is a readout benchmark on harvested
  scores, not closed-loop training with consequences.

The marginal sharpness null is robust on the tested native
one-step target under both belief conditions. There is a small
positive contribution from making the complete route available
on night creatures, and a distinct positive lower bound for
raw predictive fine evidence in the corpus. That supports
retaining a low-cost experimental option for a different
training regime. The available scores do not yet establish
a useful adaptive gaze policy to promote. Neither the native
core nor any existing training schedule was modified.

## Reproduction

With one idle GPU and the usual resource caps, run the experiment
modules factorial, coarse, factorial --off --name trained_off,
and sleep_case under LOC_DEVICE=cuda MAMBA_DETERMINISTIC=1
JAX_PLATFORMS=cpu with two host threads. The original readouts and
the predictive-eye tape are inputs. The gaze score tape and fits
are in 20261203_eye_routes; run_gaze.sh collects the compact
tapes, and gaze fit --output gaze_native_controls evaluates the
extra uniform and marginal controls.
