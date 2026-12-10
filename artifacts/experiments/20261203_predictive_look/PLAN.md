# Teach one look from prediction value

Freeze the same Craftax past-glimpse checkpoint used in the preceding
audits. For one source scene, replay the 49 possible sharp crops with
the same previous observations, record, lighting and recorded motor
action. The reward target is the actual next reward. The visual target
is the actual next crop at an independent uniform probe location
shared by all candidate looks. Score pixels from the native first
fine prediction, conditioned on the same real next coarse view and
light, and with the same noise. This is a conditional visual target,
not a claim about free-running dreams or policy returns. The model's
visible prefix and sampled noises are shared across all candidates.

Teach one shared spatial scorer on the frozen physical tokens already
available before looking. Its two outputs predict the centered
negative losses of those two targets. The inputs are the tokens at
a candidate's center and the mean over the actual 3x3 crop. The
student reads no current sharp crop, future target or current motor
action. A common per-scene score average is a variance-reducing
baseline and cancels in the ranking. Outcome-only and joint rankings
use the same fit. The joint sum uses fixed TRAIN-only within-scene
component scales, and both raw units are reported. To distinguish
teacher signal from student quality, report a hindsight target-aware
upper bound and held-out prediction variance, and compare with
uniform, the actual chooser, the best VAL-fixed look, and the
candidate's own scene-shuffled gaze frequencies. Use the same
exploration floor as the chooser.

Use 64 TRAIN, 24 VAL and the existing 48 DEV episodes, disjoint
by source episode. Regular sites are every 32 frames in the first
256. Add up to three negative-reward sites per episode, sampled
from the remaining frames. Use regular data for natural metrics,
and report negative sites separately. Fit only the small scorer.
No entity labels enter its inputs, targets, or head selection.

Also measure dense replay without changing the common sensory
history. Draw an expected entity coverage and moving-entity
follow-through from the canonical dev labels' persistent mob slots.
Count revisits to the same visible mob and reacquisition when the
previous crop no longer contains it, and compare to a fixed look
and time-shuffled policy. Distinguish peripheral presence, coverage,
and following. This does not measure new closed-loop histories or
improved acting. Use source positions and visibility for evaluation,
and exclude arrow identity from the persistence metric.

One bounded serial GPU evaluation with an idle-device preflight.
Keep the ongoing Pac-Man work and canonical configuration untouched.

After a positive first-call visual result, cross-check the same held-out
source sites with independently sampled future probe windows and noise.
Score both the first estimate and the full native glimpse shortcut
sampler on that new common target. Use the previously fitted policies,
frozen temperatures and fixed alternatives. Future coarse conditioning
is still common and real. This check separates score learnability from
an improvement that holds only at the first solver call or with the
original sampled probes.

Training-cost check on the frozen tape: give the same head exactly
two distinct random source looks per TRAIN scene, fixed across fit
updates. Regress the paired score difference with scales estimated
from those pairs alone. Keep the same VAL/DEV tapes and baselines.
This checks how much of the label-sampling saving is supported at
this small sample size. It changes neither the eye architecture nor
the number of observations at deployment.
