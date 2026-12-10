# Bounded follow-up: sensor nuisance, predictive error and grounding routes

Declared 2026-10-31 before these measurements/optimizer steps. No canonical model changes, no full P1 run.

## A. Frozen observation / generation panel

Select 32 dev states from the first 200 dev episodes, one state per episode within each stratum: 16 naturally
bright (light >= .8), 16 naturally dark (light <= .15), t >= 9. Selection seed 61031, independent of model outputs.
Replay exactly and verify the unmodified render against the saved frame. Then change only renderer state_rng,
using eight independent keys. Preserve physical state and actual light. HUD must be identical across keys;
bright frames must be identical. This is a balanced diagnostic panel, not corpus-frequency estimation.

At original P1 / P1-F checkpoints 1, 5, 10: measure normalized p/g/v variability under fixed-world renderer noise.
At checkpoint 10 additionally condition generation on the same real prefix, action and guided fixation history,
sample eight independent futures, and measure map-periphery squared-error decomposition against all eight
independent renders: target sensor variance + generated variance + squared difference between sample means.
This is an exact finite-sample identity in each model's own coordinates, not a semantic score and not an
irreducible floor for finite-noise denoising (the latter sees a noised version of its target).
Measure actual weighted denoising errors at sigma .1, 1, 5 on those targets as a separate reading. Report bright
and dark separately. In particular, a bright regression cannot be attributed to fresh nighttime sensor static.

## B. Full joint learning, four matched short forks

Common start: P1-F checkpoint 5, including AdamW moments, Mamba carry, prefix cache, stream state and Torch RNG.
All use guided streams and all train every parameter with G1, change map, TSP, reconstruction, reward,
continuation, common detached scale-fitting loss, the live harmoniser and P1's all-parameter clipping.

2 x 2 mean-loss fork: TSP mean MSE / detached-scale logistic NLL, crossed with reconstruction mean MSE /
detached-scale logistic NLL. MM is the unchanged faithful control. In EVERY arm scales fit detached means and
detached lighting, exactly as faithful. Thus this isolates the two mean-teaching routes; NN is NOT the entire
historical original-NLL recipe (which also trained lighting through scale). Loss-unit/gradient-dose differences
are part of this intervention and are not claimed to be isolated from loss shape.

256 updates per arm, 16 streams x 64 new frames = 262,144 frames per arm (~1% of P1), production LR schedule
continued from checkpoint 5, no restored LR, no outcome-dependent extension or stopping. Shorter chunks than
late P1 bound runtime and are common to all arms. One fork per arm, no independent-seed generalization claim.
Each arm is expected to take minutes, not hours. Stop only for runtime errors, nonfinite losses or >10 minutes
per arm; record all failures. No automatic follow-up training.

Before launch, verify MM loss AND full gradients equal canonical p1_losses under identical RNG. Check detach
contracts and data/fixation/RNG hashes across arms. Log actual parameter update norms by module, raw gradient
norm and clipping, not percentages of summed gradient norms as optimizer shares.

Read initial and final held-out sensor panel, plus common guided dev windows: map denoising by light/noise,
native reward/continuation on real frames, TSP/reconstruction pixel errors, and generated movement measured
with each checkpoint's own real-token functional. No stale token reader. Generation metrics may improve or
regress independently of teacher losses. No model selection: all fixed-budget endpoints reported.

Interpretation: a matched fork difference establishes a LOCAL causal response of the actual learned loop to
the specified objective change. A short null does not exclude a full-training effect. Neither this nor the
frozen panel alone identifies the entire historical cause of P1-F's regression or justifies a production fix.

## User-steered addition, before inspecting fork outcomes

The user proposed beta-NLL TSP with faithful fovea reconstruction. Add BM as a fifth fixed 256-update arm, with
the same start, streams, schedule and readouts. The original paper uses Gaussian variance^beta; our explicit
logistic analogue at beta=.5 is stopgrad(exp(clamped_log_scale)) * discretized_logistic_NLL. Logistic variance
is a fixed constant times scale squared, so this keeps the scale-proportional weighting, matching the earlier
decoder refit's convention. It omits the pi/sqrt(3) conversion to logistic standard deviation; that constant DOES
affect loss dose in a multi-objective learner and is not claimed irrelevant. It is NOT the Gaussian beta-NLL formula,
is not a new production decision, and loss dose
still differs between arms. The shared scale teacher remains faithful in every arm.

Digit / gaze trade-off reading: the first eight cases in each of the earlier shortcut panel's four strata
(wood/drink x appearance/increment), 32 contexts total, four generated samples, at rule and other-covering gaze.
Use the model's own glimpse reconstruction into pixels, read against exact HUD sprite templates. Report the
same decoder on REAL crops as the instrument control. This avoids applying an old reader after encoder drift;
pixel-decoder correctness is reported alongside generated counter correctness. This is an exploratory reused
dev panel, not an independent final test. The fixed movement reading uses 128 input-selected contexts in the
first 40 dev episodes, two samples per context, and each model's own real-token shift functional.

## Exploratory extension: deterministic lighting, no additional training

The checkpoint-10 bright panel shows a high-noise denoising deficit despite zero fresh sensor static. Test a
second visual nuisance separately: at the SAME 32 physical states, render light levels .55, .70, .85, 1.0, all
above the static threshold. Verify two RNG keys give identical pixels at each light. Compare normalized-token
variance across this light sweep in original / P1-F and the fixed fork endpoints. This describes sensitivity
to illumination, not an estimate of one-step drift or a causal explanation of bright prediction errors.
The extension was added after inspecting frozen predictability results; it is exploratory and does not alter
any training budget, selection, objective or primary reading.

Full temporal route audit: original / P1-F checkpoints 5 and 10, their own saved streams/carry/cache/RNG, next
64 frames of two streams, actual native loss recipe. Read weighted encoder gradients separately for periphery,
fovea and lighting, plus gradient cosines. This measures native training-route gradients, not optimizer-update
attribution and not an isolated comparison of loss effects between historically different models.

Pixel-quality convention: report clamped decoder-location images against actual pixels; retain raw-mean MSE
separately. The logistic NLL has absorbing edge bins, so an out-of-range location can assign high probability
to a black/white pixel without being an accurate unbounded squared-error prediction. Counter template readings
already use the clamped image. Raw NLL and MSE values are never treated as commensurate image quality.

Counter instrument strengthening before inspecting fork generation summaries: also run exact NOOP branches
from the same 32 histories. Recompute the predicted belief with the substituted action AND change the denoiser's
action input consistently. Paired DO / NOOP share all sampling randomness and past frames. Use the already
verified exact simulator branch images as real controls. Also report UNKNOWN rather than forcing every generated
image into a count: support requires its decoded counter image to lie within half the minimum template-to-template
distance of its nearest exact glyph. This creates non-overlapping support balls; report the same check on real
decoded crops. Existing DO-only nearest-template readings are retained as diagnostics, never called verified
semantic success. No training arm or budget changes.

## Diagnostic dose control after inspecting clipping / update logs

NM's large gradient changed the global clipping multiplier and greatly reduced non-pixel module updates.
Add SM, one final 256-update arm, same shared checkpoint/streams/RNG/LR and all-parameter training. Keep both
mean losses as MSE, but multiply TSP by a constant determined from the FIRST TRAINING BATCH, before any SM update:
solve ||g_other + gain*g_TSP_MSE|| = ||g_other + g_TSP_NLL|| using all parameter gradients (including harmoniser).
Keep that gain fixed for all 256 updates. This matches the initial total gradient norm and thus initial clipping
strength approximately under bf16 rounding, not the entire Adam trajectory or every module's update. Record
observed norms and actual parameter changes to check the achieved match. This is an exploratory separating
diagnostic, not event reweighting or a proposed production fix. All earlier fixed-budget arms still run unchanged.
No further training is authorized by this protocol; the largest single job remains 256 updates / ten minutes.
