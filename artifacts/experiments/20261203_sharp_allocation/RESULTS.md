# Sharp location versus disjoint sharp location

On the frozen 3,000-update past-glimpse-route Craftax checkpoint,
a sharp look around a nearby night threat improved the native
next-reward forecast. The same comparison gave little change in
the next-map forecast. The continued chooser showed no clear
average sharp-location gain on routine replay.

Checkpoint SHA-256 is `19b41fa60626853128816bbf7fc2744c3b1a3a3c3ae3df54875b603657a21d75`.

## Matched replay

The input frame, earlier real video and shared uniform looks,
recorded action, later targets and both noise draws are identical
within a comparison. The source look is the intervention. Each
site's selected window is compared with the mean of two uniformly
sampled legal windows, each disjoint from the selected window.
The alternatives may overlap each other. The physical prediction
is the first native shortcut forecast from pure noise, scored
against the real next coarse latents, without seeing that frame.
The reward forecast is the native forecast from the post-action
belief. Targets stay fixed even on local map scores.

Positive values below mean the selected look reduced loss.
Intervals resample episodes (5,000 draws). The routine panel and
enriched bank use disjoint episodes. The regular threat subset
is scored on the same current hostile cells in all branches.
The enriched local score uses all nine cells of the selected crop.

| Selected sharp versus disjoint sharp | Sites / episodes | Next-map MSE gain | Local MSE gain | Next-reward NLL gain, nats |
|---|---:|---:|---:|---:|
| Continued chooser, routine replay | 720 / 48 | +0.013% [−0.061, +0.091] | +0.323% [−0.265, +1.077], 122 sites | +0.00153 [−0.00026, +0.00338] |
| Threat look, regular night subset | 146 / 47 | −0.064% [−0.131, +0.000] | +0.262% [−0.276, +0.968] | −0.00831 [−0.02043, +0.00098] |
| Nearby threat, event-enriched night bank | 192 / 162 | +0.215% [−0.036, +0.561] | +0.584% [−0.434, +1.472] | +0.06338 [+0.03656, +0.09274] |
| Enriched bank, negative next rewards | 96 / 96 | +0.379% [−0.117, +1.077] | +1.018% [−1.253, +3.008] | +0.12045 [+0.06906, +0.17663] |
| Enriched bank, other next rewards | 96 / 96 | +0.055% [−0.029, +0.174] | +0.245% [−0.200, +0.831] | +0.00631 [−0.00271, +0.01710] |

The enriched selector uses the current simulator-labelled threat
locations. The bank deliberately samples equal numbers of
negative and nonnegative outcomes. The future outcome is used
for sampling strata only. The 8.12% pooled NLL reduction uses
that balance. The routine chooser panel had seven negative
next rewards, so its average cannot estimate this conditional
effect precisely. The three-step reward contrast on the enriched
bank is +0.00741 nats [−0.00052, +0.01819]. Holding the
selected sharp belief fixed and varying only the direct route,
the enriched map gain is +0.011% [−0.007, +0.028].

## How much is acuity and how much is placement?

In nats on the same 192 enriched sites:

| Reward contrast | NLL gain [95% episode interval] |
|---|---:|
| Sharp selected versus sharp random | +0.06338 [+0.03656, +0.09274] |
| Blurred selected versus blurred random | +0.02207 [+0.00058, +0.04657] |
| Difference of sharp-minus-blur gains | +0.04131 [+0.01108, +0.07412] |
| Sharp versus blurred at the selected site | +0.03674 [+0.00793, +0.06874] |
| Sharp versus blurred at random sites | −0.00456 [−0.01315, +0.00292] |
| Selected versus random with a zero glimpse | −0.01554 [−0.19767, +0.15140] |

The first row is the sum of the second and third on the same
sites. A blurred crop still routes information from a particular
part of the frame, so the second row can represent a real benefit.
The out-of-distribution zero-glimpse control is inconclusive.
The same-location sharpness contrast finds some of the reward
effect when it uses the appropriate target. It answers a different
question from allocating one sharp look between locations.

Both random draws separately give a positive pooled reward
gain. Reusing only the draws containing map cells exclusively
gives +0.06573 nats [+0.03181, +0.10266] on 154 sites. The
sharpness interaction stays positive at +0.04861
[+0.01438, +0.08578]. This check uses a subset selected after
the primary reading. Removing the best single negative-reward
case leaves +0.10862 nats on the other negative cases.

## Does the scene-specific look beat a good default?

The CPU Mamba reference scored all 49 sharp windows on the same
192 event-enriched sites, without running the denoiser. Each
episode's fixed window minimises the mean next-reward NLL on the
other four folds. The shuffled control uses the other folds'
threat-gaze frequencies without adapting the window to the scene.
Intervals resample scored episodes with the fold choices held fixed.

| Comparison against the threat look | Gain, nats [95% episode interval] |
|---|---:|
| Disjoint random sharp, as in the primary comparison | +0.06341 [+0.03654, +0.09317] |
| Uniform sharp across all 49 windows | +0.04745 [+0.02503, +0.07191] |
| Sharp look with the same distribution over windows | +0.02952 [+0.01338, +0.04731] |
| Strong fixed sharp window, chosen on other episodes | +0.01465 [−0.00756, +0.03720] |

The spatial exclusion in the primary test removes some useful
alternative looks. Allowing overlap reduces the estimated advantage
over random. Scene matching improves the forecast against the
same average gaze distribution. The stronger fixed baseline leaves
the excess advantage unresolved, even on the negative subset
(+0.03045 nats [−0.01375, +0.07486]). CPU rounding changes
individual readings (0.00777 nats mean absolute difference on the
three shared sharp arms), while the same-arm pooled contrast
reproduces the GPU effect to 0.00004 nats.

## Implications for the eye

The original paired F1.5 uptake test found almost no native visual
gain from looking at fine-readable threats instead of matched
empty crops. The new physical forecasts agree even with the newer
direct route. A same-budget spatial baseline by itself supplies
little training signal for this physical predictor. The near-term
reward forecast is a consumer that uses the evidence in the
existing architecture. This establishes a candidate training
target. A learned chooser still has to exploit it from ordinary
pre-look information and beat the strong fixed look.

Run with `bash artifacts/experiments/20261203_sharp_allocation/run.sh`
on an idle GPU, then run `.venv/bin/python -m artifacts.experiments.20261203_sharp_allocation.report`.
For the CPU policy controls, set `LOC_DEVICE=cpu`,
`CUDA_VISIBLE_DEVICES=''` and `JAX_PLATFORMS=cpu`, then run
`.venv/bin/python -m artifacts.experiments.20261203_sharp_allocation.compare enriched --reward-grid`.
Rerun the report after it finishes.
The first pass used the parent chooser because it read the wrong
checkpoint field. The routine values above use the corrected
replay of the saved continued chooser. Oracle comparisons were
unchanged by that correction. The corrected replay wrote both
complete result arrays before the live launcher edit caused a
shell parse error at exit. Both arrays pass the shape, uniqueness,
disjointness and finite-value checks. Peak CUDA allocation was
2.03 GiB.
No model weights, existing jobs or training code changed.
