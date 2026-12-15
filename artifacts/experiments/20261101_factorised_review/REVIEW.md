# Factorized denoiser audit and the overnight baseline

2026-11-01. Reviewed commits 8facf375, d90330a6 and 9dbf248f, the H3 amendments and dissection work through
5e61b0e0, TEACHING 10/10a/14, and canonical M0 training/evaluation. `checks.json` pins the exact source hashes.
Claude is working in parallel. No canonical source changes, GPU computations, job interruptions, or training
launches by this review. The generation-regression/repair investigation remains on hold.

## Verdict

Support a **from-scratch, uniform-fixation factorized baseline**, with the learned chooser deferred. This is a
useful architecture baseline for a later matched learned-chooser run. It is not a matched isolation of the
factorization versus historical P1-F: removing the hand rule and changing the generator are two changes.

The inspected training and cascade implementations pass the CPU mechanical checks below. Before an overnight
launch, complete the declared GPU checks and pin the actual random-fixation launcher/configuration. Before the
readings, route evaluation through the cascade; the current S1 sampler definitely does not use it. The adaptive
choose hook also violates the proposed clean/noisy information contract, but uniform fixation does not exercise
that problem. There is no need to settle H3's successor before building this baseline.

```text
history + action + predicted belief
                    |
                    v
          sample periphery + light
                    |
          choose a window (uniform tonight)
                    |
                    v
       sample glimpse conditional on periphery
                    |
       outcomes + one completed-frame belief update
```

## 1. What is implemented correctly

`saccade/model.py:282-315, 350-422`:

- Physical queries read only physical keys in every spatial layer. This includes memory tokens, closing the
  within-frame route glimpse -> memory -> periphery. Glimpse queries can read both groups.
- Temporal attention remains per token index. Positional embedding and RoPE at the current query affect glimpse
  tokens only. The modulation of physical tokens uses physical sigma, not glimpse sigma.
- Physical and glimpse groups receive distinct EDM preconditioning and independently drawn training levels
  (`saccade/train.py:128-132`). Reusing the shared network does not make the physical marginal depend on the current
  glimpse/query at inference. Shared weights still permit training transfer.
- `sample` dispatches to the cascade when the saved flag is enabled. Stage 1 samples p/v; stage 2 holds one
  augmented copy of them fixed while sampling g. Both use the declared Euler/churn schedule.
- Sampling stages do not commit history. `context_pass` remains the single completed-frame commit interface.
  Neither sampler advances Mamba; its caller owns belief correction.
- The absent flag preserves the old parameter/state-dict keys and computation. The two new config settings are
  comments in m0.yaml; a launcher must explicitly set them. This avoids silently changing the old run recipes.

Independent checks (`checks.py`, CPU, real 256-wide/8-layer denoiser, smaller batch/time, nonzero modulation/output
weights):

| Check | Result |
|---|---|
| Full existing test suite | 51 passed, 5 GPU tests skipped, 16.87 s |
| Disabled denoising loss versus exact 60b98881 source | Bitwise identical |
| Disabled parameter gradients versus that source | Maximum difference 0 |
| Physical output gradient to glimpse inputs | Exactly 0 |
| Physical output gradient to memory inputs | Nonzero (max 5.69e-6) |
| Independent-noise-group training, checkpointing on versus off | Loss equal; maximum gradient difference 0 |
| Complete cascade, nonempty context, all 49 legal current fixations, common draws | All p and v samples equal |
| Cache content/frame index before versus after cascade | Unchanged |
| Actual denoised evaluations / choose calls | 6 / 1 |

These verify implementation contracts, not acquisition of object retention, useful memory, or calibrated generated
consequences. Random nonzero weights and the full model dimensions avoid vacuous zero-head tests; they do not
substitute for the declared CUDA/bfloat16/checkpoint/resume preflight on real streams.

## 2. Findings to address

### Evaluation still generates the wrong way

`saccade/eval/s1.py:356-392` implements its own tied-noise joint sampler. A saved `factorised=True` changes its
attention but **does not dispatch it to the cascade**. The actual `one_step` implementation was exercised on CPU
with a nonzero factorized denoiser and lightweight substitute outcome/belief interfaces: **zero cascade calls**.
This is a runtime dispatch check, not an estimate of trained generation quality.

The physical marginal is protected by the mask, but the jointly updated glimpse is not the declared conditional
sample from the completed periphery. Calling that endpoint the deployed factorized world would be incorrect.
Claude correctly lists this as a known gap. Fix it for the new readings; preserve the old path for old worlds.
Test batched S1 versus production cascade under identical histories and draws, including early-episode padding,
not just a flag or output shape. Inventory the actual actor-interface/glimpse/recursion diagnostics too: those
calling M.sample already get the cascade, while handwritten denoiser loops need explicit routing or narrower scope.

The fixed training monitor also ties both target levels (`saccade/train.py:249-253`). That is a valid declared
diagnostic of a slice of the factorized training objective. It is not a cascade generation test or a measurement
of all independent-level combinations. Keep checkpoint selection predeclared; do not rename this monitor as a
generation gate or retrospectively select the best new sampler.

### Adaptive choose hook and glimpse conditional see different inputs

`model.py:527-536` calls `choose(p, v)` **before** creating `pc = p + .1*noise`, `vc = v + .1*noise`. The conditional
then reads pc/vc. TEACHING 14 instead promises the chooser reads precisely the augmented copy supplied to that
conditional. Our trace of the actual sampler measured maximum input differences **.31548 for p and .16150 for v**
on one fixed draw.

This is the already identified information mismatch: selection can convey clean information that the predictor's
conditioning lacks. Uniform independent queries avoid it. Before an adaptive chooser, settle and test the actual
version contract in BOTH real and imagined sensing. Moving the hook after augmentation is one possible fix, but
then real sensing must use the same chooser-input treatment; fixing only one side silently changes the policy's
available information. Alternatively redesign the conditional's inputs explicitly. Do not claim exact matching
from the presence of similarly named periphery tensors alone.

### Sampling cost is not just three extra nine-token passes

Stage 2 currently recomputes the complete token stack on each pass (`model.py:536`). This is transparent in the
new GPU-check plan, whereas the original proposal's nine-token/KV-cached estimate is not the present implementation.
No unnecessary optimization is required before the baseline if actual throughput fits. Measure the complete
training update and six-pass sample/commit path; do not inherit the old nine-hour estimate without the new check.

### GPU-check scripts record many failures rather than asserting them

`20261101_factorised_denoiser/checks.py` is a sensible plan: old-code parity, actual launcher replay, invariance on
trained weights, switched-on gradients, and both chunk sizes' cost. Most outputs are dictionaries of comparisons.
A zero process exit alone is not a pass. Inspect the booleans, gradient/parameter differences, 49-way equality and
logged-update difference dictionaries (or assert them in a driver). Source copies for disabled parity must actually
be extracted from 60b98881, not merely be present at an arbitrary PRE_DIR. Real-weight invariance tests the mask,
not whether old trained weights become a useful factorized model. Do not initialize the new scientific run by
silently flipping the old world's flag.

At this review's closure the GPU-check results file was absent. I did not take the GPU away from H3/dissection to
run a duplicate job. Random-stream, factorized-config resume still needs exercising in the actual new launcher;
the existing guided launcher is not that launcher.

## 3. What H3 now establishes

All eight scientific arm/learner endpoints exist on disk, beyond the early pasted update. `h3_snapshot.json`
captures the numeric reading and source-result SHA. Both uniform curves reproduce H **bit for bit**, max difference
0. On the declared natural random-frame population (600 evaluation rows), averaged across windows:

| Relative pixel-MSE change versus uniform | SR at 2k | SR final 6k | Forward final 6k |
|---|---:|---:|---:|
| Realized excess error | +96.4% | +67.9% | +29.4% |
| Predicted excess priority | +58.2% | +75.1% | +13.2% |
| Predicted raw-error priority | -28.1% | +6.3% | +16.5% |

Positive is worse. The +62% quoted early is the all-evaluation-row mean; +67.9% is the natural random-frame subset,
so these are different denominators, not a contradiction. Consequence-selected rows are reported separately in
Claude's summary. These are conditional-on-one-trained-system results, not world-seed confidence intervals.

The priority head learns to rank the flawed excess target: final SR mean rowwise Spearman is **+.641 against
excess and -.568 against raw error**. The floor-subtracted policy's selection is therefore not explained simply
by an inability to predict any pre-crop score. Raw-error priority's early benefit is useful positive evidence
for endogenous, pre-crop allocation on this subproblem, with a real endpoint tradeoff. Neither result establishes
a robust full-world fixation curriculum. The forward chooser still reads current periphery while its learner reads
previous periphery; retain its earlier retrospective-selection qualification.

### The proposed saturation mechanism is real mathematically, not yet attributed in the whole run

For the actual native pixel likelihood, fix a deterministic white target (255) and a wrong normalized mean .9.
Only increase the scale:

| Logistic scale | NLL | Parent-logistic variance used as floor |
|---:|---:|---:|
| .01 | 9.6079 | .000329 |
| .1 | 1.2847 | .03290 |
| 1 | .74234 | 3.28987 |
| 10 | .69796 | 328.987 |

The NLL approaches log(2) while the mean is still wrong and true stochastic variance is zero. Thus the scale can
reward inflating the parent variance for unlearned saturated pixels. The actual bounded pixel distribution's
variance is at most 1 in normalized coordinates; pi^2*s^2/3 is the wrong variance at large scales. This is a native
likelihood counterexample, not a measured mediation/closed-loop experiment.

Claude's new exact-variance helper is arithmetically sound: extracted its actual function and compared eight
interior/edge/overshooting-mean cases against direct 256-bin native likelihood enumeration; maximum discrepancy
**5.87e-8**. Its computation does not make variance an irreducible-noise estimate: mean bias, coarse conditioning,
and selection can still contaminate it.

The planned uniform replay plus exact-variance/saturation diagnostics are worthwhile. They distinguish an observed
floor-estimation problem under uniform looks from policy-dependent amplification. They do not uniquely quantify
how much of the performance gap was caused by saturation versus other calibration/optimization mechanisms.
Faithful gradient separation does not remove coupling through the shared gradient-clipping norm in this H3 head
trainer (`selection.py:225-229`), either; do not assert all indirect mechanisms have been excluded.

Nothing here says faithful mean grounding must be removed from P1-F2. Reusing its scale as a selection utility is
a separate hypothesis. Keep the pixel-loss decision fixed rather than add a new loss change based on H3 alone.

## 4. Overnight contract I recommend

1. From initialization, original declared P1 budget/optimizer/curriculum/seed/checkpoint rule. Uniform over all 49
   legal windows; standard episode Streams; one stored fixation per emitted frame, reused on context replay.
   No hand placement, learned priority, reference learner, noise-floor score, or H3 extra losses.
2. Enable the agreed asymmetric denoiser, independent p/g noise levels, production cascade and declared positive
   augmentation level. Pin exact source/configuration/launcher and test a nonzero update and resume.
3. Keep the P1-F mean-teacher recipe fixed for this P1-F-based baseline (faithful reconstruction and faithful TSP;
   no unnoticed beta-TSP amendment). Loss repair is a separate parked question. If another recipe is explicitly
   chosen, it must also be fixed unchanged for the later learned-chooser comparison.
4. Existing canonical p1 invoked without a launcher does NOT enable this experiment: factorised defaults off and
   faithful mean loss is set by the old guided launcher, not a new automatic baseline. A small explicit launcher
   calling the same p1 with declared config is sufficient; no new training framework is needed.
5. Read the selected checkpoint using the cascade. Measure the actual actor-facing joint consequences, gaze-free
   physical predictions, per-query glimpse/coarse consistency, real- versus generated-conditioning gaps, and
   reward/continuation marginals integrated over glimpses for fixed queries. Keep past-informative-glimpse ->
   belief -> future-prediction uptake as a standing reading; routing it only through Mamba remains unproven.
6. The next learned-chooser run must use the same recipe, budget and seed with the chooser as the moved variable,
   keeping episode and training-noise streams from shifting merely because chooser scoring consumes randomness.
   A frozen-checkpoint chooser evaluation alone does not measure learning benefit. One matched seed gives a useful
   within-seed comparison, not a general seed-level claim.

The baseline can be scientifically informative whichever way its results go: it tests the deployed structured
interface under broad unbiased query coverage and provides the needed control. A failure would not, by itself,
identify whether the structural change or removing guided coverage caused it. No promise that this architecture
fixes the previously measured physical consequence, death, or memory deficits.

## Literature checked

- [UniDiffuser](https://arxiv.org/html/2303.06555), §3.1: independent modality levels and marginal/conditional/joint
  sampling have precedent. This implementation's asymmetric mask and belief-only evidence route are adaptations,
  not an experiment reported there. Tied levels in the masked model do not inherit the paper's full joint-score
  guarantee.
- [Cascaded diffusion](https://arxiv.org/html/2106.15282v3), §§3.2-3.3/4.3: generated low-resolution sample followed
  by conditional high-resolution generation, with non-truncated conditioning augmentation, supports the sampling
  form. The paper also shows augmentation-dependent real/generated conditioning tradeoffs; .1 and three Euler
  passes are this project's choices, not validated transferable constants.
- [AMA](https://proceedings.mlr.press/v162/mavor-parker22a.html): supports investigating noise-aware exploration;
  it does not validate this bounded-logistic scale subtraction as exact reducible error.
