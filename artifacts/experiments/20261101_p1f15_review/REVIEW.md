# P1-F1.5 launcher and stage-2 cache audit

2026-11-01. Source through 7d14957f (cache 83a60fac, GPU results 87f8ae96, launcher 3692b36a/7d14957f).
`checks.json` pins all inspected sources; Claude is building/testing in parallel. This review does not edit the
implementation or launch training. Other generation-regression/repair work remains on hold.

## Verdict

The inspected cache and launcher implement the intended uniform-fixation architectural baseline. No additional
scientific design decision is needed. CPU checks and the saved cache GPU evidence support using this implementation.
The actual new launcher's GPU preflight has now finished: finite 25-update run, exact weights after resume,
identity refusals, and successful 256-step checkpoint/monitor memory check. No training-code blocker found.
The endpoint list should also be committed before launch (see section 4). Cascade evaluator implementation can
be completed during P1.

## 1. The cache has the correct scope and dependency structure

`saccade/model.py:540-570` first samples p/v. It then creates one conditioning-augmented pc/vc at sigma_p=.1.
The FIRST glimpse-stage evaluation computes all tokens and retains the physical spatial keys/values at each layer;
later glimpse evaluations use them through `Denoiser.glimpse_step` (`model.py:432-452`). It does not incorrectly reuse
keys from an earlier physical diffusion evaluation, whose inputs/noise level differ.

- Physical tokens never read glimpse tokens. Fixed pc/vc, action, memory, physical sigma and past temporal context
  therefore give fixed physical hidden features at EVERY layer, including layers after temporal attention.
- Kept spatial K/V are inserted in their original key order: 81 periphery, 9 current glimpse, lighting and memory.
- Temporal attention slices the glimpse token rows of the existing history cache. It neither substitutes physical
  rows nor advances the frame position during a glimpse denoising step.
- The kept list is local to one cascade call; it is rebuilt for the next generated frame. Sampling does not commit
  history; the finished percept still enters through one `context_pass`.
- No detach/no_grad was added to the cache path. Glimpse loss gradients can still reach physical features and
  conditioning, relevant to later P2 training through sampled trajectories.
- P1 training uses `Denoiser.forward`, not the sampling cache. This optimization speeds generation/readings/later
  imagination, not overnight P1 training. The factorized training cost remains approximately 18-21% above joint.

### Independent checks

Complete CPU suite: **52 passed, 5 GPU skips, 16.58 s**. In addition, `checks.py` loads the exact uncached module
from a4f2c2a2, uses the full 256-wide/8-layer model with nonzero modulation/output weights, and compares actual
complete cascade calls and their backward paths:

| Check | Result |
|---|---|
| Empty and full temporal history: complete sampled p/g/v | Bitwise equal on these CPU cases |
| Glimpse-loss parameter gradients, 93 parameter tensors | Max abs difference 4.66e-10; relative L2 <8.5e-9 |
| Glimpse-loss gradient to memory | Max abs difference <1.5e-12; nonzero in both paths |
| Glimpse-loss gradient to physical input projection | Nonzero; not cut by caching |
| Historical context before sampling | Equal |
| Four successive samples/commits with an episode reset | Equal outputs; frame counts 11,12,1,2 |

These are mechanical equivalence checks, not evidence a trained world will generate correct consequences.

### Saved GPU evidence checked

`20261101_factorised_denoiser/checks.json` cache section is pinned to the current model source
94ccc8ec06fc66aa03851bc3df9d24500f19dcf5bc13296bf2c01cfb6d6475dc and the actual uncached source
f769fedfadc17a13f3c54ec71d3330b01b875de9354d77826af1c68103edf034. Its recorded comparisons show:

- Factorized training terms, gradients and one AdamW step identical, max difference 0; disabled joint path also
  rechecked against 60b98881, identical.
- Context caches equal; sampled p/v bitwise equal under common draws on the switched-on P1-F checkpoint weights.
- Cached versus uncached glimpse max differences .00555-.01047 in bf16; sample std about .462. The recorded FP32
  diagnostic is ~7e-7. This is numerical equivalence within measured precision, NOT bitwise GPU glimpse identity.
- At 64 streams, joint 87.24 ms; uncached cascade 192.06 ms; cached cascade 139.18 ms. About **27.5% less cascade
  sampling time**, still approximately 1.6 times joint time.

Different matrix shapes can produce different floating-point answers; PyTorch explicitly documents backend-dependent
[SDPA numerical results](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html).
That supports qualifying the bf16 differences as consistent with rounding, not asserting bitwise equivalence or
assuming no semantic effect on every thresholded readout. Keep this same optimized sampler in both future arms.

## 2. The launcher uses the right recipe and actual training function

`train_p1f15.py` sets exactly three config values: faithful mean loss, factorised=True and conditioning sigma .1.
It compares the rest with P1 world 1's checkpoint config, uses world seed 1, and calls `TR.p1` directly. There is no
guided-stream replacement and no pretrained weights are loaded into the learner. The historical checkpoint supplies
configuration/identity only. No beta-TSP key, priority learner, reference/floor objective, encoder freeze or Mamba
freeze has slipped in.

The identity pins source/corpus/target hashes, launcher, historical control hash, Mamba deterministic mode and the
allocator setting. Config is saved in each checkpoint and checked by native resume validation. The allocator default
is set before importing torch. `MAMBA_DETERMINISTIC=1` is required; the installed mamba_ssm source actually reads it
for deterministic configuration selection and reductions. This is an explicit numerical-mode change from historical
default/autotuned runs; carry it unchanged into the future chooser comparison.

Independent CPU wiring checks used the real launcher with only the expensive `TR.p1` call replaced by a stub:
config-minus-declared-changes matches the actual historical checkpoint, faithful TSP/reconstruction and no guided
setting confirmed, correct arguments into native p1 confirmed, repeated identity accepted and altered identity
rejected. This is a wiring/identity check, not a substitute for GPU training/resume.

## 3. Resume evidence: distinguish parameter equality from full-state bitwise equality

I additionally compared Claude's preflight checkpoints for straight_a, straight_b and resumed, beyond its model-only
maximum-difference check. Each comparison covers **888 tensor leaves and 8,813 other leaves** across model,
optimizer, carry, prefix-belief cache, stream state, counters, RNG, config and seed (`state_checks.json`).

All model parameters, carry/cache, RNG, stream state and counters match exactly. Strict full-state equality is
**false**: four optimizer-moment tensors differ in each comparison, including straight_a versus straight_b. Largest
first-moment difference 2.27e-13, second-moment difference 2.71e-20. The mapped parameters are `pixels.cell.weight`
and `tsp.cell.weight` (`optimizer_indices.json`). The resumed comparison is within this repeated-run scale.

The strict equality assertion in `state_checks.py` fails on these recorded differences. Preserve that
finding rather than call the entire optimizer state bitwise identical. It does not show a resume-specific failure:
the same tiny differences occur without interruption, while the actual weights and all history/data/RNG state are
equal. Mamba deterministic mode alone is not a claim of global bitwise deterministic execution for every operation.

At first inspection the original launcher preflight had run out of GPU memory; 7d14957f adds expandable segments and
tests the 256-step phase with checkpoint diagnostics and monitors. The restarted 25-update launcher log is finite,
update-25 time 1.715 s, peak allocated 4.179 GiB. The rest of that GPU preflight was still running when this paragraph
was drafted; its completed result is below.

### Completed GPU preflight, independently read at closure

`20261101_p1f15/checks.json`: 25-update launcher losses finite; model maximum difference is 0 between straight
repeats and straight/resumed; counters equal. Native validation refuses P1-F's checkpoint under this config and
this checkpoint without factorised; launcher refuses another identity. Three 256-step updates completed with
all three checkpoints, 2,000-window monitors and encoder diagnostics. Peak allocated **4.2331 GiB**, reserved
**4.6406 GiB**. The saved launcher and four core source hashes match current files exactly; deterministic mode and
expandable segments recorded. No full overnight training was launched by this review. This is a successful bounded
preflight, not a guarantee about every future GPU allocation or about scientific success.

## 4. Two obligations remain distinct from the cache

1. **Fix endpoint definitions now, not after the run.** PLAN lines 34-36 currently defer the reading plan until after
   training and call the readings candidates. Canonical TEST_SPEC already fixes S1; retain that battery and name
   the existing consequence/HUD, per-query consistency and past-informative-glimpse-to-belief readings as required.
   Keep the existing checkpoint rule. This is a small protocol clarification, not a new search over designs or
   thresholds. Evaluator code can be routed/tested during P1; the scientific questions and panels should be fixed
   before seeing the new learning curve/results.
2. **Use the cascade before any new-world generation reading.** Current S1 and handwritten sampler factorials still
   bypass it. Routing remains unimplemented in the inspected source. No old joint evaluation should launch
   automatically against P1-F1.5 until adapted/tested. The adaptive choose hook's clean/augmented input mismatch
   also remains; it is not exercised by this uniform baseline and can wait for the learned chooser.

Against historical P1-F, both fixation coverage and generator change, so that comparison stays descriptive.
This run's scientific role is the first trained factorized baseline and the future learned-chooser control.
The cache is a sound implementation optimization within that architecture, not a proposed repair for the earlier
consequence-generation failures. No claim of learned fixation, decision value or solved regression is made here.
