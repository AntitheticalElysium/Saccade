# Review of the guided-placement experiment

2026-10-30. Reviewed commit **d46471e8** (the files were committed while this review was underway). Canonical
`saccade/` code and the proposed experiment were not edited. This folder contains independent checks and their
outputs. No world-model optimizer steps or experimental fine-tunes were performed; the full-reader check fits
diagnostic classifiers only.

**Verdict:** the training/data implementation has sound matched-arm mechanics in the checked paths. The evaluation
and declared interpretations need correction before treating a pilot or final run as a separating experiment.
The strongest problems are demonstrated readout failures, insufficient negative-control coverage, and an incomplete
glimpse-only comparison. They do not establish that guided placement would fail.

## 1. P1: the glimpse measurements do not currently support the planned comparison

Sources: `evaluate.py:143-151,191-198,213-220,318-327`; `PLAN.md:65-73,84-87`.

I ran the actual reader-fitting/qualification functions using the full train-400 and full dev sets, with frozen
checkpoint-10 weights and guided fixations. Results are in `full_readers.json`.

| Instrument | Measured on real data | Declared requirement |
|---|---:|---:|
| Wood glimpse projection, 1,000 contexts | 0.92618 for a recorded rate of 1 | absolute discrepancy <= 0.05 |
| Drink glimpse projection, 1,000 contexts | 0.94369 for a recorded rate of 1 | absolute discrepancy <= 0.05 |
| Wood reader at window centre (7,5), index 68 | accuracy 0.98909 on 13,662 known-value dev rows | accuracy >= 0.99 |

Both projections fail the declared instrument tolerance. The code computes and reports them anyway; it never
applies the projection qualification test promised in the plan. An additional synthetic check confirms that even
a real projection of 0 against a recorded event rate of 1 is still reported as a usable glimpse projection.

Of the 1,000 wood contexts, **989 use centre 68**, whose classifier is correctly marked unqualified. The remaining
11 use centre 67. Consequently a reported wood glimpse classifier result would cover a small, atypical subset,
not the primary population. This is not evidence that wood information is absent: this particular reader failed
its predeclared test.

For tables, `reader_outcomes` returns immediately after reading the **periphery** token. There is no table glimpse
classifier or glimpse projection at all.

Smallest correction: independently qualify the instruments needed for the declared population, propagate their
support/qualification masks to every reading and paired comparison, and mark unsupported comparisons unmeasured.
Do not lower the tolerances to rescue these measurements after seeing results.

## 2. P1: the hallucination control can pass despite complete failure on rare negative attempts

Sources: `evaluate.py:224-247,375-400`; `PLAN.md:74-75,84-85`.

Hallucinations are checked on 1,000 random contexts and divided by **all unchanged rows at a HUD cell**. They are
not checked specifically on failed attempts of the type the intervention targets.

For the actual selected random rows:

- 18 are awake DO actions facing water;
- only **one** is an unchanged/failed drinking attempt;
- the drink false-change denominator is **941** unchanged rows.

Making every failed drinking attempt in this control wrong would increase the reported aggregate false-change
rate by just **1/941 = 0.001063**, comfortably inside the permitted +0.01. The full dev set contains **141 unchanged
drinking attempts among 4,830 awake DO/water attempts**. Thus the data exist; the selected control discards almost
all of the relevant negative evidence. See `semantic_checks.json`.

Smallest correction: include the relevant failed-attempt strata explicitly, with event-specific denominators and
paired uncertainty, alongside the random-population diagnostic. For genuinely stochastic events, disagreement
with one recorded realization is not automatically a hallucination: a correct Bernoulli(p) generator still emits
an event with probability p on histories whose independently recorded outcome happened to be negative.

## 3. P1: the current route labels cannot by themselves identify a glimpse-only learning effect

Sources: `evaluate.py:176-220,301-327,389-407`; `PLAN.md:80-87`.

The `field` and `f_production` quantities on **both** routes project periphery tokens. The routes change the entire
fixation history and target fixation, not the output being projected. A gain on route 2 but not route 1 therefore
shows dependence on fixation/conditioning; it does not by itself show that only the glimpse output learned the
consequence or that learning failed to transfer between output representations.

There are separate actual-glimpse quantities, but finding 1 shows why they cannot yet cover the intended wood/table
comparison. Define the glimpse-only reading using qualified actual glimpse outputs and clearly separate it from
periphery predictions under guided conditioning. The two-arm training comparison can remain unchanged.

## 4. P2: periphery reader qualification and unknown-value support are recorded but not enforced

Sources: `evaluate.py:126-132,199-201,232-239`.

A synthetic uninformative reader scores **50%** in qualification; `reader_outcomes` nevertheless emits its production
success metrics. The periphery path has no qualification mask.

For the actual checkpoint this is not a broad present-day periphery-reader failure: health, drink and wood have
100% dev accuracy. Sapling has 100% on known values, but **five dev rows contain value 3, absent from its train-400
reader's support**. These are reported as unknown in qualification, then not excluded consistently downstream.
Unknown glimpse values similarly need row-level masks rather than a window-wide qualified flag alone.

Smallest correction: carry a reader-qualified/supported mask into success, failure, hallucination and difference
estimates, and report excluded counts.

## 5. P2: the declared null and positive rules need statistical/measurement precision

Source: `PLAN.md:80-91`; paired evaluation at `evaluate.py:332-339,430-437`.

"Both effects below the minimal effect" is not enough to claim that placement changes learning by less than that
effect. The uncertainty interval must exclude a benefit of that size; if claiming a small effect in either direction,
the interval must lie inside both bounds. Otherwise the result is inconclusive.

The numeric minimal effects are defined in **field-projection units**, while the primary quantity also names
**reader success probability**. State explicitly which metric must pass, whether both must pass, and what minimum
effect applies to each. A projection delta of 0.2 is not automatically a 20-percentage-point change in event
probability. One training seed and evaluation-episode SEs remain provisional as already acknowledged in the plan.

## 6. P2, small: per-class coverage counts a different simultaneous consequence as a hit

Sources: `placement_map.py:125-136`; aggregate training log at `finetune.py:61-71`.

The per-class manipulation predictions reuse `tg`, the union of all five target masks. A frame with a table event
can therefore count as a table hit because the crop covered a simultaneous health consequence. Independently
recomputing coverage at each class's own cells gives:

| Class | Reported guided coverage | Actual class-cell guided coverage |
|---|---:|---:|
| Drink | 0.56122 | 0.56122 |
| Wood | 0.56129 | 0.56122 |
| Sapling | 0.55353 | 0.54723 |
| Table | 0.58618 | 0.57759 |
| Zombie hit | 0.41363 | 0.40934 |

The intervention still provides a substantial exposure increase; this numerical correction does not overturn that.
Use class-specific masks for class-specific claims, and retain per-class actual-run coverage rather than only a
union aggregate.

## What passed

- Compared **16,384** emitted records against canonical `D.Streams`: random-arm records matched exactly; guided
  records differed only in fixation, with identical episode/time order and RNG state. Guided-stream save/load
  reproduced the next records exactly.
- GPU forward/backward on the actual checkpoint, using streams with **five verified guided fixation changes**:
  all **93** denoiser parameter tensors received finite gradients, no other module received gradients, frozen
  tensors stayed identical, and post-forward/backward RNG states matched between arms. Adam moment loading passed.
- New `encode_with` matched canonical `S.encode` exactly on three episodes for p/g/v/bp/fixation/previous action.
- Both edits to the historical sampler helpers preserve their pre-existing outputs exactly when `keep=True` is
  enabled, under identical draws (two wood contexts and two random contexts).
- The fixed monitor preserved CUDA RNG state in the bounded check.
- The committed evaluator completed end to end on 30 dev / 30 reader-training episodes, including generation,
  class losses and the 5,000-tuple entity-count diagnostic. Results are in `evaluation_smoke/`.
- Reused canonical stream/resume-validation/reward tests: **3 passed, 11 deselected**.

These checks did not replay a full 1,500-update fine-tune, test optimizer-step resume bitwise, or demonstrate any
benefit of guided placement. The experiment remains unrun by this reviewer.

## Reproduce this review

Run the modules in this directory: `check_cpu`, `check_semantics`, `check_gpu`, `check_full_readers`. GPU modules
need host CUDA access. The full-reader check fits diagnostic readouts, not the world model. The end-to-end smoke:

```
.venv/bin/python -m artifacts.experiments.20261030_fovea_placement.evaluate \
  artifacts/experiments/20261030_fovea_placement_review/evaluation_smoke \
  --episodes=30 base=artifacts/saccade_m0/p1_world1/ckpt_10.pt
```

The exact source/checkpoint identities are in `manifest.json`.
