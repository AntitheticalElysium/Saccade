# Independent review: determinant curves, fine-route reanalysis, determinant routes

2026-11-06. Review of commits `1a9ec5a7`, `c81d9ce8`, and proposed experiment 3 at `fe8d8b2f`.
The reviewed files were left untouched. No experiment-3 generation or training was launched.
New work here is CPU-only reanalysis of saved outputs and checks of the proposed verdict functions.
`CHECKS.json` records source hashes, all numerical checks below, and the matched reader fits.

**Recommendation: retain experiment 2 as useful evidence; amend the interpretations in the fine-route review;
do not launch experiment 3 with its current automatic localization verdicts.** Its paired simulator bank and
four-way input interventions are useful. The problem is that several distinct outcomes currently receive an
unjustified causal label. Fixing those labels and preserving the relevant tensors is preferable to another
large diagnostic battery. No architecture repair is selected by this review.

## 1. What the completed evidence establishes

I independently recomputed all six determinant-curve point estimates from `readings/raw.npz` and the dev labels.
They match `curves.json` to 1e-12. These are one-step generated futures from real histories, 16 sampler steps,
the fixed evaluation gaze, and one trained world seed. The contrasts are between natural strata, rather than
randomized edits of a single determinant.

| Contrast | Generated event rates, high / low stratum | Recorded rates | Fraction of recorded contrast reproduced |
|---|---:|---:|---:|
| Wake: energy 9 / 8-fresh | .5383 / .5173 | 1 / .0125 | .0213 |
| Damage: ready / cooling, awake and safe | .1418 / .0693 | .321 / .005 | .2294 |
| Death: low / safe health, ready | .0905 / .0013 | .335 / .001 | .2672 |
| Damage asleep: ready / cooling | .3812 / .3027 | 1 / .0050 | .0789 |
| Cow leaves faced cell: lethal / nonlethal hit | .7453 / .6438 | .9988 / .3813 | .1645 |
| Zombie leaves faced cell: lethal / nonlethal hit | .5885 / .4598 | .979 / .205 | .1663 |

All satisfy the declared `T < 1/3` BLIND criterion. That is a useful operational label, **not zero determinant
sensitivity**: .142 versus .069 is a real difference, albeit much too small. The two mob metrics measure departure
from the faced cell, not death or identity disappearance on their own. Confounding between natural strata still
limits causal claims about the hidden determinants.

### The false wake/death events really are drawn

The report's head-threshold precision is not the same as agreement of the entire predictive distribution. I also
summed the head's probability mass on futures without the corresponding generated-frame event:

| Population / event | Mean head probability | Generated-frame event rate | Fraction of head probability mass without frame event |
|---|---:|---:|---:|
| Asleep, energy <= 8, wake not unlocked: wake unlock | .331895 | .421009 awake | .00233% |
| Adjacent-zombie population: death | .085127 | .085113 health 0 | .02717% |
| Adjacent-zombie population: negative reward | .162986 | .171027 health drop | 4.0113% |

Thus a head-only account cannot explain the wake/death failures: the generated periphery itself changes state.
The reported sleep sprite/map coherence check strengthens the wake finding. Do not generalize this to perfect
heads: the wake head under-credits some drawn awakenings; damage has a measurable disagreement; the head still
architecturally receives belief as well as the generated percept. Agreement here does not prove that the head
causally reads *only* the frame.

The important new diagnosis is **failure to preserve/condition on a known state**, not merely rare reward
classification. Below the wake threshold, the world frequently redraws the whole scene awake. Once damage is
drawn, much of the health arithmetic is correct; drawing damage at the appropriate time is a separate failure.
The exact failed route is not identified by these natural-stratum curves.

### Exposure and compositionality: useful, but not exclusive explanations

The pooled Spearman correlation is .904762 across 27 eligible `(item, count)` transitions, reproducing the reported
.91. Within item: coal .829 (6 steps), iron .800 (4), wood .714 (8), stone .500 (9). This is consistent with
exposure-sensitive learning, not proof that the model learns each item independently or that it cannot transfer.
Exposure correlates with item difficulty, count, and state distribution.

The wood/stone-to-coal digit reader's .9345 accuracy is meaningful: the held-out coal majority baseline is .4250.
Iron transfer is .9970 against majority .7365. The cross-item increment directions align at **matching starting
digits**; that is not one identical addition vector for every starting digit. These observations rule out simple
clean-token digit aliasing on the tested data. They do not rule out an inconvenient geometry, small target
differences under noise, conditioning failure, or later loss/inaccessibility. Replace “representation ruled out”
and “generator learns each item separately” with these narrower findings.

## 2. Reanalysis of the fine route: signal survives, but usability remains open

Claude's paired analysis is valid and useful. Comparing a scene with its own counterfactual empty scene removes
background variation. It is a different readout problem from recognizing a single memory. Our original reader
was also three-class, whereas Claude's zombie/cow result is binary. To avoid that mismatch I refitted the same
**binary** task in both modes, using the original 200 fit / 50 held-out background split, fit-only standardization,
and logistic C=1. No world parameters or generated samples changed.

| Stage | Zombie vs cow from one state | Same task with counterfactual empty reference |
|---|---:|---:|
| Raw fine tokens | 98% | 100% |
| Percept embedding | 81% | 100% |
| After-action belief | 61% | 100% |
| Projected memory | 56% | 100% |

Absolute zombie-vs-empty accuracy likewise falls: 100%, 77%, 57%, 52%. These are finite readers, **not information
retention percentages or optimal decoding limits**. The single-state reader may be inadequate; the paired reader
has extra counterfactual conditioning unavailable in that exact form to the deployed model. The denoiser does have
other history inputs, so single-memory readability is not its full decoding ceiling either.

The paired ranking check is exactly invariant to subtracting the empty reference: `(z-empty)·u > (cow-empty)·u`
iff `z·u > cow·u`. Perfect within-scene ranking establishes a consistent content-specific perturbation, rather
than a globally usable classification threshold. Both findings can hold simultaneously.

Consequently:

- The earlier weak unpaired readout must not be presented as erasure. Claude is right to challenge that reading.
- “Nothing is erased” is too broad: perfect classification of one contrast does not establish preservation of
  all fine detail. The tested distinction survives under paired conditioning.
- The norm decomposition is sound: raw fine change 5.57 -> fused 1.28 -> embedding .38, versus coarse embedding
  change 5.27; coarse has a direct projection route as well as fusion, fine only fusion. The largest **amplitude
  attenuation** is before Mamba. Norms in different learned spaces are not measures of lost information or native
  importance. A gain can be inverted downstream; finite-reader access also worsens after the embedding here.
- These data do not establish the embedding as the unique causal culprit, and do not justify a repair there yet.
- The generated health reread is a useful correction: memory-only coarse zombie evidence really draws some
  health-0 frames (~4%), while the visible-cache version draws many more local zombies. That is a route behavior
  on this constructed bank, not an architecture-wide law “cache = map; memory = HUD.”
- This daytime cue-conflict experiment still cannot settle natural fine necessity versus rational redundancy.
  That limitation was already explicit in our report. No new candidate search is launched in this review.

## 3. Experiment 3: changes required before its verdicts are trustworthy

The simulator-pair checks, shared random numbers, same-prefix construction, action-edit correction, and working
wood comparison are sensible. Keep them. The following issues are substantive, rather than cosmetic.

### A. An actual false “NOT AT INPUT” verdict

`routes.py:374-382` tests memory and **consequence-location** cache readability, ignoring the determinant-location
cache. The existing energy smoke already reports:

```
s6_det_0.1   accuracy 1.00  READABLE
s6_cons_0.1  accuracy 0.50  ABSENT
locus       NOT AT INPUT: s2
```

This is a logical contradiction in the verdict function, not an interpretation of the tiny smoke cohort. Energy
can be present at its own cache location and distributed to consequence locations by subsequent spatial attention.
Further, `last_kv` averages over selected tokens (`routes.py:120-122`), and `s7` averages consequence states. A
failed reader of these means does not establish absence from the actual input/state tensor. A CPU counterexample
in `CHECKS.json` is perfectly readable before averaging and exactly unreadable afterward.

**Minimum amendment:** preserve location-resolved determinant and consequence K/V, include relevant lighting and
memory entries where appropriate, and use both determinant-site and consequence-site availability. Failed finite
probes should read “not recovered by this probe,” not “not at input.” Do not name the first sub-90% readout as a
causal loss site. Saving the relevant raw tensors once avoids another generation run if a reader is questioned.

### B. DO readability is not “coal event binding” or an addition operation

DO versus NOOP on identical images is a clean functional action intervention. But the probe label for counts is
now action identity. Action is added to the conditioning of **every denoiser block** (`saccade/model.py:390-399`
and `Block.forward`), not just the consequence computation. A final coal-token state can reveal DO perfectly
without having computed “coal collected,” or without binding that event to the coal counter.

Therefore `routes.py:385-392` cannot distinguish BINDING from OPERATION; `s7 READABLE` plus a wrong output also
does not localize the fault to the output mapping. The same problem affects global sleep labels read from a mean
map residual: semantic state information may be present without the particular computation being performed.

**Minimum amendment:** keep action-route effects and layer readability as descriptive findings; remove the causal
OPERATION/BINDING/OUTPUT verdicts. If those stronger distinctions are essential, add a semantic control that holds
DO fixed while changing whether collection is possible, with a coherent history. Merely adding another action
probe will not resolve it. The conservative option requires no new generation conditions.

### C. A small correct diagonal contrast does not mean neither route is used

`route` (`routes.py:300-313`) returns NONE before interpreting crossed conditions whenever the diagonal contrast
is small. The checked input `E00=0, E10=1, E01=1, E11=0`, true contrast 1, returns NONE although both single-route
swaps change the output by 1. Routes can interact, cancel, or affect the output in the wrong direction. NONE is
acceptable only as “no adequate *correct diagonal contrast*,” not as “unused route.”

**Minimum amendment:** always report all four cells, cache/action effects at both memory settings, memory effects
at both cache/action settings, and their interaction; flag reversed responses and unresolved results. Use the
reverse contrasts explicitly for necessity. Do not choose a repair from small diagonal N alone. Threshold labels
must not hide confidence intervals that straddle the proposed boundaries.

### D. The hidden-state “ceiling” is neither a certified ceiling nor strictly observable

`history_ceiling` (`routes.py:316-342`) uses simulator mob-slot identity across the entire active lifetime, not
merely visible contiguous history. Among the saved 3,600 hit histories, 3,269 have an invisible interval in the
tracked slot's past, and **47 actually count hits before such an interval**. The model is not given the hidden
identity linkage that justifies attaching those old hits to the current mob.

The readiness reference attributes any health drop while a zombie is adjacent to that zombie. Other zombies,
arrows, intrinsic damage and recovery can invalidate that inference. Neither hand rule is an information-theoretic
upper bound on observable-history performance. A low finite linear readout is not proof the belief failed to
infer a state; a high readout may reflect current weapon/kind or other correlates, rather than retained mob health.

**Minimum amendment:** call these reference heuristics; restrict them to observable associations if claiming that
property. Drop BELIEF-LIMITED / AVAILABLE inference-versus-use conclusions based solely on the AP gap. If retaining
a memory-inference claim, compare with a current-percept/history control and report relevant strata and uncertainty.
Preserve the disclosure that full Part B values were already seen during smoke; they are not fresh predeclared
confirmatory outcomes of a later unchanged launch.

### E. Statistical and execution details to fix or explicitly scope

- Bootstrap by **episode**, not pair (`routes.py:294-297`). Before simulator truth exclusions, the source selector
  gives 240 sleep pairs from 188 episodes, 200 energy from 200, coal 200 from 127, wood 200 from 104. Repeated
  episodes share backgrounds/history and are not independent pairs.
- Compare coal/wood within starting-count bands: source coal counts are 140 at 1, 60 at 2, zero at 3; wood is
  107, 89, 4. Pooled comparisons do not cleanly isolate an item-specific operation.
- Enforce the declared random-label-control criterion. Currently it is printed but never gates the READABLE
  class (`routes.py:272-291`). A bad control invalidates that reader's localization evidence.
- Keep a same-input sham for belief/cache/generation, not just the periphery token check at `routes.py:197-199`.
  Sleep/energy intentionally replace the recorded action with NOOP, so their natural-member belief need not equal
  the original encoded belief. Validate the **matching-input** baseline; do not wrongly assert equality to a
  different recorded-action belief. The smoke's ~.52 relative belief difference for those pairs is not by itself
  a Mamba bug. Count differences also need an explicit same-input precision tolerance.
- Preserve fitted reader parameters and raw generated periphery/lighting (and generation seeds/config/source
  hashes), not just decoded labels. A perfect real-frame reader does not certify arbitrary generated vectors.
- Corrupting every context frame/group to .67 is one controlled stress level, not the full independent per-frame,
  per-group training-noise distribution. Label it that way.
- Each edited member may be plausible on its own, but crossed cache/memory states can be inconsistent. Do not
  call the joint interventions generally in-distribution; report that limitation explicitly.
- Add an explicit **unresolved** outcome. Four-way input interventions establish effects of those routes under
  those swaps. Observational layer probes do not guarantee a unique faulty layer or causal computation, especially
  when the intact model never reliably performs the target function to begin with.

## 4. A bounded revised deliverable

No need to expand this into many more experiments. The existing bank can support a useful, honest first result:

1. Does changing the actual determinant through cache/action or memory change the generated event, including
   interactions and wrong-direction changes?
2. Is the determinant recoverable from the actual inputs and relevant location-resolved states by the declared
   readers, with controls?
3. What remains unresolved rather than forced into a causal label?

That narrows the architecture question without claiming it has identified an exact repair. The current plan's
promise that every possible result selects projection, Mamba, binding, operation, or inference is too strong.
The interpretation changes should be made before generation and the user should decide whether the narrower
answer is worth the run. Experiment 3 remains unlaunched by this review.

## Reproduction and literature

CPU review checks (uses the temporary dependency directory already installed for these readers; no shared venv
dependency changes):

```sh
env PYTHONPATH=/tmp/saccade-mamba-reader-deps OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m artifacts.experiments.20261106_determinant_review.checks
```

New matched fits are post-hoc checks of the competing **reader interpretations**, not efficacy evidence from a
new world or a repair. Six raw contrast assertions, the actual smoke verdict contradiction, the route-interaction
counterexample, and raw/pooled-tensor counterexample all pass.

- [Heimersheim & Nanda, 2024](https://arxiv.org/html/2404.15255v1): intervention direction, sufficiency versus
  necessity, interactions, and distribution-specific scope. Supports reporting the whole factorial, not treating
  no correct diagonal effect as no route use.
- [Zhang & Nanda, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/06a52a54c8ee03cd86771136bc91eb1f-Abstract-Conference.html): localization depends on corruption and metric choices.
- [Elazar et al., 2021](https://aclanthology.org/2021.tacl-1.10/): predictive probes and native task use are distinct.
- [Hewitt & Liang, 2019](https://aclanthology.org/D19-1275/): reader performance needs control tasks and attention
  to what the reader can learn itself.
