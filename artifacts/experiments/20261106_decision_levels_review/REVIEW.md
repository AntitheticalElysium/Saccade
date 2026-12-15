# Independent review of Claude's live decision-level experiments

2026-11-06. Review of commits 929bb069, 8dda93b8 and 79953122 and the uncommitted
`analyse_t3.py`. CPU-only independent checks; no GPU work launched, no jobs stopped,
no changes to the live experiment or canonical Saccade code. T3 efficacy is pending.

## Decision in plain language

The high-noise **training** intervention is a reasonable candidate to test. Its
implementation passes the checks below. There is no established safe training
repair yet. Increasing the **sampling** start has a measured benefit on false
waking, but worsens correct waking after an attack and does not teach the energy
rule. It must not be promoted as the world-model repair.

```
real history / belief / action + noisy next-frame input
                       |
                 denoiser estimate
                       |
                  sampler -> frame -> reward/death

More high-noise training: tests whether context learns to decide the outcome.
Higher sampling start:    changes the already learned field's trajectory.
Neither operation alone guarantees that the deciding rule is learned.
```

## Verified mechanics and exposure

`checks.py` independently exercised Sigma on CPU. All arms consume the same global
Torch RNG for the original physical/glimpse draws; the extra band uses its own
generator. Glimpse sigma values match bitwise. F changes only targets whose
preceding state is asleep. Testing 128 permuted episodes reproduced 41,840
previous-state flags exactly, including reset handling. The running C script
hash matches its identity record. H's smoke and C's first update have identical
grounding, reward, continuation and noise terms; G1 differs as intended.

`exposure.py` replays the exact saved episode-stream/RNG state for all 750 updates
with the canonical Streams.next, replacing only image gathering with label
indexing. Controller.prepare changes fixation coordinates but not this stream's
episode order, time indices or RNG. No pixels, encoders or GPU are evaluated.

| Quantity | Exact count / expected count |
|---|---:|
| Emitted new frames | 3,072,000 |
| Transitions, excluding reset frames | 3,062,334 |
| Transitions starting asleep | 564,758 |
| Starting asleep at energy >= 9 | 19,663 |
| Of those, successor is awake | 19,663 |
| Starting asleep below 9 | 545,095 |
| Of those, successor is awake | 9,333 |
| Energy-9 examples at sigma > 10, C | 239 expected |
| Energy-9 examples at sigma > 10, H | 5,095 expected |
| Energy-9 examples at sigma > 10, F | 15,778 expected |

The last three entries are distributional expectations, **not saved CUDA draw
counts**. The probabilities are 1.2156%, 25.9117% and 80.2431%, respectively.
F provides about **3.10 times** H's energy-9 high-noise exposure, not 2.7 times.
There are 5,623 unique source episodes with energy-9 examples in this continuation.
The test is substantial; a null cannot simply be described as barely encountering
the rule. It remains a short fine-tune from an already optimized model with a
frozen encoder, not a proof of learnability/non-learnability in general.

## Frozen results: what has and has not been established

1. **Size alone does not determine reliance on the noisy target.** The selected
   64 successful quiet movement pairs generate the correct member in 100% of draws
   at both starts. Their network reliance crossing is 0.85 versus the equal-prior
   two-point ideal's 9.9. This refutes the declared size-only hypothesis on this
   control. It is not a global movement accuracy measurement. The ideal baseline
   ignores the actual conditioning; its mismatch does not measure a defective
   conditional posterior.
2. **The reported mean sleep reliance hides a large asymmetry.** Independently
   recomputed from t1.pt: at sigma 5 it is 0.842 for the asleep member and 0.010 for
   the awake member. Their mean is 0.426. Energy members are both near 0.904.
   Thus a single family crossing is not a calibrated estimate of each state's
   context confidence. A learned-context explanation is plausible, not an
   independently measured confidence decomposition.
3. **Higher-start generation does not repair the deciding rules.** All six
   original BLIND verdicts survive the natural determinant-curve rerun. Energy
   contrast T changes 0.02 -> 0.04; cooldown 0.23 -> 0.24; lethality 0.27 -> 0.22;
   sleep-attack 0.08 -> 0.04; cow/zombie kills 0.16/0.17 -> 0.20/0.20.
4. **A concrete harm accompanies reduced false waking.** For an asleep agent
   struck by a ready zombie, true damage/waking are both 100%. Prefix-20 changes
   generated damage 43% -> 18% and waking 63% -> 23%. Better persistence can be a
   sleep trap. The energy-9 wake rate also falls to about 15% on the natural curves.
5. **A first-call projection is not an event probability or a context-only
   oracle.** Agreement between its mean and generated event rates is useful
   predictive evidence. At finite sigma the estimate can still depend on its
   noisy input. Use event readers on final samples for the repair decision.

## Corrections needed in the interpretation/readout

These do not require touching a running trainer.

- `analyse_t3.py:60-61` has a concrete bound error: it reports "within 15 pp"
  whenever the lower interval end exceeds -0.15, even if the whole interval is a
  large harmful increase. For synthetic [0.30, 0.50], the code returns "within
  15 pp". Both ends must lie within the bound to claim equivalence. This is tested
  and retained in READOUT.json; it is not an observed arm result.
- Add the paired **difference of energy contrasts**:
  `(wake9_H-wake8_H) - (wake9_C-wake8_C)` and F versus C, clustered by episode.
  Separate arm thresholds and a difference in wake-at-9 alone are not this
  treatment effect. `readout.py` supplies it without altering Claude's artifacts.
- A null in all arms refutes these particular 750-update interventions. It does
  **not** establish a routing/capacity limit. Frozen perception, the chosen
  optimizer state/LR/budget, incomplete endpoint coverage and interference remain
  possible explanations. Remove the routing/capacity verdict from an automatic
  negative conclusion.
- An H effect is evidence for the **combined intervention**. Diffusion forcing
  uses each noisy frame as later context, so H/F change target noise and history
  corruption. They do not isolate target-noise allocation from route reliance.
- F beating H is not uniquely "natural exposure is too thin": F concentrates
  more high-noise examples on sleep and changes/corrupts fewer other frames. F
  also uses simulator labels. It is a diagnostic, not an endogenous Saccade recipe.
- Training improvement and finite-start mismatch are not exclusive hypotheses.
  A changed learned field can improve generation from the same approximate
  Gaussian start. The H-start prediction of immunity to training is too strong.
- A 33-point contrast is meaningful **partial rule sensitivity**, not a complete
  repair of a 100-point deterministic contrast. Report wake-at-8, wake-at-9 and
  awake persistence separately. Source-episode intervals do not quantify
  training-seed variability.

## What would justify the overnight candidate

Keep the declared thresholds; do not select by attractive loss curves.

| T3 outcome | Warranted decision |
|---|---|
| H gains a positive paired energy contrast over C, with correct direction and tolerable control costs | High-noise allocation is a demonstrated local training lever; candidate for a from-scratch arm, not guaranteed success. |
| Only F gains | The rule is learnable under targeted allocation at this representation; a generic label-free recipe is still not validated. |
| C gains similarly | Extra training / the common continuation changes matter; no unique high-noise attribution. |
| All fail | Do not launch another noise-allocation run as a demonstrated repair, and do not conclude the architecture cannot route the rule. |

Before declaring a positive arm safe, the existing natural **energy-9 wake and
asleep-ready-attack** readings must be checked on it, because the higher-start
result already demonstrates a concrete tradeoff there. T3's narrow evaluation
does not include attacks, deaths, kills, glimpse utility or trajectories. Good
wood/sleep/monitor results cannot stand in for those. No such extra GPU job has
been launched or queued by this review.

For the original broad Saccade objective: these rules primarily depend on coarse
state/history. Their repair would improve the predictive substrate on which
fovea use can be tested. It would not establish incremental value of fine vision,
repair hidden-state inference automatically, or train P2 self-feeding.

## Primary-source cross-check

- [Kingma and Gao, diffusion objectives](https://arxiv.org/html/2303.00848v3),
  section 3.3: noise sampling and loss weighting must be distinguished. Importance
  resampling preserves an objective only with its compensating weight. H/F do not
  compensate and intentionally change training emphasis. No paper theorem says
  that doing so must recover these conditional rules at this finite budget.
- [Lin et al., terminal SNR](https://arxiv.org/html/2305.08891v2): supports the
  general concern about residual training signal at an inference pure-noise start.
  It does not prove that finite sigma=20 fixes this model or that a high-noise
  training band supplies a true zero-signal endpoint.
- [Dreamer 4](https://arxiv.org/html/2509.24527), equations 1-4 and 7-8: its
  flow/shortcut formulation includes the pure-noise endpoint and balances losses
  across signal levels. Its ramp actually reduces relative full-noise weight.
  Its success is not evidence that increasing our high-sigma draw fraction alone
  is sufficient; the complete training/sampling formulation differs.
- [History-Guided Video Diffusion](https://arxiv.org/html/2502.06764v2), sections
  5-6: conditioning can be strengthened, but excessive history guidance can create
  copying/static-video behavior. This reinforces measuring correct transitions
  alongside persistence, rather than treating more stable frames as success.

## Reproduction and state

Single-thread CPU commands from the repository root:

```
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m artifacts.experiments.20261106_decision_levels_review.checks
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m artifacts.experiments.20261106_decision_levels_review.exposure
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m artifacts.experiments.20261106_decision_levels_review.readout
```

CHECKS.json, EXPOSURE.json and READOUT.json retain the numbers and input hashes.
The last file intentionally marks results incomplete until all arms exist. No
claim of a successful training repair should be based on this pending snapshot.
