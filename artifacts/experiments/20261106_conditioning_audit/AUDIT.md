# F3 conditioning/noise hypothesis: independent falsification audit

2026-11-06. Review for the user and Claude. The audit used saved experiment-3 outputs, primary literature, an exact
analytical conditional-diffusion control, and one predeclared bounded frozen-F3 inference run. No training, canonical
model changes, edits to Claude's experiment folders, or automatic follow-ups. Methods: `PLAN.md`, `RESEARCH.md`,
`cpu.py`, `gpu.py`, `analyse.py`. Data: `CPU.json`, `readings/SUMMARY.json`, source/checkpoint pins in
`readings/identity.json`, saved inputs/trajectories/readouts in `readings/raw.pt`.

**Verdict: the finite-start/sampling explanation gains strong support for spurious waking, but the proposed common
explanation and the exclusion “not the sampler” do not survive. A higher start greatly improves holding an already
asleep state, yet does not recover the energy-dependent wake transition or coal increments. Do not declare the
model repaired from a lower aggregate wake rate.**

## 1. The decisive frozen comparison

208 simulator-edited pairs from the reviewed determinant-routes bank: 96 sleep pairs (48 day/48 night; 88 episodes),
64 energy pairs (64 episodes), coal and wood 24 pairs each (8 at each count 1/2/3; 19/17 episodes). Both diagonal
members of each pair, K=16 Gaussian draws each, three fixed recipes: **19,968 one-step physical futures**, not
self-fed trajectories. These are diagnostic populations, not natural corpus-frequency estimates.

Same frozen F3 checkpoint, contexts, beliefs, actions, fixations, readers and shared Gaussian draws. The physical
stage is independent of the glimpse by the reviewed attention mask. Its instrumented loop equals the canonical
full sampler's periphery/lighting bitwise; repeat-input checks pass, in the 5-pair smoke and full-run sham. Full
run inference loop: 445 seconds, plus real-history encoding. Parameter version checks unchanged. No reader refitting.

Recipes:

- **5 / 16:** original start sigma_max=5, 16 evaluations, production churn.
- **20 / 16:** change start to 20, retain 16 evaluations. This also changes intermediate levels. Churn makes its
  first evaluation 21.25, 6.25% above the training cap: this limitation is declared, not hidden.
- **20 prefix + original tail:** four deterministic evaluations from 20 down to 5, then the **exact original
  16-evaluation ladder and tail churn**, with matching tail random draws. Never evaluates above the training cap.
  This costs four extra evaluations and controls for changes to the original lower-noise ladder.

| Event | Simulator truth | 5 / 16 | 20 / 16 | 20 prefix + original tail |
|---|---:|---:|---:|---:|
| Wake from the asleep member of SLEEP | 0% | 45.25% | **6.12%** | **8.01%** |
| Remain awake in its edited awake control | 100% | 100% | 100% | 100% |
| Wake at energy 8, still asleep | 0% | 34.67% | 4.98% | 6.35% |
| Wake at energy 9, still asleep | **100%** | 34.96% | **5.18%** | **6.54%** |
| Coal n -> n+1 under DO | 100% | 10.94% | 9.11% | 9.11% |
| Wood n -> n+1 under DO | 100% | 84.90% | 89.58% | 88.54% |
| False increments under NOOP, both items | 0% | 0% | 0% | 0% |

Episode-bootstrap 95% intervals (same realized paired noise draws; no world-seed uncertainty):

- SLEEP false wakes 45.25% [41.15,49.55] -> 6.12% [4.70,7.70]; paired change **-39.13 pp** [-42.73,-35.53].
- Matched-tail version: 8.01% [6.44,9.84]; paired change **-37.24 pp** [-40.97,-33.61].
- Energy 9-minus-8 contrast: **0.293 pp** [0,0.684] originally; **0.195 pp** [0,0.488] in either high-start arm.
  Required contrast is 100 pp. The rule remains essentially absent despite stronger state persistence.
- Coal high-start change -1.82 pp [-4.62,+0.82] for 20/16; matched-tail -1.82 pp [-2.99,-0.75]. The small coal cohort
  cannot support broad claims about all mining events; there is no evidence of a coal repair here.
- Wood changes +4.69 pp [+2.31,+7.55], matched-tail +3.65 pp [+2.16,+5.25]. No gross loss of the working comparison.

Holding sleep improves by day and night: day 29.43% -> 3.78%, night 61.07% -> 8.46%; matched-tail 5.73% / 10.29%.
The awake controls staying 100% awake distinguish this from a universal bias to draw all scenes asleep. Those are
finite observed samples, not proof of an exact 1.0 population probability.

**What is causal here:** changing only frozen inference changes much of the sleep-persistence error. The original
tail does not have to change to obtain the gain. Therefore excluding the sampling/initialization recipe is false.
**What is not isolated:** higher-noise field evaluations versus improved initial-marginal matching, the origin of
the learned field, or which training objective would best repair it. The two recipes support an inference lever,
not a unique training-cause diagnosis. There is also no general world-quality/actor/long-rollout validation here.

## 2. The same model denoises a known sleeping target well

First-evaluation-only diagnostic, same noise and valid per-member conditioning, but add the **true simulator
successor** to that noise. This recreates a forward-noised target. It is oracle evidence, not deployable generation.

- Asleep member: the first estimate reads asleep in **100%** of cases at the standard start and **99.74%** at the
  higher starts. Pure-noise generation on those same histories wakes 45% at the original start.
- Already-awake member: the oracle first estimate reads awake in 100% at all three starts.
- Energy-9 member (asleep now, should wake next): adding the correct awake successor makes the first estimate
  read awake **91.41%** at the original start, but only **7.23%** at 20/16 (7.42% at prefix20). Increasing noise removes
  the target cue without making the network recover the energy rule from its conditioning.
- Coal DO: even the true-target first estimate reads the increment in only 5.47% at the original start and 1.30%
  at the higher one; wood is 95.05% / 94.01%. At these noise levels a small digit difference is not enough to override
  a strong learned copying tendency. This is not an estimate of low-noise denoising ability or of all count values.

This is direct evidence consistent with the proposed training/inference mismatch for sleep. It also separates
**remembering the current state** from **applying the rule that changes that state**. A single lower false-wake rate
would conceal a worse true-wake recall at the threshold. A near-training-average 5% wake rate is not a correct model.

## 3. The original first-call argument was too strong; the new aligned check is stronger

The reported pooled correlation **r=.824126** reproduces, across 3,368 pair x factorial-cell points. But:

1. The saved first-call estimate uses `seed=j+1, batch=1`; completed futures use `seed=j, batch=8`. They are different
   trajectories. The statistic cannot establish when an individual sampled outcome was decided.
2. The reported position is a linear projection between two simulator targets, not an event probability; some
   positions lie outside [0,1]. Agreement of class means is not per-scene accuracy.
3. After subtracting each `(consequence family, factorial cell)` mean, pooled correlation drops to **.367474**.
   For sleep alone it falls from .6097 to .1996 after subtracting cell means. Much of the original association is
   between easy/working versus hard/failing conditions, rather than within one conditional prediction problem.
4. At 16 evaluations, the actual first sigma is **5.3125** after churn, not 5. The first Euler update blends about
   **31.75%** of that denoised estimate into the state; it is not the old 3-step near-snap-to-first-estimate regime.

In the new instrument, the first estimate is captured from the **same actual trajectory** as its final sample.
For asleep controls, first projection predicts the final branch with within-scene AUC **.9933**; the single
sleep-direction projection of the initial Gaussian predicts it with AUC **.8553** (.8860 after first churn).
These AUCs compare seeds within the same background/conditioning and use 93 mixed-outcome scenes, not differences
between daytime and nighttime backgrounds. Wood also shows a strong noise-branch relationship (.902 initial AUC).

So the first-forecast suspicion gains proper predictive evidence. It does not justify “already fixed,” “not the
sampler,” or “all failures share this”: our tests cover sleep, energy and coal/wood, not readiness-conditioned
damage/kill generation. No intervention at the first-estimate tensor was performed.

### Why initial-noise predictability is not itself a defect

The audit's exact two-atom conditional denoiser has true rare-branch probability .1 and generates .10184 over
100,000 samples under a fine ODE integration. Initial Gaussian projection predicts the final branch with AUC 1.
Its first estimate stays near the correct conditional probability (.095-.105 over 98% of draws), rather than being
one completed branch. Thus:

- noise prediction does not prove harmful under-conditioning;
- no association with one chosen direction would not rule out other signal-leak mechanisms;
- a blended first estimate can be the correct posterior mean;
- a first-mean/final-rate match does not exclude effects of the later vector field and solver.

The wrong conditional rates and the controlled high-start improvement make the actual F3 evidence diagnostic;
the noise correlation alone does not.

## 4. Numerical claims about noise: mostly correct, interpretation needs care

From the checkpoint's actual lognormal sigma distribution: P(sigma>10)=**1.2156%** and mass clamped at 20=
**0.2329%**, reproducing Claude's figures. P(sigma>=5.3125)=4.2259%. The sampler/training mismatch is real at finite
sigma: training sees `target + sigma * noise`, inference starts with `sigma * noise`.

Pairwise asleep/awake separation in the new bank is median **28.94** (day 29.16, night 27.55). A fixed, equal-prior,
two-point Gaussian discriminator at separation 29 has ideal accuracy Phi(29/(2 sigma)): 99.81% at 5, 99.68% at
5.3125, 92.65% at 10, still **76.58% at 20**. This supports the possibility of target leakage. It is not a measurement
of the network's actual cue use or a certificate that conditioning gets zero gradient. Draw frequency also is not
objective/gradient allocation; F3 reweighted the physical loss.

At any fixed positive sigma weighting, squared-error denoising has the same population conditional-mean optimum.
If the conditioning fully determines a consequence, the ideal model need not copy the noisy target at all. “The
target gives the answer away, so context is never learned” is a finite-capacity/optimization hypothesis, not a
mathematical necessity of diffusion or the established source of these weights.

**Night is not explained or refuted by separation distance alone.** Exploratory geometry on these same saved pairs:
the zero-noise origin's projected position between sleeping/awake endpoints is .445 by day and .518 at night, despite
similar endpoint distances. Endpoint norms differ too. Roughly 71% of sleep-pair squared difference is a shared
mean-channel direction across map locations. A global mode exists in the latent representation, but its relation
to raw pixel brightness is not automatic. This geometry is consistent with a start-location bias; it is not a
mediation proof of the day/night difference.

## 5. Check the instrument, not just the main reader

After seeing the large sleep change, I checked the SAME saved generated tokens with independent, same-scene
simulator-endpoint geometry: full-map projection, player-token-only projection, and mean-map-token projection.
No new generation, reader fitting or threshold optimization. This is a post-hoc readout-validity check.

- Standard asleep controls: these decisions agree with the main frozen reader in 99.80-99.87% of futures.
- 20/16: 99.93-100%; matched-tail: **100%** for all three.
- Both energy members at either high start: **100%** agreement.
- Main-reader confidence >=.95 is 100% for the high-start sleep/energy outputs.

This substantially reduces the risk that the gain is a single-reader artifact. It is not an unrestricted certificate
that every generated scene is realistic: all instruments live in token space, and the new recipe has not passed
the full S1, heads, entity, or trajectory evaluation.

## 6. Audit of the proposed explanations and research claims

| Claim | Audit |
|---|---|
| First estimates already show much of the failure | Supported as predictive evidence for the tested cases, especially with the new aligned traces; not a universal causal localization. |
| Therefore not the sampler | **Refuted:** frozen inference changes false waking by 37-39 pp. |
| Finite-start/target-leak mismatch causes some sleep failure | Strongly supported as a candidate; oracle-denoising and controlled starts agree. Exact training cause remains unisolated. |
| A higher start restores the deciding energy variable | **Refuted on this bank:** 8-vs-9 contrast stays ~.2 pp, required 100 pp. |
| This explains/fixes rare consequence failures generally | Not supported: coal stays poor, hidden-state effects were not newly generated here. |
| Conditioning dropout is required before any history-guidance test | Too strong: DFoT uses independent history noising instead. F3's always-clean Mamba memory complicates what an “unconditional” branch would mean. |
| Shared increment directions plus exposure correlation establish no transfer | Not established; consistent with limited transfer, not exclusive proof. |
| Tokens/Mamba/fovea can be excluded altogether | Not established. Sleep can travel through them sufficiently for the high-start result; energy use, hidden-state accuracy, and fine-route utility remain distinct questions. |

Primary literature checks and direct links are in `RESEARCH.md`. In particular:

- EDM describes a denoiser's optimal mean and the sampling ODE: first-estimate blending is expected.
- Lin's terminal-SNR work and Everaert's signal-leak work make initialization mismatch credible, but do not prove
  that all residual signal causes practical bias or that a frozen higher start identifies a training cause.
- eDiff-I supports noise-dependent conditioning behavior. Limited-interval guidance shows that stronger early
  guidance can damage diversity; a perfect conditional model need not benefit from CFG.
- History-guided video diffusion does not require binary dropout. It also warns that strong history guidance can
  produce excessive copying, directly relevant to our count failures.

## 7. What to take back to the design discussion

There are now at least two **separable functional failures**, without claiming two uniquely identified physical
components:

1. **Holding an existing global state:** a substantial frozen inference/initialization lever exists for sleep.
2. **Changing state when a determinant requires it:** energy-driven waking remains missing; coal increments remain
   weak while the wood control works. Fixing persistence alone can conceal this and even worsen true-transition recall.

The broad “under-conditioned generator” description remains useful, but is not a uniquely specified cause or a
repair. The audit does **not** justify another mixer change, a new loss, a guidance recipe, or canonical sigma_max=20
without discussion. Nor does it show that the fovea is redundant or broken. Stop here and discuss these bounded
results before any further training/diagnostic launch.

Reproduce CPU analysis: `PYTHONPATH=/tmp/saccade-mamba-reader-deps OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m artifacts.experiments.20261106_conditioning_audit.cpu`
and the same environment with `-m artifacts.experiments.20261106_conditioning_audit.analyse`.
