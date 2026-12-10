# TSP/periphery regression: localization after the full beta run

2026-11-01. Independent diagnosis; no canonical learner changes and no new full training run.

We are not back to square one. The matched beta-TSP run establishes that changing the TSP teacher changes renderer-noise
retention and downstream learning. It does not establish that renderer noise mediates the whole semantic regression.
The new tests separate (1) a recoverable outcome-readout/coverage failure and (2) a conditional-generation failure that
already appears at the first denoising call. Cleaner tokens alone did not repair either reliably.

```mermaid
flowchart LR
    T[TSP teacher] --> E[Encoder and belief]
    P[Real pixels and history] --> E
    E --> H[Reward head on real successor]
    E --> D[Denoiser conditioned on history]
    N[Pure-noise starting sample] --> D
    D --> G[Generated percept]
    G --> R[Reward and termination heads]
    H --> A[Table: native head underuses retained information]
    D --> B[Wake: conditional distinction weak at first call]
```

## What comparison can identify a cause?

- **Original P1 vs P1-F:** historical comparison, changing both fixation guidance and pixel teachers. It cannot isolate
  the original faithful-loss effect. Several outcome diagnostics are actually better in P1-F than original P1.
- **P1-F vs beta:** matched complete 25.6M-frame training intervention, with common initialization, streams, RNG and
  optimizer schedule. Only the TSP mean teacher changes. The prior independent lineage audit is
  [here](../20261101_beta_results_review/REPORT.md). This identifies a teacher-intervention effect for this seed, not
  its unique mediator or population-of-seeds effect.
- **Beta is not restoration of old NLL.** It uses stopped logistic-scale times logistic NLL for TSP. Fovea reconstruction
  stays faithful squared error. The noise-scale fit is separate. This is a logistic analogue inspired by beta-NLL,
  not the Gaussian beta-NLL objective from Seitzer et al., and not the pre-F recipe.

Prior verified result: night renderer-induced periphery-token variance falls from 0.04821 to 0.04017, **16.7% lower**,
panel ratio interval [0.820, 0.845], but remains 5.57 times the historical pre-F reference. Some visual consequence
readings improve; others worsen. A partial reduction is neither a complete intervention on noise nor a mediation test.

## Protocol and safeguards

The plans in this directory were written sequentially before their corresponding measurements. D1 fixes the first
200 dev episodes, common context rows, native checkpoint 1/3/5/10 models and both random/guided gaze histories.
Original checkpoint 1/5/10 models are descriptive references. Full native real prefixes are used throughout;
there are no encoder/head swaps across incompatible latent bases.

D1 uses two generated futures per prefix; sampler and input-defined controls use four. Achievement-selected cohorts
are explicitly **recall diagnostics**, not unconditional event rates or calibration tests. Table-attempt and sleeping
controls are chosen from information before the outcome. All fitted diagnostics use separate training/validation
episodes. Simulator state is used for evaluation, never as a learner input.

Reward event means net reward >0.5, not every possible achievement. Death is evaluated by exactly summing
`q(reward | history, percept) * q(death | history, percept, reward)` over all 256 reward bins. An oracle-recorded-reward
reference is kept separately. Fair Brier subtracts the finite-sample variance/K term; it is not clipped at zero.
Intervals are paired episode-cluster bootstraps conditional on these trained worlds, not world-seed intervals.

## 1. Timeline: loss/noise is not a sufficient success criterion

Random-gaze readings on the common panel:

| Model | Checkpoint | Night token variance | Table reward, real successor | Wake reward, generated successor |
|---|---:|---:|---:|---:|
| F | 1 | .0271 | .151 | .005 |
| F | 3 | .0377 | .410 | .341 |
| F | 5 | .0472 | .852 | .294 |
| F | 10 | .0482 | .770 | .811 |
| Beta | 1 | .0069 | .054 | .091 |
| Beta | 3 | .0285 | .185 | .134 |
| Beta | 5 | .0389 | .223 | .564 |
| Beta | 10 | .0402 | .310 | .485 |

These two reward columns use outcome-selected cohorts. In beta, wake recall declines .079 from checkpoint 5 to 10,
paired 95% interval [-.116, -.042], while recognition on real wake successors improves .061 [.033, .092]. F's generated
wake recall improves .517 [.465, .568] over that interval despite its greater renderer-noise retention. There is no
single late encoder collapse or monotone noise curve explaining all the endpoints.

The exact reward-marginal death check does not uncover a hidden mature-checkpoint oracle-reward advantage: on these
panels, the oracle-reward and exact-marginal means differ by less than approximately 3e-7 at the final checkpoints.
The death deficit is real, and the original pre-F model also has it. Do not attribute every death failure to faithful.

Raw outputs: `timeline/`, `timeline_compact.json`, `paired_analysis.json`.

## 2. Table failure: retained information, poor native readout under other gaze histories

Freeze the encoder, Mamba, percept embedding and generator at checkpoint 10. Refit only the checkpoint's own native
reward/continuation head: first 300 of the canonical train-400 episodes fit, final 100 validate, 600 updates at batch
1024 with native optimizer conventions and loss, two seeds. No rare-event reweighting. Compare uniform-input and
guided-input refits at identical data/budget. Both the current crop and its history follow the declared policy;
this is not an isolated test of current fixation alone.

Beta, random-gaze table-unlock cohort, mean positive-reward probability:

| Native or refitted head | Real successor | Same generated successors |
|---|---:|---:|
| Native | .310 | .159 |
| Uniform-input refit 1 | .952 | .886 |
| Uniform-input refit 2 | .964 | .904 |
| Guided-input refit 1 | .279 | .134 |
| Guided-input refit 2 | .214 | .097 |

This establishes predictive information is accessible in the retained **joint head inputs**. A disappearing visual
entity or missing table representation is not necessary to explain this specific reward failure. It does not prove
the generated physical scene is right, or whether the original head missed it because of data policy, optimization
competition or training duration. The head refit never trains on generated dev data.

The pre-outcome control is 512 table attempts across 165 episodes, with 8.4% recorded positive rewards. Beta random
gaze fair Brier improves from **.06752 to .02032/.02069**, paired changes -.04720 [-.06764, -.02854] and -.04682
[-.06739, -.02787]. Guided-input refits do not improve this control.

The tradeoff matters: on guided-gaze attempts, native beta fair Brier .01152 becomes .02175/.02217 after the uniform
refits. Generated positive reward on post-unlock attempts remains about 2%, despite a recorded rate of zero. Thus
this is a demonstrated **partial readout repair**, not an adopted globally better model or a repair of imagination.

Wake and death deficits largely survive these head refits. Raw fits, validation traces, checkpoint-bound weights and
all predictions: `readout/`; input-defined negative and timing controls: `controls/`, `synthesis.json`.

## 3. Wake-up is a timing/conditioning failure, not simply reduced event recall

On 512 contexts where the player is already asleep before their first wake achievement, the recorded positive-reward
rate is **5.08%**. The native real-successor heads predict 5.08–5.09%. Generated successors predict:

| Gaze | F | Beta |
|---|---:|---:|
| Random | 42.0% | 38.7% |
| Guided | 40.7% | 38.8% |

Both worlds generate wake rewards much too early in ordinary sleeping contexts. Looking only at successful wake
transitions concealed this. A decline on the success-selected cohort does not mean the model globally predicts too
few wakes; it can make both false-positive and false-negative timing errors. The short head refits do not repair it.

We then remove genuine outcome uncertainty as far as the environment mechanics allow. The source rule at
`craftax_classic/game_logic.py:1238-1252` says already asleep with energy >=9 must wake on the next step. All 168 such
pre-outcome contexts in the first 200 episodes unlock as required, and the fixed cohort retains all 168. Of these,
**160 have both real-frame light levels >=.7**, so there is no fresh night static.

| Bright deterministic wake contexts | Real-successor reward probability | Generated-successor reward probability |
|---|---:|---:|
| Original, random gaze | .976 | .767 |
| F, random gaze | .994 | .858 |
| F, guided gaze | .994 | .852 |
| Beta, random gaze | .996 | .471 |
| Beta, guided gaze | .997 | .471 |

Immediate night static is not necessary for beta's regression on these cases. This does not rule out training-time
interference from noisy examples. It does rule out explaining this particular regression solely as sensible averaging
over an intrinsically uncertain wake event. The real successor is readable.

## 4. Locate the forecasting gap without trusting the reward head

Fit one fixed linear awake-evidence functional per native representation on bright training frames; use separate
validation and dev episodes. Inputs are mean map-periphery tokens plus the lighting latent, not reward. Validation
and dev awake/asleep balanced accuracy are 1.0 for F and beta, under both gaze policies. The score is a linear evidence
coordinate, **not a calibrated probability**. It can legitimately be below zero or above one.

The two evaluation cohorts are the 160 bright must-wake histories and 256 bright energy-8 stay-asleep histories
without nearby attacking entities. The model's native TSP path reads the previous energy digit correctly in 100% of
both cohorts, in both worlds. Needed current-state information is available in conditioning, although this does not
prove the denoiser uses it.

Hold history, action, fixation and Gaussian draw fixed. At the exact production first noise level sigma_hat=6.667,
compare one denoiser call on (a) real successor plus Gaussian noise and (b) pure Gaussian noise. The latter is the
production first-input marginal. Each complete percept tuple remains together; no hybrid component states.

Beta, random gaze:

| Required next state | Actual real evidence | D(real successor + noise) | D(pure noise) |
|---|---:|---:|---:|
| Wake | .988 | .830 | .531 |
| Stay asleep | -.015 | -.021 | .488 |

Paired input effects are -.299 [-.333, -.265] for must-wake and +.509 [.477, .543] for stay-asleep. Guided gaze gives
essentially the same result. The first pure-noise call barely separates the two conditions, although the previous
energy and sleep evidence are readable. Production's final beta awake scores are .542 and .476 respectively.

For F, the corresponding real-noised/pure-noise scores are .939/.903 for must-wake and .143/.740 for stay-asleep.
Thus F also has a large premature-wake gap; beta loses much more of the must-wake distinction.

This localizes a substantial problem **before later integration steps**. It is not evidence of a separate broken
"generation model": the same denoiser is being queried in different input regimes. Real-noised future input contains
future information and is an instrument, never an admissible generation repair. Diffusion deliberately approximates
the terminal marginal by a Gaussian; an input effect alone does not prove that design is generally invalid.

The finite-sigma difference is measurable: projecting onto the last-real-map direction, the real successor contributes
about 1.0 Gaussian SD for beta must-wake and 3.9 SD for stay-asleep at this sigma. A high nominal sigma does not remove
all structured frame information. We have not uniquely identified the historical training mechanism causing the
learned conditional field to behave this way.

Raw arrays, independent-reader weights/qualification, energy readings and paired intervals: `field/`, `first_step/`,
`synthesis.json`. Output clamping does not account for the reported linear-score discrepancy.

## 5. Tested sampler repairs: no blanket fix

The steps/churn factorial is **complete: all 30 declared model/gaze/algorithm cells**, in `solver/`,
`paired_analysis.json` and `wake.json`. Its predeclared candidate is Euler-8/no churn, not a selected best arm. These
are full native models, histories and outcome chains, not isolated token swaps. Original P1 is only a descriptive
reference. Main endpoint changes from production to Euler-8/no churn:

| Frozen model / gaze | Risky death probability | Recorded risky death | Risky death fair Brier | Random reward fair Brier |
|---|---:|---:|---:|---:|
| F / random | .0111 → .0518 | .1445 | .1421 → .1256 | .0196 → .0269 |
| F / guided | .0715 → .1327 | .1445 | .1255 → .1178 | .0162 → .0247 |
| Beta / random | .0059 → .0576 | .1445 | .1374 → .1185 | .0205 → .0276 |
| Beta / guided | .0506 → .0973 | .1445 | .1242 → .1106 | .0152 → .0207 |

Sampling contributes to the death deficit: the beta/random death fair-Brier change is -.01890 [-.03478, -.00459].
The changes under guided gaze have intervals including zero, despite improved aggregate death rates; aggregate
matching is not sufficient. F/guided random-reward fair Brier gets worse by .00846 [.00066, .01831]. At 32 steps,
random-reward fair Brier is significantly worse in both beta gaze conditions. Beta table recall under random gaze
only rises .159 → .198 with the candidate, while guided wake recall rises .451 → .552 and remains far from correct.
There is an inference-level partial repair, not a globally acceptable sampler fix.

A second prospective test targets the first-input finding: keep beta frozen and compare the production sampler,
32 Euler steps without churn at terminal sigma 5, and 8/32 steps without churn at terminal sigma 20. Sigma 20 is
within the training cap; no churn avoids evaluating above it. Read all four algorithms on the same histories and
four draws, including random/risky controls and counts from beta's own checkpoint-bound S1 reader.

| Sampler | Must-wake reward (target 1) | Stay-asleep reward (target 0) | Random fair Brier |
|---|---:|---:|---:|
| Production: sigma 5 / 3 steps / churn 1 | .470 | .405 | .0152 |
| Sigma 5 / 32 steps / churn 0 | .565 | .508 | .0207 |
| Sigma 20 / 32 steps / churn 0 | .191 | .153 | .0106 |
| Sigma 20 / 8 steps / churn 0 | .189 | .138 | .0099 |

More steps at sigma 5 help wake recall but worsen false wakes and random reward Brier. Higher initial noise reduces
false wakes but suppresses the required wake even further. The 8/32-step agreement at sigma 20 makes simple coarse
integration an insufficient explanation there. No sampler is adopted from these tests. Improvement in aggregate
random-context Brier cannot compensate for destroying a known rare deterministic consequence.

All arms and frozen-reader count controls: `initialization/`. The hook collecting first-call scores is checked
against unhooked native generation. Runtime includes GPU sharing and deliberate pauses; it is not a throughput claim.

## 6. What P1 actually teaches the denoiser

The current source and actual native P1 autograd graph agree:

| Loss | Denoiser parameter tensors connected |
|---|---:|
| G1 diffusion | 93 (all nonzero) |
| Reward | 0 |
| Continuation | 0 |
| TSP | 0 |
| Fovea reconstruction | 0 |

Measured independently on F and beta checkpoint 5 with native carried stream state, no optimizer steps. The reward
and continuation heads train on **real successor percepts**, not generated successors. TSP/reconstruction shape the
encoder; the diffusion loss alone directly trains the denoiser. A reward head reading real wake-ups perfectly does
not directly penalize an incorrectly generated wake-up. This is the implemented and documented contract, not a new
implementation bug. It helps explain why grounding and real-input outcome learning can improve while forecast
conditionals fail. `gradient_routes.json`, `gradient_routes.py`; source: `saccade/train.py:107-168`.

The planned P2 pathwise loss is a possible generation-training route, not a demonstrated repair: the current design
detaches discrete reward/termination draws and learns them by G3 on real data. Including their values in a trajectory
score does not by itself supply a pathwise gradient from sampled rewards into the denoiser. Its continuous-percept
gradient would still need to preserve the distinctions that matter. Do not claim that P2 automatically fixes this.

## 7. Teacher details that constrain the interpretation

- TSP predicts a **same-frame observed crop**, not an uncertain future event. Its teacher can encourage retaining
  sensor/renderer nuisance that is present in that crop. This is different from the denoiser averaging alternative
  future worlds.
- The actual pixel-scale network reads lighting and position, not object identity. It cannot freely assign one
  uncertainty parameter to each rare entity based on content.
- Beta is not simply a smaller version of the faithful pixel gradient. On fixed predictions, the local absolute
  mean derivative on interior pixels is about 10–12 times the MSE derivative. These are output-space derivatives,
  not parameter update norms or a causal explanation of the full run.
- On the beta random panel, about 77.5% of the scalar TSP loss is the discretized-likelihood floor at fixed scale.
  Subtracting that detached floor leaves the pixel-mean gradient exactly unchanged but changes the G2 harmonizer
  gradient. This establishes a loss-value/balancer interaction, not that the harmonizer caused the observed semantic
  regression or that centering is a validated repair.
- Beta's unbounded mean outputs overshoot black/white absorbing bins. The likelihood accepts correct edge overshoot
  and display clipping restores it. Raw out-of-range MSE would misleadingly call this catastrophic: clipped pixel
  MSE is .00155 for beta versus .00106 for F on the random panel. Both edge/interior and raw/clipped results are kept.

Local counterfactual loss calculations: `teacher.json`, `teacher.py`. No such loss change has been applied to a learner.

## What is established, and what remains to fix

1. **Established total teacher effect:** the matched overnight run altered nuisance retention and several semantic
   endpoints. It did not produce a uniform repair. The original faithful-vs-pre-F attribution remains confounded.
2. **Established partial repair:** ordinary uniform-input head training can recover much of the beta table reward
   failure without changing representations or generation. It has guided-input tradeoffs and does not fix wake/death.
3. **Established generation failure:** readable real conditioning and a near-perfect real-successor head are not
   sufficient. For bright deterministic wakes, the learned denoiser loses the condition distinction at its first
   pure-noise query. Tested integration/initialization changes do not repair both required and forbidden events.
4. **Not established:** the fraction mediated by renderer noise, a unique teacher-to-field mechanism, a universal
   pixel loss that avoids the regressions, a successful P2 repair, coherent recursive imagination, or actor value.

The next repair should target these interfaces separately. Retain broad gaze coverage for outcome-head learning and
check both gaze policies; the bounded readout experiment already gives evidence for this direction. For generation,
test the actual pure-noise prediction regime and conditional consequence timing in a bounded **matched** continuation
before another full pixel-loss sweep. A candidate must distinguish must-wake from must-stay-asleep and preserve
random-context calibration, not merely lower G1 or increase event recall. A noisy-real-future reconstruction score
alone cannot validate it. Any proposed generated-outcome objective must have its actual gradient route checked,
with distributionally correct targets for stochastic outcomes; no pointwise supervision against unrelated sampled
futures. No particular new objective is validated by this report.

This narrows the work considerably, but it is not a complete repair claim. No learner code was changed and no new
overnight training was launched. Core source hashes are checked against the start-of-review manifest in
`source_closure.json`. All negative results and raw predictions are retained.

## Primary-source checks

- [Faithful regression, Stirn et al.](https://proceedings.mlr.press/v206/stirn23a/stirn23a.pdf): the guarantee concerns
  matching the mean-only squared-error learner. It does not guarantee nuisance-invariant world representations.
- [Beta-NLL, Seitzer et al.](https://arxiv.org/html/2203.09168): Gaussian heteroscedastic-loss analysis; it is not a
  guarantee for our stopped logistic-scale adaptation, discretized pixels, or joint world training.
- [DIAMOND, §§5.1–5.2 and Appendix L](https://arxiv.org/html/2405.12399): early score accuracy and sampling steps matter;
  an individual denoiser predicts a conditional mean, while iterative sampling can resolve modes. Their successful
  three-step recipe does not guarantee that our reconstruction-free conditional field is learned correctly.
- [EDM, Karras et al.](https://arxiv.org/abs/2206.00364): separates network training, preconditioning and sampling.
  Gaussian initialization is deliberate; this study tests its learned conditional behavior, not a claim that
  Gaussian-start diffusion is inherently wrong.
- [Noise2Self, Batson & Royer](https://proceedings.mlr.press/v97/batson19a/batson19a.pdf): noise-removal arguments depend
  on conditional independence/blind-spot structure. Same-frame shared input/target noise does not automatically
  average away under squared error.

Figure: [PNG](evidence.png), [PDF](evidence.pdf). Analysis scripts read saved arrays and can be rerun independently.

## Reproduction and closure

From the repository root, `.venv/bin/python -m artifacts.experiments.20261101_regression_localization.<module>`:
`trace`, `refit_readout`, `controls`, `field`, `first_step`, `initialization`, `gradient_routes`, and `solver_readout`
produce the named experiments. `analyze`, `wake` and `synthesize` read the saved arrays and produce the statistical
summaries/figure. The scripts require the native corpus, S0 labels, saved checkpoints and GPU for model inference;
the read-only statistical analysis is CPU-only. These commands are reproduction instructions, not an automatic queue.

`integrity` passes on **96 prediction files**, checking finite values, complete declared sampler cells, sample axes,
identical real-input references across sampler variants, outcome probability ranges, and all five pinned core source
hashes. Source closure confirms no canonical learner changes during these experiments. The complete sampler endpoint
table is [SAMPLER_RESULTS.md](SAMPLER_RESULTS.md); episode intervals for every field are in `paired_analysis.json`.
All diagnostics have finished; none of this review's jobs remain paused or queued. No other agent's job was killed.
