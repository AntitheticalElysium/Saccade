# Objective and representation: does the scalar result survive distractors?

2026-10-19. **The proposed division of responsibilities is reasonable, but not a
proven separation of modules. The scalar learned-prediction result does not imply
robustness to high-dimensional nuisance. A matched64-coordinate test already
produces severe native forecast failure; valid views and a privileged target
control recover average prediction without fully recovering the contextual
distinction we originally wanted.** No Craftax training or checkpoint was touched.

```mermaid
flowchart LR
  V["Validated same-state appearance views"] --> E["Encoder: preserve useful cues / appearance tolerance"]
  E --> B["Recurrent belief: retain history-dependent distinctions"]
  Q["Grounded future evidence + actions/tasks"] --> L["What the loss rewards"]
  L --> E
  L --> B
  B --> T["Joint future distribution"]
  T --> D["Consequence fidelity / decisions"]
  N["Predictable nuisance"] --> L
  N -. "Can dominate at fixed capacity/budget" .-> B
```

## 1. What holds mathematically

The proper-score identity is independent of dimension: expected excess log loss
is E[KL(true queried future law || forecast)]. At a realizable optimum, histories
with different queried laws cannot merge without a penalty. The original toy's
HMM identification result additionally required stationary symmetric dynamics,
iid corruption and specified mixture structure. Those assumptions are not
established for arbitrary visual worlds.

Predictive sufficiency does not itself choose which future evidence matters.
Predictable appearance changes future observations; a model of all those
observations has reason to retain it. An average loss with a finite budget can
also tolerate a large error in a small consequential component.

**Exact counterexample, not a neural experiment.** Observe a fair useful bit and
two independent static distractor bits. The useful bit flips with probability.1.
Future decisions guess its next value. With a one-bit belief, preserving the useful
bit permits90% success. Preserving a distractor gives50%, but reduces future
entropy by1bit versus only.531004bit for the useful bit. Exhaustive enumeration
of all256 deterministic encoders finds6 joint-score global optima and4
sum-of-marginal-score optima; every optimum has decision success50%. The
decision-useful encoder's score is2.468996bits versus the optimum2.000000bits.
Thus even a globally optimized proper predictive score need not prefer the
decision-useful state under compression. EXACT_ARGUMENT.md proves the bound;
exact_bottleneck.py independently enumerates it. A32-dimensional real GRU is
not a measured one-bit channel; the neural experiment below is separate.

A further exact scoring example: forecasting.001 for an event whose true
probability is.01 underestimates it tenfold, but costs only.0140665nats of KL.
Averaged over64 coordinates, this is.000219789nats; excess Brier is.000001265625.
These are logical examples, not measured D4MJ event rates. Low average loss does
not tightly certify rare consequential accuracy.

## 2. Fixed learned-model stress test

PROTOCOL.md was written before generation/fitting. The first signal coordinate
uses the original binary process, with fresh independent TRAIN/DEV/TEST streams:
131072/8192/32768 episodes. Inputs0..63 predict observation64. Nuisance is either
15 or63 independent fair static bits, or63 independent-time bits, all with no
effect on the signal. Each condition uses the same observed signal trajectories.

All18 fits use the same12576-parameter GRU32/MLP,64 inputs padded where unused,
same initial weights and training batch order within each of three seeds.4000
Adam updates, batch128, lr.003, clip1, no normalization, one-step objective. Each
run receives512000 signal targets. Averaging over different target counts is an
intentional objective-allocation difference, not matched gradient scaling or
matched target count across all coordinates. No test selection/budget extension.
Fits took67–72CPU seconds each; three two-thread seed jobs ran concurrently.

The cross-view arm sees exactly the same inputs as static64 but predicts future
appearance from an independent view of the same signal trajectory. This supplied
renderer correspondence makes appearance unpredictable from the input while
preserving the signal exactly. It is not SODA, latent consistency, or a separate
encoder/projection experiment. The signal-target-only arm also sees the exact
same inputs but is told which coordinate to predict: it is a **privileged
localization control**, not a generic proposed algorithm.

## 3. Native held-out measurements

Final-checkpoint TEST means over three seeds:

| Training condition | Signal Brier ↓ | Change/outlier forecast AUROC ↑ | Fixed hidden-next-bit guess accuracy |
|---|---:|---:|---:|
| Signal input/target only | .101716 | .7553 | 92.01% |
| Signal +15 persistent distractors; predict all | .106662 | .5212 | 90.55% |
| Signal +63 persistent distractors; predict all | .250123 | .5208 | 50.82% |
| Signal +63 transient distractors; predict all | .108704 | .5184 | 90.40% |
| Same63 persistent input distractors; valid cross-view targets | .106132 | .5652 | 90.73% |
| Same63 persistent input distractors; privileged signal-only target | .105482 | .6344 | 91.11% |

The exact64-history oracle has signal Brier.101096 and hidden-next-bit guess
accuracy92.13%. It supplies neither training labels nor neural updates. The
binary decision is a fixed threshold on the native observed-next-bit forecast;
it is not an actor or an action-dependent control environment.

The ambiguous-event panel has2464 independent episodes:1233 clean hidden changes
and1231 observation outliers, each observed as a changed bit after three equal
observations with the preceding observation uncorrupted. The score is native
probability that the next observation agrees with the new bit. This is a
discriminant, not a calibrated posterior for the hidden cause. Same observed
histories can have either cause.

*63 persistent minus no distractors:* signal Brier+.148408, paired95% episode
bootstrap[+.145854,+.150874]. All three seeds fail: Brier .250356/.250109/.249906.
*Cross-view minus persistent same-view:* -.143991[-.146410,-.141504].
*Privileged signal target minus persistent full target:*
-.144642[-.147136,-.142124]. Intervals condition on the three fitted models;
they are not population intervals over initialization seeds.

The recoveries are incomplete. Even the privileged signal-only target remains
worse than the no-distractor input by+.003766[+.003258,+.004263]. Cross-view
event AUROC is.557–.576 rather than the baseline.739–.769. At15 persistent
distractors, average Brier remains fairly good while the original event distinction
is already near chance. This is why average prediction alone is inadequate.

This is a moderate dimensional stress test with binary channels, not image-scale
validation or an empirical scaling law. There is no separate visual encoder or
spatial addressing. Whether more data, updates or capacity changes these outcomes
is unmeasured. A real-valued hidden width is not an information-bit bound. The
earlier scalar result and this negative each retain their specific scope.

## 4. Failure localization and checks against overinterpretation

**Target allocation contributes causally in this controlled recipe.** Same inputs,
initialization, signal data and update budget produce very different forecasts
when the competing target or view relationship changes. There is no loss of the
signal in the input arrays. This does not uniquely separate optimization from
capacity or identify the best encoder architecture.

On four fixed TRAIN minibatches, the final shared-GRU gradient norm from nuisance,
with actual loss weights, is37.6/42.6/51.8times the signal norm in static64.
The ratios are1.04–1.26 in crossview64. These are norms of averaged minibatch
gradient vectors, not percentages of all training updates. Gradient cosines in
static64 are approximately-.012,+.003,-.084: evidence of dominant allocation,
not evidence of a large systematic antagonistic gradient. Four batches/two
snapshots cannot explain every step of learning.

**The failure is not solely the existing native decoder.** Post hoc fixed linear
readers fit8192 TRAIN states and score the independent TEST states. The state
extractor remains frozen. Same500-step Adam/.001L2 procedure for every model:

| Frozen state | Regime-reader accuracy | Diagnostic future-bit Brier |
|---|---:|---:|
| No distractors | 85.64–87.49% | .10178–.10235 |
| +15 persistent, all targets | 51.83–54.94% | .10495–.10506 |
| +63 persistent, all targets | 49.85–50.05% | .24997–.25031 |
| +63 transient, all targets | 50.02–50.78% | .10867–.10950 |
| +63 persistent, cross-view targets | 54.71–55.33% | .10591–.10639 |
| +63 persistent, privileged signal target | 60.18–67.70% | .10598–.10626 |

Current hidden-bit accuracy is50.91–51.50% in static64 versus96.57–96.74% in
the scalar baseline. Random untrained static64 states give69.24–78.71% current-bit
accuracy with the same diagnostic procedure. Predictive training for all static
coordinates has reduced **linear accessibility**, rather than the native output
alone failing to use an otherwise equally readable bit. This still does not prove
irreversible information destruction or failure of every nonlinear decoder.
Reader labels are explicitly privileged post hoc diagnostics, never world inputs.

**Valid targets do not establish invariant internal representations.** Swapping
appearance while retaining the exact same physical signal history changes native
signal probabilities by RMSE.0645–.0676 in crossview64. Its predictions are not
perfectly appearance-invariant. Static64 has a smaller apparent view RMSE
(.0275–.0363), but its probabilities barely vary across episodes(std .0197–.0259)
and are useless for the signal. Low sensitivity can be trivial failure.

On a common same-view64-target score, static64 achieves mean BCE.323224;
crossview64 about.688255 and privileged signal-only about.705448. The latter's
nuisance outputs are untrained. This illustrates that the full observational
criterion rewards predictable appearance. It is not a fair ranking of different
training targets as universal objectives.

Mechanics/source checks preserve the original scalar study. All18 final
checkpoints/source pins match; initialization/batch orders match within seed;
input/target indices are verified; future-input mutation has effect0; no BN,
dropout, GPU use, sealed data, Craftax fitting or production changes. Conditional
forecasts and episode-level proper scores are the evidence, not training loss.

## 5. What the cited papers actually support

The primary-source ledger is SOURCES.md. DBC shapes encoder geometry using
behavioural supervision; it does not restrict the encoder to perception. Its
practical Gaussian/on-policy approximation and specified reward family matter.
SODA combines view consistency with RL gradients and supplied transformations;
it does not establish that consistency alone preserves every consequential cue.

Denoised MDPs' exogenous-variable removal requires independence from controlled
state and specific reward factorization. It explicitly warns that being unaffected
by actions is insufficient. Its abstraction is for a narrower control criterion
than faithful arbitrary-consequence prediction. Its training includes observation
reconstruction; it is not a reconstruction-free recipe. Its Section2.3 already
warns that predictive objectives can preserve correlated nuisance, so that broad
warning is not a new theoretical claim here. Causal-state representations
support predictive history summaries but do not remove the need for action
coverage or identify unseen counterfactuals from passive data.

Therefore the component division is a sensible engineering hypothesis, not a
theorem about which neural module must hold each distinction. A frame encoder
cannot alone tell whether an ambiguous visual change is a real change or an
outlier; history can disambiguate it. A recurrent model cannot recover a phase
cue erased by an invalid invariance.

## 6. D4MJ / WHITEBOARD implications

I agree with combining validated perceptual equivalence and history-based,
consequence-grounded sufficiency. I do not infer that replacing Raw is the next
established fix. R68 has Raw/MoP backbone zombie AP.987/.986 but matched D-class
shifted-camera persistence AP.353/.200 and zombie arrival AP.233/.155 at its
registered budgets. These are one encoder/downstream seed pair, T6,H1 comparisons,
not general evidence against all encoder objectives or a PI-recursion experiment.
Raw's static AP also does not prove all temporally useful information is present.

R55's60.6% persistent-content drift and26.7% unseen-terrain shares are target-change
energy on its fork panel, not measured current PI gradient fractions. They motivate
checking geometry/allocation but cannot alone locate the current bottleneck.
The drift category also does not establish that every included phase/context cue
is disposable; relevance depends on its future effects and the chosen queries.

For WHITEBOARD9 question1, the original positive is now bounded by an actual
failure under persistent and transient distractors; valid views help but do not
recover the full distinction. Question3 gains a warning about contextual retention:
good immediate forecasts coexist with poor regime accessibility. The study does
not answer compact chance(question2), spatial addressing(question4), or actor
benefit/sample cost(question5). The binary guessing readout is only a defined
small decision diagnostic.

The refined generic requirement is **compact recurrent state, preserving specified
controlled future laws across validated appearances**. Without specifying the
future-query/task family and valid view relation, "what matters" is circular.
Predicting every raw future rewards nuisance; an ungrounded co-adapting latent
target can instead remove useful distinctions. OBJECTIVE_REFINEMENT.md separates
these cases. This is a contract to make precise, not a newly selected loss.

A frozen-Raw projection could isolate geometry once its valid views, fixed
predictive targets and short recursive consequence tests are specified. The
present evidence justifies that controlled question, not a projector replacement,
BN/LN change, new architecture, or a claim that the encoder alone is responsible.
No further training is launched by this report. The multiple-delay versus
next-step comparison remains tested only in the earlier scalar setting; no claim
is made that delayed queries never help at higher dimension.

Authoritative evidence: PROTOCOL.md, SCORING_NOTE.md, EXACT_ARGUMENT.md,
results.json, aggregate.json, test_predictions.npz, exact_results.json,
secondary_results.json, READER_NOTE.md/reader_results.json(post hoc),
source_archive.json and integrity.json. Registered primary scores are distinct
from frozen secondary summaries, post hoc localization and mathematical examples.
