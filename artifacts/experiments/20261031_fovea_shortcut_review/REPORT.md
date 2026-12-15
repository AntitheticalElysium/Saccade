# Does fixation teach a shortcut? Frozen-checkpoint investigation, 2026-10-31

**Verdict:** P1-F has a strong, unnecessary dependence on the *current viewing choice* when predicting physical
counter gains. The action still matters: the experiment rejects the simpler explanation that looking at a counter
alone makes the model invent a gain. This is evidence of a view-specific gate for applying a learned consequence,
not evidence that all of the fovea's gains are fictitious. A learning-progress chooser could help, but self-choice
alone does not guarantee removal of this dependency.

## Design and validity

`PLAN.md` was written before the evaluations. Models remain frozen: original P1 world 1 and P1-F checkpoint 10.
The canonical package and training recipes were not edited. The later user clarification identifies P1-F2 as a
concept, not a canonized implementation: learning-progress-driven fixation before value-of-information attention.

- 192 input-selected dev prefixes: 96 wood, 96 drink; half start at zero, half at a positive counter. 91 wood and
  79 drink episodes; some episodes supply both kinds. Selection prioritizes episode diversity and uses no generated
  outcome. The population is balanced diagnostic attempts, not natural-frequency actor performance.
- Recovered simulator state before each action; DO and NOOP stepped with the same recorded environment key. All 192
  DO renders match the recorded successor **exactly, max pixel difference 0**. DO raises the counter in all 192;
  NOOP raises none (wood unchanged in 96; drink unchanged in 93, naturally down one in 3).
- Both models, both real-prefix gaze policies, both physical actions, three next fixations, four futures each:
  **18,432 generated successors**. The next fixation is either the rule's window, a different valid counter-covering
  window, or map centre (3,4). The alternative covering window shifts the centre's row from 7 to 6. It does not
  crop any part of the counter cell.
- Within each comparison the past percepts, predicted beliefs, action and noise draws are fixed. The entire next
  percept is sampled from noise. No actual successor tokens, true future glimpse or partially corrupted target are
  supplied to generation. All gaze/token positions agree with the actual requested view.
- NOOP changes both the generator action and the belief's action consistently. Full-prefix replays from the stored
  tokens differ from the earlier stored, half-precision beliefs by at most 0.65% relative L2 for P1, 0.89% for P1-F;
  both DO and NOOP use the recomputed belief. Current-fixation comparisons use exactly the same belief.
- Reused checkpoint-bound, previously qualified periphery counter readers. On all real simulator successors their
  counter classification is **100% correct**; 99.35% lie inside their real support. Unknown generated tokens are
  reported separately and never counted as verified successes. Independent check of P1-F's own pixel decoder:
  **100% correct** at both counter-covering crops, both actions, both counters (768 real crop/counter cases).
- 2,000 episode-bootstrap replicates for paired intervals. Intervals describe this frozen-model diagnostic
  population and finite generated samples, not variation across independently trained worlds.

## 1. Changing only the next fixation changes the predicted physical gain

Guided real prefixes; DO action throughout. Verified +1 in generated **periphery**, not just the selected glimpse:

| Counter / world | Rule crop | Another crop containing the same counter | Map crop |
|---|---:|---:|---:|
| Wood, original P1 | 14.3% | 14.1% | 14.8% |
| Wood, P1-F | **83.6%** | **7.3%** | **0.0%** |
| Drink, original P1 | 10.7% | 8.9% | 9.9% |
| Drink, P1-F | **64.6%** | **12.0%** | **0.0%** |

P1-F rule-minus-other-covering-crop: wood **+76.3 percentage points [70.4, 81.9]**; drink **+52.6 [45.3, 59.7]**.
Read the exact original-P1 entries from `summary.json` if rounding is material. The effect persists with random
histories: wood rule 84.1%, other covering crop 12.2%, map 0%; drink 64.8%, 11.2%, 0%.

Unknown shares do not explain the collapse. For wood the rule's verified lower bound is 83.6%, while even counting
EVERY unknown at the alternative crop as correct gives only 15.9%. For drink those bounds are 64.6% versus 28.1%.
Raw nearest-value assignments and P1-F's generated-glimpse pixel readout show the same pattern: under DO, rule / other
covering crop pixel +1 is wood 95.3% / 11.7%, drink 77.6% / 18.0%. Pixel assignment is secondary, without a support
filter; the qualified periphery reader remains primary.

Because no new observation has been supplied when the generator's next fixation is selected, both conditions have
the same information about the physical next state. Looking cannot physically cause or prevent a counter gain in
Craftax. These comparisons demonstrate a violation of that passive-view marginal consistency in the learned model.
They do not require a nonexistent pixel-perfect conditional generative oracle.

## 2. Action remains necessary: looking does not blindly trigger a gain

P1-F NOOP: **zero verified periphery +1 among 4,608 generated successors**, across both histories, all fixations and
both counters. 4,510 / 4,608 are readable; the remaining 98 stay unknown. Mean native positive-event probability
is 8.36e-7. A few generated-glimpse pixel assignments misread a gain; we do not claim universal absence of errors.

Thus the supported pattern is approximately **appropriate action AND expected viewing choice**, rather than a
fixation-only event detector. It is misleading to say the model has learned no action-conditioned dynamics or that
every positive guided result is merely a fabricated reward. Its failure is that a legitimate consequence is often
suppressed when the viewing choice changes.

## 3. The reward readout also depends on view, even with real successor evidence

Same prefix, DO, actual simulator successor re-encoded correctly at each crop:

| P1-F actual reward-bin NLL | Rule crop | Other counter-covering crop | Map crop |
|---|---:|---:|---:|
| Wood contexts | 0.0036 | 0.3507 | 0.5659 |
| Drink contexts | 0.1339 | 0.7648 | 1.1892 |

Both covering crops preserve the count, as checked by the model's own decoder. Therefore a loss of access to the
counter itself cannot account for this contrast. The readout's binding/use of the view-specific percept changes.
Other crop content legitimately changes too: this is a valid whole-crop comparison, not a proof that the explicit
fixation mask alone is responsible. It does not distinguish the mask, crop token position, contextual fovea
features or nonlinear head interactions.

## What is established and what is not

Established: this frozen P1-F has large current-view dependence for wood/drink consequences; the dependence exists
with real readout inputs and generated physical-state marginals; changing only past gaze has a much smaller effect
on periphery counter gains here; action remains important. Original P1 is a useful negative sensitivity control for
view dependence, despite its much worse absolute counter prediction.

Not established: the exact internal shortcut pathway, how much is due to guidance versus the decoder change, the
cause of broad map/entity regressions, what a second training seed would do, whether a learned chooser will repair
it, or actor performance. Alternative crop/action combinations are legal but can be rare or absent under Q=1
guidance; that missing generalization is precisely what this test reveals. The tests establish current behavior,
not that every learning algorithm would fail under the same data policy.

## Implications for the proposed learning-progress fovea

The concept has direct precedents: Oudeyer/Kaplan/Hafner's Intelligent Adaptive Curiosity moves attention between
learnable regions, while Graves et al. use progress signals for a changing curriculum. Neither establishes that
replacing a hand rule with a learned chooser automatically removes policy confounding.

Before selecting an implementation, settle four contracts:

1. **Information and timing:** the chooser must act on information available at that point in imagination. Choosing
   a crop using the realized next-frame loss can leak the next outcome through the fixation if the generator is
   trained to condition on it but must choose before observing that outcome. Training targets may be retrospective;
   the chooser's inputs and deployment sequence must be explicit.
2. **Coverage:** keep genuine exploration/revisits so an action/context appears with multiple gaze choices. Moving
   away as progress saturates helps break the permanent one-context/one-window association, but does not ensure
   adequate support in each consequential context.
3. **Progress:** evaluate improvement on separate samples and a common reference, including other gaze choices.
   Same-sample loss reduction can reward fitting noise or a convenient cue. Changing encoder geometry also makes
   raw latent loss differences ambiguous unless the reference is controlled. Graves et al. explicitly distinguish
   same-sample prediction gain from fresh-sample progress and analyze the former's variance bias.
4. **Success:** retain the present passive-view/action tests as evaluation, alongside perception, coherent
   generation and eventually actor performance. Better selected-crop loss alone is insufficient. Value of
   information can improve later decisions; it should not let a viewing action change the immediate physical
   reward marginal before a new observation is received.

This recommends a design discussion, not an unreviewed training intervention. No new training was launched.

## Reproduction and operational notes

`prepare.py` recovers the selected simulator branches; `evaluate.py` runs paired generation/readout;
`verify_real_crops.py` checks current visual evidence; `analyze.py` writes per-condition and paired bootstrap
statistics; `plot.py` renders the standalone figure. Raw samples are in `samples.npz`; branch selection, exact
successors, checks and source/checkpoint/reader hashes are beside them. All commands use the project venv, with
`JAX_PLATFORMS=cpu`; only model evaluation uses CUDA.

An initial smoke process aborted during PyTorch import with its non-monotonic ApproximateClock assertion; retry
passed. The first full attempt exhausted GPU memory before collecting any full-test samples because the audit
driver inadvertently recorded gradients in its context-cache construction. Added `@torch.no_grad()` to the driver
and reran the unchanged scientific comparisons. Failed logs are preserved. The successful evaluation peaked at
0.469 GiB allocated CUDA memory. Canonical training/model code and checkpoints were not changed.

Sources: [Bad Habits, Suau et al.](https://rlj.cs.umass.edu/2024/papers/RLJ_RLC_2024_216.pdf);
[Intelligent Adaptive Curiosity, Oudeyer et al.](https://www.pyoudeyer.com/ims.pdf);
[Automated Curriculum Learning, Graves et al.](https://proceedings.mlr.press/v70/graves17a/graves17a.pdf).
