# Spatial history as part of Saccade's belief

**Discussion draft, 2026-11-16.** Candidate architecture, evidence and
falsification tests. The research pass, implementation, decision thresholds
and run budget are open.

## Question

Can one shared belief preserve local evidence in a form the denoiser can
read, while Mamba integrates that evidence with actions, outcomes and the
rest of the scene? This would give the world model access to predictable
details even when they are rarely rewarded. The actor could query the same
evidence when it matters to a decision. Two histories can look identical now
and still call for different actions. In a constructed low-drink cohort,
changing only thirst phase changed the 16-step return advantage of drinking
now by +0.036 [0.017, 0.056]. The frequency of that effect in natural play
remains open. [Thirst counterfactual](../NOTEBOOK.md#2026-11-13--independent-review-of-token-forecast-round-2)

## What led here

- **G1 can learn to use a readable local history.** With exact per-cell
  recency routed directly into the denoiser, and the encoder and Mamba
  frozen, F6.1 rose from 0.7% / 0.7% to 79.3% / 0% on the matched
  awake-energy due/delayed pairs. On recorded prefixes, the adapted model
  drew awake energy, drink and food drops at 79.7%, 56.0% and 60.1%, with
  quiet-frame false alarms under 3%. This demonstrates one-step uptake of
  the cue. An equally long plain-G1 control is still missing, especially
  for attributing gains on mining. Updating recency from the model's own
  imperfect percepts is a separate test. [F6.1 dissection, checks 17–18](../20261115_f61_dissection/RESULTS.md#check-18-still-learning-to-most-of-the-cue-recency_longpy-recency_longjson-recency_long_cataloguejson)
- **Keeping time, reading it and learning to write it are distinct.**
  With local event histories supplied, fixed real and rotating S4D
  both reached about .94 awake-energy AP with a fitted nonlinear reader.
  Their linear APs were .15 and .90. Legendre with 16 coefficients reached
  .73 linear AP. At 3,000 updates in the learned screen, global Mamba-2
  reached .451 awake-energy AP under digit-only supervision versus .038
  under all-cell supervision, while global all-cell Mamba-3 reached .039.
  This single-seed screen used a patch-change head and compares particular
  input and readout choices. It leaves room for a better learned global
  interface. [Fixed-basis tests](../20261116_temporal_memory/RESULTS.md#measurement-2-the-ssms-eigenvalue-structure-decides-time-readability-ssm_basespy-ssm_basesjson) · [Learned screen](../20261116_temporal_memory/architecture_seed1.json)
- **Fine evidence has an analogous routing problem.** Actual crops
  raised night entity macro recall by 3.3–8.9 points in frozen readers
  that already had the coarse scene, recent context, prior and action.
  Gains after belief mixing were much smaller and reader-dependent.
  This motivates a location-preserving write. It leaves open whether
  the world model would use it in a later prediction. [Fine-evidence audit](../../../saccade/design/P2_READINESS.md#8-conditional-fine-information-completed-follow-up-2026-11-02)

## Candidate data flow

Keep spatial history and global Mamba state inside one belief. Spatial
history retains observation evidence at an address. Mamba integrates
evidence across addresses with the chosen actions and observed outcomes.
G1 can read the relevant local history alongside the global context.
Decision and outcome heads can query the same belief for evidence they
need, including phase when it changes an action's consequences.

~~~text
completed percept at t
  coarse tokens ──► write local evidence across the grid
  fine glimpse  ──► refine evidence at inspected locations
                              │
                        spatial history
                      ╱                 ╲
             global Mamba          addressed G1 read
                      ╲                 ╱
                 next-percept prediction given action
~~~

The fine write is the proposed privileged route. It keeps the crop's
content and location together through a step boundary, before the global
projection. The first coarse-history experiment exercises the local write
and read without exercising this fine path. Fine appearance evidence needs
a representation of its own within the local entry. A low-dimensional
timing basis is a candidate for *when* a local change was observed.

TSP predicts the new crop before that crop is available to the writer.
It can use the prior history at the fixation, Mamba context and current
coarse evidence. The completed glimpse can then refine what is known at
that location. Gaze changes which locations have fine evidence. The writer
needs visibility and reliability so a missing fine observation does not
look like a physical change. During generation the prior history is fixed
across sampler evaluations. The completed percept updates it once, with
the same observation update as in real experience. Writers use percepts and
causally available alignment information. Simulator labels are reserved
for evaluation. [Existing perception and step contract](../../../saccade/design/STEP_SPEC.md#2-real-step-world-training-on-the-corpus)

## Comparisons and what would change the proposal

| Claim under test | Separating comparison | Result that would count against it |
| --- | --- | --- |
| An addressed history improves native timing. | Compare the existing route, exact recency as a positive control, and a compact history such as Legendre-16. Match the observation signal, starting checkpoint, G1 budget, and addressed conditioning interface where applicable. Measure natural events and matched due/delayed pairs with shared noise draws. | If exact recency works and compact history makes phase readable but the native denoiser gains no due/delayed separation at comparable false-change rates, the tested history and readout have failed. If the positive control fails, revisit the instrument or training budget before interpreting the comparison. |
| The useful state can be maintained in imagination. | Compare clean-prefix one-step behavior with rollouts where only completed generated percepts advance the history. Include quiet false changes, event timing, movement, action effects, entity persistence and danger. Track false writes and address errors. Use the declared P2 exposure to generated inputs when judging robustness. | A one-step gain that regularly disappears through false writes, stale locations or compounding timing errors would undermine the proposed update for imagination. Persistent regression on the world-quality guards can outweigh a clock gain. |
| A fine write improves future physical prediction. | First show that a genuine alternative glimpse adds information conditional on matched coarse evidence, fixation, history and action. Then compare coarse-only and aligned fine writes on a later prediction after gaze leaves, including an irrelevant-glimpse or wrong-location control. | With useful fine evidence established and a validated readout, no location-specific later effect would argue against the write path. Sharper same-frame crops alone would leave the memory claim open. |
| The local history earns its place inside the shared belief. | Compare with a matched Mamba route that preserves local writes or exposes a stronger addressed read. Check native timing and broader prediction under comparable budgets. Where history can change a decision, test whether Mamba or an actor query retains that distinction. | If a simpler Mamba route matches timing, rollouts and fine-evidence uptake at comparable cost, favor that route. If generation relies on a phase that decision or outcome readers cannot access when it matters, revise the shared-state interface. |

These comparisons describe a sequence of questions. Cohorts, budgets,
precision, decision thresholds and nuisance controls should be fixed
before the corresponding experiment. The timing and fine-write claims
are separable. A win on one cannot stand in for the other.

## Open research and design choices

- **Temporal basis.** Compare last-change recency, a compact Legendre
  window, rotating modes inside a structured Mamba block, and CogRNN-style
  multiscale traces. The first comparison should separate temporal basis
  from input routing and readout. Establish effective precision, decay,
  reset behavior and cost at the event intervals we actually need.
  [HiPPO](https://arxiv.org/abs/2008.07669) · [CogRNN](https://arxiv.org/abs/2412.15292)
- **Evidence coordinates and reliability.** Research which observations
  belong to screen-local sensory history and which require remapping to
  world locations or object records. Screen-local timing is the first
  case. Motion, occlusion and foveation need their own alignment controls.
  The biological analogy is stimulus-linked traces across time scales and
  reference frames. It motivates the design without deciding its memory
  basis or update rule. [Entorhinal temporal traces](https://pmc.ncbi.nlm.nih.gov/articles/PMC7443936/) · [Retinotopic attention](https://pubmed.ncbi.nlm.nih.gov/18923041/)
- **Integration.** Determine whether a small local substate feeding the
  existing Mamba and spatial denoiser tokens is sufficient, or whether
  shared spatial and global recurrence inside Mamba offers a better
  accuracy or compute trade-off. Measure read and write cost separately,
  including imagination. [Existing store and record interfaces](../../../saccade/design/STEP_SPEC.md#7-minimal-first-build-m0-user-10-27-minimal-first-defined-components-added-on-measured-need)
