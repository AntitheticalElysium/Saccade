# What biological memory and prediction imply for D4MJ

Independent research,2026-10-19. User question: can biological principles help
define what a general reconstruction-free world model should retain and how it
should retain it? Visual nuisance may also be addressed through encoder/data work.

**Judgment:** biology supports distinguishing sensory tolerance, selection for
future use, and contextual/episodic retention. It does not supply a universal loss
or justify mapping brain regions directly onto new neural modules. The useful
direction is to train and test later predictive use of information, including
appropriate belief revision, rather than reward stable vectors, surprise or
immediate reward prediction alone.

```mermaid
flowchart TD
    O["Observations across views"] --> V["Evidence with appropriate sensory tolerance"]
    V --> B["Current belief and uncertainty"]
    A["Actions / self-motion / context"] --> B
    M["Bound experience: what occurred in which context"] <--> B
    B --> Q["Future evidence and consequences"]
    G["Goals and learned future usefulness"] --> R["What to retrieve and rehearse"]
    R --> M
    Q -. "Delayed predictive use teaches retention" .-> M
```

These are functional responsibilities. The diagram neither requires separate
networks nor identifies a neural implementation of our desired objective.

## 1. What was actually examined

Twenty-seven distinct primary papers were screened. Fifteen manuscripts were
archived with extracted text/hashes, and relevant methods/results/limitations were
read. Some additional primary texts were examined on the web; other screened
sources support only their abstracts/excerpts. `SOURCES.md` distinguishes these
reading levels and empirical evidence from computational theories. This is a
targeted research pass, not a complete neuroscience review.

One new, predeclared CPU-only diagnostic was executed: exact Bayesian inference
in a generic hidden Markov process. It uses no Craftax data, no model fitting and
no neural training. The four earlier objective counterexamples were not repeated.
The existing PI memory GPU evaluation continues independently. No active/pinned
experiment source, checkpoint, budget or sealed data was changed.

## 2. Sensory tolerance can be learned without an immediate reward teacher

Altered visual correspondences reshape primate object tolerance. The most fully
inspected reward-control study, Li & DiCarlo2012[B16], manipulated reward magnitude
and its temporal relationship to visual exposure in two macaques. Tolerance
learning continued under the tested contingencies. Incorrect image pairings also
produced incorrect equivalences. These observations support a sensory learning
route based on experience statistics, with finite experimental scope and power.

**Engineering inference:** a better encoder or more appropriate visual experience
could reduce an appearance burden independently of the world objective. But
variation alone does not identify correct equivalences. Preserve physical state
changes, action effects and address information while varying appearance. Our
tested R68 recipe remains negative; the biology does not overturn that result.
It also does not justify treating all adjacent frames or lighting changes as
invariant. Recognition tolerance does not require erasing position from the
entire information state.

## 3. Task relevance is learned, and episodic retention is broader than current relevance

Leong et al.[B01] combined eye tracking, fMRI and choice modeling in25 retained
participants. Attention affected both valuation and modeled learning, while
feedback changed attention. This supports reciprocal selection/learning in that
task, not a unique plasticity rule. Humans had explicit tasks and reward feedback;
they were not identifying usefulness from raw predictability alone.

Horner et al.[B03] found that relations among learned event elements supported
dependent retrieval and incidental reinstatement. This matters because currently
unqueried detail can belong to a useful episode. Context binding is a plausible
way to keep more than an immediately rewarded summary. Their associative
manipulation and fMRI do not prove that every memory is accurate or that we need
a particular attractor architecture.

**Engineering inference:** avoid compressing the belief solely toward today's
reward estimate. Protect broader future evidence if we want later queries and
transfer. Conversely, storing all visual detail permanently is not a principled
finite-capacity solution. The query/task distribution remains an explicit choice;
neuroscience does not eliminate it.

## 4. Surprise does not determine what should persist

Nassar et al.[B02] experimentally distinguished persistent changes from transient
oddballs in39 humans. Surprise had opposite relationships with updating across
contexts; P300 magnitude also related to updating differently. This is stronger
guidance than a generic novelty analogy, but it does not identify an optimal
neural filter. Crucially, reduced updating of a persistent estimate does not mean
the current surprising observation is irrelevant to immediate behavior.

**Engineering inference:** a large residual can indicate observation corruption,
an important realized event, an unknown fact or an outdated model. A surprise
bonus, residual threshold or learned variance cannot classify these roles without
appropriate context and grounding. Avoid suppressing uncertain consequences as
if they were noisy pixels.

### New CPU falsification: equal surprise, opposite correct updates

Protocol: `PLAN.md`; code: `surprise_context_cpu.py`; outputs:
`surprise_context_results.json` and `surprise_context_arrays.npz`.

Use two binary hidden-state processes. One has frequent persistent state flips
and little observation corruption; the other reverses these probabilities.
Starting from a known previous state0, observe1:

| Quantity | Change-dominated | Noise-dominated |
|---|---:|---:|
| Persistent flip probability | .08 | .02 |
| Observation corruption probability | .02 | .08 |
| Probability of the surprising observation | .0968 | .0968 |
| Posterior probability current hidden state is1 | .809917 | .190083 |
| Probability next observation is1 | .749917 | .250083 |

The same surprise and same current symbol require opposite forecasts depending
on context. A forecast using only those two quantities cannot match both; its
worst-context absolute probability error is at least.249917. This is an exact
mathematical statement under the specified models, not an empirical brain or PI
result.

The registered simulation then used8,192 independent160-observation episodes.
The model parameters were supplied, while the episode's regime was initially
unknown. Exact filtering used only the lastK observations before the final target.
There was no training, model selection or future conditioning.
The forecasts are probabilities, not fractional physical states fed back as
sampled worlds; this diagnostic does not test a generative rollout operator.

| Available observations K | Regime identification | Future-observation Brier | Hidden-state Brier |
|---|---:|---:|---:|
| 1 |49.50% |.120508 |.089105 |
| 15 |69.43% |.106228 |.069380 |
| 63 |88.79% |.103389 |.065776 |
| 159 |97.45% |.102775 |.064419 |

At63 versus1, paired episode-bootstrap Brier differences are −.017118
[−.019861,−.014274] for future observations and −.023328
[−.026519,−.020265] for hidden state. The known-regime control at63 has observation
Brier.102005; its advantage over the unknown-regime filter is.001385
[.000571,.002177]. Regime identification and forecast benefit are different
quantities: a large classification gain need not imply a proportionally large
forecast or decision gain.

The filter agrees with independently enumerated length-three hidden paths to
1.67e−16. Bootstrap resamples episodes,2,000 draws. Both regimes have the same
single-observation marginal. Thus, no independent single-frame encoder can recover
their identity from these observations; temporal statistics can help. This does
not show that a neural model will learn the filter, that these rates describe
Craftax, or that any continuation budget suffices. It does show why sensor
tolerance and persistent-state inference cannot always be collapsed into one
frame-encoding problem.

## 5. Persistent information need not remain continuously visible in the code

Rose et al.[B04] recovered evidence for potentially relevant unattended memories
using TMS, with controls for information dropped from the task. Category-level
decoding and the proposed synaptic mechanism have explicit limitations. The
conservative inference is functional: later availability can outlast easy current
decodability.

Schuck et al.[B07] found hidden task-state information in human OFC; Courellis et
al.[B08] related hippocampal representational geometry to successful inference.
These task-specific recordings support context-sensitive representations, not a
complete biological scene simulator. In particular, the latter study uses a
structured reversal task and pooled neuronal analyses, not a demonstration of
learning general physics from unconstrained experience.

**Engineering inference:** evaluate whether old evidence still improves the right
forecast after delay, movement and feedback. Do not equate a failed reader, hidden
state drift or a long input window with the absence or presence of useful memory.
This supports the existing native/belief/reset comparisons, while leaving the
specific memory architecture open.

## 6. Retrospective teaching and replay are promising, but their interpretation matters

Braun et al.[B05] observed reward-related prioritization of preceding neutral
objects after a delay, with post-encoding rest effects. This supports delayed
selection; their study does not directly establish replay or dopamine as its
cause. Liu et al.[B06] found MEG sequences reorganized according to learned
structure, with considerable prior training/instructions. Replay is therefore
not necessarily a literal replay of raw sensory order.

Mattar & Daw[B09] provide a useful normative distinction: prioritize memories
according to likely future use and potential decision improvement, rather than
prediction-error magnitude alone. Exact gain is computationally unrealistic in
their own discussion. And Gillespie et al.'s primary abstract reports replay
content dissociated from the next choice in their task. These findings prevent
treating any observed replay as proof of planning benefit.

**Engineering inference:** information may need to remain eligible for teaching
until its later use/outcome reveals its importance. This is a demand on examples,
credit paths and rehearsal, not evidence that more replay, a surprise sampler or
H4 point regression is the correct repair. Replay improves decisions only if the
replayed model and its update are useful.

## 7. Concrete brain-inspired computational models do not settle our objective

Complementary learning systems[B11] distinguish rapid experience storage from
slower generalization. Sun et al.[B12] formalize why indiscriminate consolidation
can overfit unpredictable targets. Their linear teacher/student analysis should
not be confused with forgetting a useful random fact inside an episode.

TEM[B13] is especially relevant: it binds reusable structure to episode-specific
sensory content using a learned model and fast memory. But its reported
experiments use noiseless inputs and deterministic means; its optimization
excludes previously unseen vertices. This is a useful addressing precedent,
not evidence that it solves our stochastic innovations, nuisance or actor problem.

Fang & Sims[B15] provide behavioral evidence consistent with efficient
representation learning. Their fitting procedure and task do not identify the
best world-model loss. Stachenfeld et al.[B10] model predictive occupancy maps;
these expected, policy-dependent quantities are not coherent sampled futures.

Even biological interpretations need controls. Muzzu & Saleem[B14] show that
some apparent mismatch responses can arise from sensory/motor tuning, while
allowing genuine mismatch responses under better controlled conditions.
Squire et al.[B17] report spared future narrative construction in a lesion group,
contrasting with earlier amnesia studies. These observations weaken simple claims
that a single prediction-error circuit or hippocampal component is a universal
imagination mechanism. We should adopt testable computational principles rather
than use anatomical resemblance as validation.

## 8. What objective does this support?

The strongest candidate specification is **future-useful predictive retention**:
predict grounded future evidence and native outcomes, keep information usable
when it disappears from view, and revise uncertainty according to evidence and
context. Sensory tolerance may be learned alongside or upstream of this.

This adds three concrete requirements to the earlier objective contract:

1. **Separate information use from immediate visibility and immediate reward.**
   Train/evaluate later predictions that require the old observation. Reserve
   broader evidence if later tasks are unknown.
2. **Distinguish updating current state, learning shared dynamics and learning
   the observation process.** An observation can be important now without changing
   a long-term regularity; a random new fact can be worth retaining now without
   having been predictable before it occurred.
3. **Require contextual retrieval and compatible recursive updating.** Good static
   features, reward estimates or event marginals cannot substitute for these.

`OBJECTIVE_REFINEMENT.md` specifies generic targets, a normative future-query
benefit definition, and one narrow separating benchmark. This is not a proposal
for five new loss terms. Observation/action/native-outcome signals and relational
or temporal structure can define the obligations without semantic Craftax labels.
The data must still identify them. No universal coefficients or best practical
optimization method have been established.

## 9. WHITEBOARD traceability

| WHITEBOARD8–9 requirement | Evidence-supported implication | Still unresolved |
|---|---|---|
| Separate nuisance, predictable change, chance and unknown content | Sensory tolerance and context-dependent updating are distinct; surprise alone cannot identify the role | A validated evidence target/invariance relation for D4MJ |
| Compact coherent chance | Distinguish realized useful information from reusable regularities; assess full dependencies | Biological evidence does not determine chance size or prove our movement-only entropy estimate suffices |
| Reconstruction-free retention of sparse/fast content | Task-sensitive selection plus broader episodic/future evidence; later use must supply teaching | Which tractable grounded objective actually learns this at our budget |
| Memory addressing during imagination | Cue/context-based retrieval and functional retention; copying vectors is only one mechanism | Spatial retrieval under generated addresses and feedback, with both PI seeds |
| Faithful decisions at low cost | Prioritize useful computation, and measure downstream benefit separately from replay/recall | Sampling cost and actual decision gain; no actor readiness result |

The research strengthens WHITEBOARD's functional formulation. It does not show
that the uncertainty roles must occupy separate architectural modules, that Long
Mamba is sufficient, or that a new encoder would be enough. The current memory
study remains a fixed-budget continuation test, with its already declared limits.

## 10. Decision and empirical boundary

Keep the encoder/data route open for appearance tolerance. Center the world
objective on later predictive use, contextual revision and coherent consequences.
Before another expensive comparison, make one candidate satisfy the factorial
delayed-retrieval/forecast specification in `OBJECTIVE_REFINEMENT.md`, with matched
controls and distinct state/event/observation scores. The exact diagnostic here
only validates one logical separation; it is not a neural objective contest.

No PI performance improvement, brain-derived loss coefficient, architecture
selection or actor result is claimed. Existing memory measurements continue;
the held stochastic-generator campaign was not restarted.
