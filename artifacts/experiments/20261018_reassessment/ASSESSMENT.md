# Research reassessment — return to decision-useful dynamics

2026-10-18. WHITEBOARD read in full. All 13,529 NOTEBOOK lines reviewed through four contiguous full-reading assignments; selected load-bearing source and result files independently checked. [Coverage and pins](MANIFEST.json), [recent history](recent_history.md), [middle history](middle_history.md), [early history](early_history.md).

```mermaid
flowchart TD
    O[Objective: reconstruction-free imagination that improves decisions within 6 GB]
    O --> E[Encoder detour: tested patch-training recipe gives no downstream gain]
    E --> X[Archive mechanism findings; retain Raw input for current comparisons]
    O --> D[D: spatial Mamba with deterministic soft copy / generate]
    D --> I[IC: inferred chance + coordinated local reassignment]
    I --> P[PI: hard scroll / exact copy / inferred edits + chance]
    P --> N[PI_ENTER: sample content at never-seen entering cells]
    D --> R[Strongest measured learned-world consequence baseline]
    P --> S[Strongest established persistent scene; decisions disappoint]
    N --> U[Arrivals improve; decision value not measured]
    S --> H[Graded consequences from belief: promising diagnostic; not a validated integrated controller]
    R --> Q[Next question: does better scene dynamics add chosen-action value at a fixed compute cost?]
    H --> Q
    U --> Q
```

**Decision: pause encoder research and return to dynamics.** Part B was not formally a negative: its registered local-geometry suspicion criterion was met. That does not make another encoder ablation the best use of the research budget. We do not need to explain every failure before moving on. The question we set out to answer was whether patch-trained representations improve downstream dynamics. **For the tested MoP recipe, they did not.** The mechanism assay identifies competing local pressures, not an intervention with demonstrated decision value.

The broader thesis remains open. We have useful, separately measured components, but **no model has demonstrated all of compact coherent chance, nuisance rejection, sufficient memory, persistent epistemic content and improved control together**. The main risk now is combining favorable numbers from different checkpoints, readouts, panels and evaluation-only substitutions into an imaginary finished architecture.

**What to do with Part B.** Preserve the result as a bounded explanation candidate, then stop spending encoder compute for now. Patch SIGReg worsens the local transport ratio at 4/4 paired checkpoints; shared CLS SIGReg at 3/4. Both signs survive removing saved-second-moment scaling. Prediction terms compensate, position-variance/reader effects are mixed, and transport improves from encoder 1k to 4k while the earlier semantic-readout failure worsens. Shared CLS SIGReg also exists in Raw. These facts do not predict that removing SIGReg, detaching targets or replacing normalization improves D. [Completed Part B](../20261017_backbone_mechanism_review/RESULTS.md)

The matched downstream experiment is the decision-bearing encoder result: Raw-D versus MoP-D, same D learner/data/context/budget, one encoder pair and downstream seed. At the registered endpoints, MoP has **no established consequence gain**, worse camera-aligned persistence and worse motion. This is a negative for that recipe, not a theorem against patch prediction. Equal static AP rules out a simple decoding-ceiling explanation; it does **not** establish that representation geometry is irrelevant. [R68](../NOTEBOOK.md:225)

**The actual architecture landscape.** These are mostly a family tree, not independent competing inventions. Raw/TC/MoP/Full name encoders; direct/residual/corrt name readout heads; attention/fmamba name temporal backbones; D/IC/PI name later dynamics recipes. “Direct” also names a different older MAE system. Those labels must not be pooled.

| Candidate | What actually exists | What it establishes | What remains missing / why it is not the default winner |
|---|---|---|---|
| Canonical Raw/TC LeWM | Projected CLS state, action-conditioned Mamba; joint and Raw H2 bridge checkpoints | Implemented mechanics and completed training stages | Empirical capability components fail; no verified successful LeWM actor here. Separate from patch-state D/IC/PI. |
| Spatial D | Raw backbone-LN patch tokens; spatial attention + slot-wise Mamba; deterministic soft mixture of self, four neighbours and generator; D loss = MSE + .1 MAE + .01 max squared error | Strong consequence information and useful offline first-action choices | Soft latent futures blur/fade mobs; deterministic, so not a coherent sampled transition kernel. |
| IC | D scaffold plus label-free inferred reassignment and a learned chance prior | Perfect measured one-step validity; movement/dependence near real rates; little spurious terrain transport | Deterministic component still fades under recursion, even with supplied chance. |
| PI | Hard global scroll, exact copy, Bayesian edit decisions, sampled reassignment; two 3k checkpoints initialized from the D parent | Large recursive persistence improvement with movement guards; strongest measured persistent scene | Appearance-event erasure, incomplete arrivals, reduced pursuit, hedged consequences, poor full-action choices. |
| PI_ENTER | Same PI checkpoint + a trained 4096-code innovation head; sample only never-seen entering cells | Arrival/census gains without the broad innovation variant's terrain damage | **No verified DV16 decision result.** It does not add a volatile off-screen memory or solve sleep/consequences. |
| PI canvas / sampled edits / broad innovation / stale augmentation / appearance operators | Separate trained heads or evaluation-only variants and substitutions | Localize memory, innovation and appearance failures | Each has specific failures; their strengths were not validated together in one model. |
| LB global RSSM baseline | R2-Dreamer RSSM on JEPA tokens, 60k, two seeds | A real failed baseline | Its posterior readout does not represent mobs. PI beating it does not establish superiority over an adequate evolving latent belief. |
| Proposed spatial predictive belief + graded consequence channel | Principle and partial diagnostic evidence | A plausible synthesis of the measured requirements | Not an implemented, validated integrated model. Do not report it as an existing contender. |

**A descriptive correction matters:** D is not literally a copy-free “regenerating belief.” Its current DV16 load path calls `PairedWorld.reference`, which softmax-blends copy/neighbour/generator candidates. PI replaces soft mixing with explicit hard persistence decisions. Neither is a latent-only RSSM transition; both imagine observation-feature tokens and rebuild bounded history. [D implementation](../20261012_oracle/paired_model.py:104), [PI](../20261015_whiteboard/pi_model.py:67), [DV16 loader](../20261015_whiteboard/dv16.py:58)

**What our strongest dynamics actually buy.** Plain PI versus IC, two seeds, the registered bright H16 panel: persisting-mob score rises **.376/.363 → .726/.706**; one-step validity is 100%; the movement/no-op guards pass. This is a substantive scene-dynamics result, not just copying. PI_ENTER then raises cow arrivals **.023/.002 → .144/.106 per frame**, against real .259; arrivals still undershoot. These results are not decision or actor scores. [R23](../NOTEBOOK.md:2509), [R32](../NOTEBOOK.md:2235), [PI verdict](../../eda/oracle_v1/transport/pi_verdict.json), [ENTER verdict](../../eda/oracle_v1/transport/enter_verdict.json)

The cleanest common decision comparison is **DV16**, not a cross-paper or cross-panel leaderboard. It uses 200 selected DEV opportunity roots, eight observed frames, 17 first actions, a recorded continuation, H16, frozen health readers, and four sampled futures for IC/PI versus one deterministic D future. “Expected safe” is selected-action survival judged by simulator probabilities; it is not episode return or closed-loop actor performance.

| Same DV16 roots, primary HD action choice | Expected safe, all 17 actions | Sleep excluded (diagnostic) |
|---|---:|---:|
| Uniform | .512 | .535 |
| Fixed TRAIN/FIT action prior | .561 | — |
| D parent | **.555** | **.577** |
| IC s1 / s2 | .480 / .529 | .580 / .588 |
| PI s1 / s2 | **.355 / .476** | .566 / .575 |
| One real future | .610 | — |
| Independent-key oracle reference | .715 | .702 |

PI fails both registered decision readings. D is the strongest native learned-world baseline here, but its .555 full-action point estimate is below the fixed action prior .561; it has not established a win over that trivial chooser on this panel. Excluding sleep does not establish a PI advantage over D or IC. Sleep remains in the primary: removing the action that exposes a blind spot is diagnosis, not repair. [Raw DV16 results](../../eda/whiteboard/dv16.json), [R45](../NOTEBOOK.md:1855), [paired R50](../NOTEBOOK.md:1561), [protocol](../20261015_whiteboard/DV16_PREREG.md)

R53 explains why scene quality and this risk score diverge. D's zombie adjacency falls to .02 at depth16, versus PI .35–.40; pursuit is .05 versus PI .25–.30. Yet D's first-step damage ranking is .711 versus PI .597/.616. In these escape roots, much of the useful action signal is immediate, while later damage adds mostly action-independent variation. A model can win this ranking while imagining a poor later world. Conversely, a more realistic noisy future can dilute a four-sample risk estimate. This does not make coherence irrelevant to navigation, gathering, long-horizon control or actor learning; those claims remain unmeasured. [R53](../NOTEBOOK.md:1419), [trace results](../../eda/whiteboard/dv16_trace_analysis.json)

**The graded-belief result is promising, but must be described precisely.** The preregistered R54 ridge heads failed. The post hoc anchored ridge yields roughly .70–.71 immediate-horizon escape ordering from PI's belief, and improves mean-root ordering over its own rollout readout. That is evidence for accessible consequence information, not proof of an integrated decision-capable architecture. Full 17-action safety is still weak and sleep choice is head/seed dependent.

The source also exposes two reproducibility/reporting limits: displayed `auc5` pools comparable action pairs across roots, while reported paired differences/intervals average root AUCs equally. The interval is internally aligned with its own mean-root difference, but is not an interval around subtracting the displayed pooled scores. Secondary MLP initialization is not explicitly seeded; the script saves JSON summaries, not readout weights or per-root risks. A future comparison must lock one estimand and serialize its heads/predictions. This does not invalidate the primary deterministic ridge fit or erase its diagnostic signal. [R54 code](../20261015_whiteboard/multihorizon.py:70), [existing summaries](../../eda/whiteboard/multihorizon_anchor.json), [independent qualification](recent_history.md)

The older history tells the same cautionary story. On a different 1,139-root/149-episode H16 panel, the learned D trajectory readout scores **.669895**, and E22MS with 1/4/16 samples **.632243/.647278/.663383**. Better proper score and Brier did not establish better action value than D. Simulator-only feasibility finds a real but smaller sampling benefit over a coherent mode, **+.0254 [.0086,.0451]**. Neither result licenses treating sampled-scene fidelity as decision success. Absolute scores across these panels are not comparable. [Historical evidence and paths](middle_history.md), [feasibility details](recent_history.md)

**Where we stand against WHITEBOARD §8.**

| Requirement | Established | Still open |
|---|---|---|
| Explicit, compact, coherent chance | IC/PI's coordinated local swaps improve measured joint validity; inferred outcomes train useful priors | Full stochastic dynamics including births, occlusion and off-screen changes; calibrated action-conditioned probabilities in recursive contexts; sufficiency/generalization. The empirical frame entropy has p90 ≈4 bits and tails, so the old ≲1.3-bit shorthand is not a universal budget. |
| Discard nuisance without dropping consequences | Appearance/rendering consumes much target change; patch-training recipe did not improve downstream dynamics | A state/transition/readout invariant to irrelevant appearance while preserving rare consequences. One-shot appearance controls are not compositional solutions. |
| Remember what history determines | Mamba uses older same-slot history; a source-derived full-prefix tracker resolves counters; some real-input cooldown-correlated predictions are strong | Learned sufficient memory in deployed imagination. Fifteen-frame rolling history cannot establish 20–64+-step counter tracking; strong proxy AUC does not identify the hidden cooldown mechanism. |
| Sample unknown content once and persist it | PI retains on-screen content; PI_ENTER samples new entries; a canvas nearly solves static-terrain revisits | A single model that retains its own sampled off-screen world while respecting mob volatility. The tested canvas replays stale mobs; ENTER alone does not retain their off-screen dynamics. |
| Faithful, affordable imagination that improves decisions | Some offline first-action choice gains; D is the current risk baseline; PI has strong scene capability | A coherent model that beats a strong direct belief/risk baseline on chosen-action outcomes and then real control, with measured latency/memory/sample cost. No verified successful D/IC/PI actor result was found. |

For §9's additional questions, label-free separation remains partial, entity-wise compactness is supported only in this domain, reconstruction-free rare-content retention is reader/appearance dependent, imagined memory addressing is incomplete, and the decision/sample-cost tradeoff has not been established for the best current scene model.

**Do not turn the sleep issue into an encoder diagnosis.** Our prior CPU audit found the “384 ready-zombie transitions” were 350 unique already-sleeping states in 332 TRAIN episodes, not 384 independent sleep decisions or exact hidden-readiness labels. The existing opened DEV forks already show the delayed counterfactual: among 111 eligible roots/84 episodes, death probabilities SLEEP versus NOOP are **.099/.108 at H1**, **.897/.281 at H8**, **.983/.571 at H16**. This is strong evidence for the missing delayed consequence, but not evidence that TRAIN coverage caused the model failure. No extra evaluation panel is needed merely to rediscover that hazard. [Independent coverage audit](../20261016_independent_open_questions/REPORT.md)

**My recommended next experiment is one frozen-model decision-and-cost comparison, not another encoder intervention.** Its question is: *does PI's better scene, with consequences read as expectations, produce better selected actions than D or a direct history/action readout at an equal inference budget?* Include PI_ENTER as a separately named secondary variant because its decision value is genuinely unmeasured. Use current D/IC/PI checkpoint identities, no world retraining, identical observed-history and action conventions, fixed TRAIN-only readout fitting, full 17-action choices, and 1/4/16-sample costs. Judge selected actions with independent simulator keys and episode-paired uncertainty; keep H1 versus delayed outcomes and sleep strata explicit. Use already available scene measurements on those same decision rollouts as explanations, never prerequisites to the decision result. The detailed [evaluation brief](NEXT_EVALUATION.md) specifies the comparison and decision rules.

This should lead to an actual short closed-loop replanning/control number against BC and the direct consequence chooser, rather than another series of token gates. The existing DV16 first-action numbers cannot substitute for it. An imagination-trained actor remains a separate subsequent claim, not something an offline probe has already validated. The existing opened panels support engineering and exploratory comparison; a frozen protocol must precede any fresh confirmation. Existing sealed evaluation sets remain untouched.

**How the result should change our choices:** a PI decision gain over D/direct risk would justify focusing on the dynamics architecture and its remaining failure strata. A tie would mean the scene improvement has no established dividend on that task; retain D/direct risk there and test persistence only where map evolution or longer history can affect the choice. A failure localized to rare action consequences would prioritize coverage/consequence learning, not another encoder search. Better census, latent accuracy or calibration alone would not change the choice.

Two administrative facts also prevent overclaiming readiness. The current canonical M4 mechanics exist, but its M03 report says insufficient coverage / `m4_authorized=false`. The Raw H2 report's top-level `continue_h16` conflicts with five failed capability components and validated depth1; it is not empirical actor readiness. These are separate from the research D/IC/PI checkpoints. [Verified canonical status](early_history.md)

I checked host activity at 08:29–08:30 Sydney: no research Python training/evaluation process was observed, and `nvidia-smi` listed only graphics processes. No claim is made about future scheduled jobs. This reassessment used parallel reading and CPU artifact analysis; **no new model training, GPU inference, simulator collection, active-source edit or sealed-set access occurred**. WHITEBOARD and NOTEBOOK are unchanged.

The primary literature supports the evaluation distinction rather than choosing our architecture for us: Ni et al. distinguish predicting a latent expectation from a next-latent distribution, and pair self-prediction with reward sufficiency. Stochastic MuZero combines inferred chance/afterstates with policy/value/reward objectives and planning. Neither says token predictability or coherent samples alone establish useful control. [Ni et al., §2–4](https://arxiv.org/html/2401.08898v3), [Stochastic MuZero author explanation](https://www.julian.ac/blog/2022/05/15/planning-in-stochastic-environments-with-a-learned-model/)
