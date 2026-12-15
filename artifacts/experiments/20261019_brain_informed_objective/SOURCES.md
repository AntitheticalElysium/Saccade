# Primary evidence and reading boundaries

2026-10-19. Twenty-seven distinct papers were screened. Fifteen manuscripts are
archived locally as PDF/JATS XML plus extracted text. Relevant sections were read;
this is not a claim to read every appendix or a systematic review of all neuroscience.
`source_archive.json`, `additional_source_archive.json` and
`alternate_source_archive.json` record URLs, timestamps, hashes and failed downloads.
Some public primary texts were readable through the web tool but unavailable to the
archive downloader. A failed fetch is never counted as an archived manuscript.

Evidence types below are important: a fitted behavioral model, fMRI correlation,
experimental manipulation and mathematical model support different claims.

## Core sources with archived manuscripts

| ID | Primary source / local key | Inspected evidence | Boundary |
|---|---|---|---|
| B01 | [Leong et al.,2017](https://doi.org/10.1016/j.neuron.2016.12.040), `leong2017` | Eye tracking, fMRI, choice-model comparisons and leave-one-game-out checks;25 retained participants. Attention weights affect both choices and modeled learning, while feedback alters attention. | Correlation/model comparison does not identify a unique neural learning rule. Relevant dimensions and reward structure are supplied by a laboratory task. |
| B02 | [Nassar, Bruckner & Frank,2019](https://elifesciences.org/articles/46975), `nassar2019` | Results, generative conditions, behavioral/EEG regressions, participant methods;39 humans. Surprise has opposite effects on updating in changepoint versus oddball contexts. | Updating the persistent estimate is different from ignoring the current observation. P300 association does not establish a neural implementation of an optimal filter. |
| B03 | [Horner et al.,2015](https://www.nature.com/articles/ncomms8462), `horner2015` | Closed-loop/open-chain associative manipulation, behavioral dependency and incidental cortical reinstatement;26 retained humans. | BOLD evidence and a matching attractor model do not prove unique circuit wiring or veridical memory. The event-association structure was experimentally constructed. |
| B04 | [Rose et al.,2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC5221753/), `rose2016` | Cue/recue task, TMS/EEG reactivation, dropped-item and lure controls; category-level limitation. | Supports latent accessible memory beyond continuously decodable activation; does not directly identify synaptic weights or prescribe an artificial memory mechanism. |
| B05 | [Braun, Wimmer & Shohamy,2018](https://www.nature.com/articles/s41467-018-07280-0), `braun2018` | Maze/object encoding, reward proximity,15-minute/24-hour and post-maze rest manipulations. | Behavioral retrospective prioritization supports delayed teaching. Replay and dopamine are proposed mechanisms, not directly measured causes in this study. |
| B06 | [Liu et al.,2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6657653/), `liu2019` | MEG sequence decoding, permutation/confound controls and instructed scrambled-sequence task;21/22 retained participants. | Replay follows learned structure rather than only presentation order. Extensive prior training/instructions matter; this is not spontaneous discovery of arbitrary physics from video. |
| B07 | [Schuck et al.,2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC5044873/), `schuck2016` | Hidden16-state task,27 retained humans, OFC decoding and discussion of visible current-age omission. | Task-state information is distributed and selective. Decoding does not establish a complete generative world model or that every relevant fact appears in one region. |
| B08 | [Courellis et al.,2024](https://www.nature.com/articles/s41586-024-07799-x), `abstract2024` | Reversal/inference task,17 patients, instruction contrast and single-unit/pseudo-population methods. | Abstract geometry tracks successful inference; deterministic task structure, subgroup selection and pooling limit causal/general claims. |
| B09 | [Mattar & Daw,2018](https://www.nature.com/articles/s41593-018-0232-z), `mattar2018` | Gain×need derivation, simulations and explicit implementation limitations. | Normative computational theory. Exact gain requires knowing the policy effect of a backup beforehand; it is not a measured, directly implementable brain signal. |
| B10 | [Stachenfeld, Botvinick & Gershman,2017](https://www.nature.com/articles/nn.4650), `stachenfeld2017` | Successor-map formulation, simulated task/policy effects and revaluation discussion. | An expected occupancy map is policy dependent; it does not specify a sampled coherent trajectory distribution or universal spatial addressing. |
| B11 | [McClelland, McNaughton & O'Reilly,1995](https://web.stanford.edu/~jlmcc/papers/McCMcNaughtonOReilly95.pdf), `cls1995` | Computational fast/slow learning argument, interference and interleaved consolidation. | A framework informed by neuropsychology, not proof that D4MJ needs two networks or a hippocampus-shaped module. |
| B12 | [Sun et al.,2023](https://www.nature.com/articles/s41593-023-01382-9), `sun2023` | Teacher–student–notebook derivation, noisy linear assumptions and selective consolidation. | Normative model: excessive transfer can overfit unpredictable targets. It does not imply discarding a newly realized fact needed within an episode. |
| B13 | [Whittington et al.,TEM,2020](https://doi.org/10.1016/j.cell.2020.10.024), `tem2020` | Graph task, structural/sensory binding, Hebbian memory, optimization and BPTT details. | Experiments use noiseless action/sensory inputs and means, with a surrogate CE/squared-error objective; previously unseen vertices are excluded from training loss. Does not establish stochastic invention or branch persistence. |
| B14 | [Muzzu & Saleem,2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8655498/), `muzzu2021` | Passive-flow perturbations, locomotion, tuning controls and discussion;8 mice. | Some apparent mismatch responses can arise from sensory/motor tuning. Authors do not rule out genuine mismatch neurons under appropriate closed-loop controls. The2022 figure-label erratum is distinct from this main article. |
| B15 | [Fang & Sims,2025](https://www.nature.com/articles/s41467-025-58848-6), `efficient2025` | Efficient-coding objective, human generalization experiments and model-fit methods. | Behavioral/computational evidence, no neural recording. Parameters use both learning and test-stage behavioral data; not a held-out world-model forecast contest or proof of a unique brain objective. |

## Substantive primary web reading, without a local full-manuscript archive

| ID | Source | Reading and boundary |
|---|---|---|
| B16 | [Li & DiCarlo,2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3367428/) | Methods/results/discussion: two macaques, altered temporal correspondences, reward magnitude/timing controls. Supports unsupervised visual tolerance under tested contingencies. The null reward modulation has finite power; does not establish reward independence of every visual-learning process. |
| B17 | [Squire et al.,2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2973863/) | Five hippocampal-lesion patients, one extensive MTL case, eight controls; task and lesion discussion. Preserved future narrative construction contrasts with earlier impaired-construction reports. Small heterogeneous clinical groups and task differences prevent a universal anatomical claim. |

## Context and contrary evidence screened with limited reading

These sources support only their stated narrow observations, not detailed method
or causal claims beyond the inspected primary excerpts/abstracts.

| Source | Inspected scope / use |
|---|---|
| [Li & DiCarlo,2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC3307055/) | Primary abstract/discussion excerpts on altered temporal correspondence and position tolerance; corroborated by B16. |
| [Li & DiCarlo,2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2946943/) | Primary results/method excerpts on size tolerance, smooth visual changes and two macaques; B16 is the more fully inspected reward-control source. |
| [Niv et al.,2015](https://pubmed.ncbi.nlm.nih.gov/26019331/) | Primary abstract on task-dimensional attention; B01 supplies the detailed follow-on evidence. |
| [Keller et al.,2012](https://pubmed.ncbi.nlm.nih.gov/22681686/) | Primary abstract on motor-linked visual mismatch; interpreted jointly with B14, never as proof of a whole-brain prediction-error loss. |
| [Gillespie et al.,2021](https://escholarship.org/uc/item/0537c2rq) | Primary abstract/author-manuscript indexed excerpt: replay content dissociated from subsequent choice in their dynamic spatial task. No uninspected sample-size or causal effect asserted. |
| [Hassabis et al.,2007](https://pmc.ncbi.nlm.nih.gov/articles/PMC1773058/) | Primary abstract/results excerpts on impaired scene construction in amnesia; read against B17 rather than used as an anatomical prescription. |
| [Dabney et al.,2020](https://www.nature.com/articles/s41586-019-1924-6) | Primary abstract/figure captions and indexed manuscript excerpts on distributional value coding; no inference that dopamine encodes a full world-state distribution. |
| [Murray et al.,2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4241138/) | Primary abstract/method excerpts on neuronal autocorrelation timescales. No conversion of these timescales into an episodic memory budget or LongMamba training recipe. |
| [Berkes et al.,2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3065813/) | Primary abstract/context only; matching spontaneous/evoked sensory statistics is not taken as proof of calibrated actionable imagination. |
| [Gruber et al.,2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4252494/) | Primary abstract/context on curiosity-associated memory; no inference that novelty alone defines useful information. |

## Local evidence reused

- `../WHITEBOARD.md:228` and `:257`: the research objective and five open questions.
- `../20261019_persistence_objective_research/`: controlled-query sufficiency,
  target-grounding and four previous logical checks. Those checks were not rerun.
- `../20261019_pi_failure_localization/REPORT.md`: consequence accessibility versus
  emission, feedback intervention and conditional support limits. No new PI score
  is inferred from neuroscience or from the synthetic diagnostic.
- `../20261019_pi_memory/`: the already-running registered memory study. Its pinned
  code and budgets remain unchanged.
