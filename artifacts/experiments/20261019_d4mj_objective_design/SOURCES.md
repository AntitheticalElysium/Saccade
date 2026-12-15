# Primary-source ledger

Read 2026-10-19 for the D4MJ objective review. Primary papers, not third-party
summaries. Newly consulted PDFs were read through the web PDF reader; no claim is
made that they were downloaded locally. Earlier local text/PDF archives remain in
`../20261019_persistence_objective_research/sources/` and
`../20261019_objective_scaling/sources/`. A terminal download request was not
executed after automatic approval review failed from model capacity; the normal
web reader supplied the needed material instead.

| Source | Relevant material inspected | Use and boundary |
|---|---|---|
| [Boots, Gordon, Gretton 2013 — Hilbert Space Embeddings of Predictive State Representations](https://proceedings.mlr.press/r11/boots13a.html), [author PDF](https://www.cs.cmu.edu/~ggordon/boots-gretton-gordon-HSE-PSRs.pdf) | §§2–3: intervention-conditioned tests, blind-policy identification assumption, characteristic kernel conditional operators, joint embeddings | Grounds generic future-test state and distribution moments. Finite sketches are not universal sufficient states; profiles are not scenes. |
| [Ni et al. 2024 — Bridging State and History Representations](https://arxiv.org/abs/2401.08898), [PDF](https://arxiv.org/pdf/2401.08898) | Definitions of reward/self-prediction and expected versus distributional prediction; stop-gradient analysis; implementation and sparse-reward POMDP discussion | Supports state/history distinction and collapse cautions. The paper's algorithm also has RL grounding; its assumptions do not establish D4MJ sufficiency. |
| [Zhang et al. — Deep Bisimulation for Control](https://arxiv.org/abs/2006.10742), [PDF](https://arxiv.org/pdf/2006.10742) | Ideal metric, practical on-policy pair objective, Gaussian Wasserstein approximation, control training | A task-grounded abstraction, not a theorem about arbitrary partially observed visual histories or reward-free world fidelity. |
| [Alemi et al. — Deep Variational Information Bottleneck](https://arxiv.org/abs/1612.00410), [PDF](https://arxiv.org/pdf/1612.00410) | Variational relevance/rate objective, stochastic channel and KL bound | A real capacity instrument given a relevance target; does not define relevance. |
| [Eysenbach et al. 2021 — Robust Predictable Control](https://arxiv.org/abs/2109.03214) | §3.2 equations 2–4 in the existing primary-text archive; web primary abstract | Conditional sequential coding costs; joint policy optimization is a material difference from actor-free D4MJ. |
| [Federici et al. 2020 — Learning Robust Representations via Multi-View Information Bottleneck](https://arxiv.org/abs/2002.07017), [PDF](https://arxiv.org/pdf/2002.07017) | §3.1 Definition 2; §3.2 equation 5 | Mutual redundancy is an assumption. Shared distractors and unsafe augmentations remain problematic. |
| [Assran et al. 2023 — I-JEPA](https://arxiv.org/abs/2301.08243) | Primary paper/abstract and objective description | Predictive views and learned target space do not specify which rare history distinctions survive. |
| [Bardes et al. 2024 — V-JEPA](https://arxiv.org/abs/2404.08471) | Primary objective description | Feature prediction without pixel reconstruction; no assertion that it universally removes unpredictable important content. |
| [Balestriero and LeCun — LeJEPA](https://arxiv.org/abs/2511.08544) | Primary abstract/objective and existing D4MJ implementation | Isotropic Gaussian regularization and predictive learning; local D4MJ derivative evidence matters more than an assumed relevance guarantee. |
| [Wang et al. 2022 — Denoised MDPs](https://proceedings.mlr.press/v162/wang22c.html) | Primary paper's graphical factorization, reward decomposition and reconstruction formulation, read from earlier archive; primary landing page refreshed | Useful structured relevance assumptions; not a reconstruction-free, assumption-free drop-in loss. |

## Local source/evidence record

* `../WHITEBOARD.md` §§8–9, 18–22; `../NOTEBOOK.md` R2/R55/R59/R68, proper-score gradient audit, PI failure localization.
* `../../../d4mj/lewm.py`: `_hidden`, `joint_loss`, TC centering, freezing.
* `../20260927_levers/tworld.py`: input projection, action token, spatial/temporal backbone and current window semantics.
* `../20261015_whiteboard/pi_model.py`, `pi_train.py`: Raw copy path, hard edits, chance support and Raw-geometry posterior targets.
* `../20261012_oracle/direct_model.py`, `direct_train.py`, `DIRECT_PREREG.md`: existing unrestricted completion, two independent noises and historical scored-domain limits.
* `../20261017_backbone_mechanism_review/RESULTS.md`: corrected Part B, completed independent CPU derivatives and causal limits.
* `../20261017_mechanistic_spatial_audit/REPORT.md`, `paired_probe_cpu.py`, `native_probe_cpu.py`: TRAIN fork coverage, feature stages, collector mismatch and real-history probe limits.
* `../20261019_pi_failure_localization/REPORT.md`: belief/readout split, recursive interventions and exact count-support diagnostic.
* Native installed `craftax/craftax_classic/renderer.py:409–438` and `game_logic.py`: `state_rng` render noise versus daylight-dependent spawn logic.

The minimax skill normalization and joint-history OT variant are **proposals in
this report**, not recipes claimed to have been selected or validated by those
papers. No novelty claim is made.
