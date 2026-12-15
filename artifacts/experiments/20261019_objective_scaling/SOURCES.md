# Targeted primary-source audit

PDF/text identities are recorded in source_archive.json. DBC and causal-state
manuscripts reuse existing archived copies; relevant definitions, theorem
assumptions, algorithms and limitations were rechecked. Denoised MDPs and SODA
were freshly archived and their relevant methods read. No full-literature review
or claim of having reread every appendix.

| Source | What supports the quoted proposal | Qualification that matters here |
|---|---|---|
| [DBC, Learning Invariant Representations for Reinforcement Learning without Reconstruction](https://arxiv.org/abs/2006.10742) | Definitions1–2, Eq4, Algorithm1: encoder geometry is grounded in rewards and transition predictions. | Already learns behavioural relevance in the encoder, rather than a clean perceptual/causal module split. Practical on-policy Gaussian/W2 approximation differs from the ideal bisimulation definition. Task-generalization discussion explicitly excludes unrelated new reward factors. Partially observed memory is listed as future work. |
| [Denoised MDPs, ICML2022](https://proceedings.mlr.press/v162/wang22c.html) | Section2/figures2–3 separate controllability and reward relevance; Section3 gives a factorized learned model. | Exogenous-factor removal needs independence from controlled state and specific additive reward structure. The paper warns that unaffected-by-action is insufficient, using wind while sailing. It explicitly notes correlated nuisance can survive predictive losses. Its Eq1–4 training includes observation reconstruction. |
| [SODA, Hansen and Wang](https://arxiv.org/abs/2011.13389) | SectionIII/Figure2/Algorithm1: shared encoder, augmented-to-original latent consistency with EMA target, alongside RL on original observations. | Validity of transformations is supplied; RL gradients also ground useful distinctions. This is not a proof that consistency alone preserves every rare factor. Our crossview control is a future-target comparison, not a reproduction of SODA. |
| [Learning Causal State Representations of Partially Observable Environments](https://arxiv.org/abs/1906.10437) | Definitions of history equivalence, recurrent prediction and the connection to bisimulation support a history-based predictive state. | Predictive equivalence depends on the future-query/action family and coverage. The name does not provide passive-data identification of unobserved counterfactuals. Keeping all future observation laws also keeps predictable appearance factors. |

These sources support representation learning with defensible invariances and
behavioural grounding. They do not select a universal loss coefficient, prove the
encoder is D4MJ's main bottleneck, or fix which neural module should bear every
responsibility. No experimental number from the quoted discussion is treated as
newly reproduced; current D4MJ claims are checked against NOTEBOOK/artifacts.
