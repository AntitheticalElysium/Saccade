# Primary-source ledger

2026-10-19. This is a targeted reading of definitions, methods, relevant proofs and
limitations, not a claim to have reread every appendix. `source_archive.json` records
20 downloaded PDF versions of19 papers, URLs, retrieval times and PDF/text SHA256.
The paper texts are under `sources/`. No secondary survey is used as evidence.

| ID / primary source | Inspected part and useful result | Boundary for our use |
|---|---|---|
| S01 [Littman–Sutton–Singh,2001](https://proceedings.neurips.cc/paper/2001/file/1e4d36177d71bbb3558e43af9577d70e-Paper.pdf), `psr2001` | Predictive tests, recursive update and constructive relation to finite POMDPs. State can consist of probabilities of controlled future observation sequences. | A definition/existence result; it does not identify a neural query basis or guarantee learning from finite passive data. |
| S02 [Subramanian et al.,2022](https://jmlr.org/papers/volume23/20-1165/20-1165.pdf), `ais2022` | §2.3 Definition3/P1–P2, Proposition4; §3.2 Definition7/AP1–AP2. Reward sufficiency plus a next-information-state kernel supports control; observation prediction plus recursive updating is stronger. | Approximate guarantees concern specified probability metrics and errors over histories/actions. Low average training loss is not the same condition. |
| S03 [Ni et al.,ICLR2024,v3](https://arxiv.org/html/2401.08898v3), `ni2024` | §2–4, Theorems1–3, Propositions1–2, §5.3. Distinguishes distributional self-prediction from mean prediction and notes practical stochastic-loss bias. | Self-prediction alone can collapse; the practical minimalist method also has model-free Q-learning. Its anti-collapse theorem uses linear assumptions. |
| S04 [Zhang et al.,DBC,ICLR2021](https://arxiv.org/abs/2006.10742), `dbc2021` | §3–5, Eq4, algorithm and theorem assumptions. Value-relevant abstraction uses reward differences and distances between transition distributions. | Practical method is on-policy/MDP-based, uses a Gaussian transition approximation and critic gradients; it is not a direct POMDP memory guarantee. Vendored implementation checked. |
| S05 [Zhang et al.,causal states,2019](https://arxiv.org/abs/1906.10437), `causalstate2019` | §2.1–2.2 history equivalence, predictive models, belief/causal state distinctions. | Predicting observable futures can preserve more than control needs. Passive statistical equivalence is not unique recovery of physical causal factors. |
| S06 [Grimm et al.,NeurIPS2020](https://arxiv.org/abs/2011.03506), `value_equivalence2020` | §2–3 Bellman/value equivalence relative to policy and value-function classes. | Planning sufficiency for a specified class does not guarantee a physically faithful scene or new-task retention. |
| S07 [Eysenbach et al.,RPC,NeurIPS2021](https://arxiv.org/abs/2109.03214), `rpc2021` | §3–4/Eq3–6. Sequential information cost credits information predicted from previous state/action instead of recompressing each observation independently. | Optimizes policy as well as representation and model, including avoidance of costly-to-model transitions. Compression does not independently define semantic importance. |
| S08 [Ghugare et al.,ALM,ICLR2023](https://arxiv.org/abs/2209.08466), `alm2023` | §3–4/Theorem3.1, practical encoder objectiveEq7 and explicit theory/experiment differences. | Bound uses reward/model/policy assumptions. The paper says its practical coefficient/log-reward modifications remove the formal lower-bound guarantee. Not an actor-free loss prescription. |
| S09 [Jain et al.,VSG,NeurIPS2022](https://arxiv.org/abs/2210.11698), `vsg2022` | §2.1–2.2/Eq2–6: sampled binary update gates, exact carry on unchanged coordinates, sparsity prior and masked KL. | Important persistence precedent, but its teaching signal includes image reconstruction, reward and discount. Sparse gates alone do not discover what matters. |
| S10 [Hafner et al.,PlaNet,ICML2019](https://arxiv.org/abs/1811.04551), `planet2019` | §3–4/Eq5–7, latent overshooting and stopped posterior gradients for longer distances. | Informed posterior versus multi-step prior is not independent-sample point regression. Uses reconstruction; reported control success is not a general guarantee of memory addressing. |
| S11 [Guo et al.,PBL,ICML2020](https://proceedings.mlr.press/v119/guo20g.html), `pbl2020` | §3/Eq3–4 and Figure2, forward multi-step action-conditioned latent prediction plus reverse observation-to-agent-state prediction. | A reconstruction-free recurrent teaching precedent, trained alongside RL. Squared latent targets are not a theorem of coherent stochastic sampling. |
| S12 [Rakelly et al.,NeurIPS2021](https://proceedings.neurips.cc/paper_files/paper/2021/file/dd45045f8c68db9f54e70c67048d32e8-Paper.pdf), `mi_sufficiency2021` | §3–5: distinguish forward, state-only and inverse MI; inspect reward convention and reachability/model assumptions. | Do not transport an abstract sufficiency claim to arbitrary state-action rewards, partial observability and finite InfoNCE without checking those conditions. See our exact counterexample. |
| S13 [Zheng et al.,TACO,NeurIPS2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/96d00450ed65531ffe2996daed487536-Paper-Conference.pdf), `taco_camera_ready2023`, also arXivv3 `taco2023` | §3.1–3.2, Theorem3.1, AppendixH; inspected actual auxiliary and critic gradients. Learns action-aware future representations. | Its practical recipe also includes reward/CURL and RL. The unqualified arbitrary-reward reading of future-state MI alone is unsafe: AppendixH moves from return beginning at t+K to return at t; our finite counterexample preserves maximal MI while losing immediate reward/action distinctions. This does not refute the complete algorithm. |
| S14 [Morihira et al.,R2-Dreamer,v2](https://arxiv.org/abs/2603.18202v2), `r2dreamer2026` | §3.2 representation/dynamics KL, Barlow-style current encoder/latent alignment, stop-gradient and reward/continue; checked matching code. | Establishes a practical decoder-free combination, not rare-fact retention by redundancy reduction alone. |
| S15 [Lim et al.,JEDI,v1](https://arxiv.org/html/2605.13013v1), `jedi2026` | §2.1/3.1–3.2, conditional denoising, reward/end targets, clamping and conditioning switching; author TeX also inspected. | Paper explicitly does not optimize its complete variational-bottleneck expression. Its experiments do not isolate a cheap PI loss swap or prove long-memory persistence. |
| S16 [Klindt et al.,2026,v1](https://arxiv.org/html/2605.26379v1), `slow_features2026` | §3–4/Theorems1–4, §7 limitations and AppendixF slow-feature discussion. | Identification depends on Gaussian/additive-noise assumptions, dimension and normalization. Reported non-Gaussian/anisotropic trajectories weaken recovery; not a guarantee that JEPA keeps every important variable. |
| S17 [Mikulasch–Zenke,2026,v1](https://arxiv.org/html/2609.37789v1), `predictive_identifiability2026` | §3.1 assumptions1–5/Theorem1, §3.2/Corollary1 and §5. Predictive information and latent distribution matching play distinct roles. | Requires observation-private nuisance, conditioning variation, exponential-family conditionals, information saturation and exact matching. Excess latent capacity can still retain nuisance. Predictable lighting is not automatically covered. |
| S18 [SplitJEPA,2026,v1](https://arxiv.org/html/2610.12349v1), `splitjepa2026` | §2–3 predictive/invariant pairs and block-identification conditions. | Supplied invariant correspondences, stationary Gaussian dynamics and sufficient variation are essential. Adjacent physical frames are not automatically invariant pairs. |
| S19 [Suau,2025,v1](https://arxiv.org/html/2506.11912v1), `policy_confounding2025` | §2/4.2 and stated experimental/limitation scope. Highlights policy-associated state shortcuts and out-of-trajectory failure. | An actor/advantage study on small environments, not a proven world-model repair. Used only to motivate careful coverage/conditioning checks. |

## Implementation checks

`third_party/SOURCES.lock` provides the declared upstream revisions. Exact inspected
file digests are recorded separately in `integrity.json`; a declared commit is not
a substitute for those file identities.

- R2-Dreamer: `NM512__r2dreamer`, declared546e4fab8146ea4b14e1d7726bbc1a8a1d50322f.
  `rssm.py:158–230` distinguishes observation assimilation, prior imagination and
  the two KL gradient directions. `dreamer.py:383–432` has detached current encoder
  targets for Barlow alignment plus reward and continuation likelihoods.
- DBC: `facebookresearch__deep_bisim4control`, declared5967b6d0ccfc1032837cbe542f7bc5a96dc02cbb.
  `agent/bisim_agent.py:203–259` uses batch-paired observed rewards, detached transition
  distances, Gaussian next-feature prediction and a reward decoder. This is more
  than a single abstract bisimulation loss.
- TACO: `FrankZheng2022__TACO`, declared84c38e34f4f9dfd2b059fb6d1356757e8d40712e.
  `agents/taco.py:254–280` sends critic gradients to the encoder; `307–342` includes
  reward prediction and CURL alongside the contrastive term when enabled. The
  published recipe includes them; no isolated MI-only empirical result is inferred.
- PI: `20261015_whiteboard/pi_model.py:68–92` implements copy/edit and sampled
  swaps; `pi_train.py:45–79` has D point/chance/gate/scroll losses without native
  reward/continuation training. `20261019_pi_memory/evaluate_gpu.py:30–44` recomputes
  a finite context from real/generated feature frames, rather than maintaining a
  separately deployed information state across an unlimited imagined history.
  `20260927_levers/tworld.py:304–320` supplies the inherited backbone computation.

## What was not established

No source here proves a particular loss/weight/architecture optimal for our data.
No theorem gives a Craftax-to-other-domain transfer guarantee. No new paper result
is presented as our own experiment. The exact CPU checks validate logical claims,
not model convergence or an explanation of all observed PI failures.
