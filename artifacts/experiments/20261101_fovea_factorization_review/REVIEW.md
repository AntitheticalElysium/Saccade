# Learned-fovea proposal review

2026-11-01. Reviewed the pasted proposal, TEACHING.md through section 10 at eae91aec, current M0 implementation, completed A/B/D/F evidence, UniDiffuser, Cascaded Diffusion Models and Consistent Generative Query Networks. No canonical code/design edits, no GPU experiment, no intervention in the running beta-TSP job. `checks.py` / `checks.json` are CPU logical counterexamples and one EDM contract check, not learned-model results.

## Verdict

Keep the central factorisation as a serious candidate: the next wide-field percept should not depend on a passive crop query, and the glimpse can be generated conditionally with one shared transformer. Do not yet treat the proposal's exactness, cost bound, gradient-transfer claim or reward protection as established. This is an observation-generator design, not yet a complete learned-fixation algorithm.

## Assertion audit

| Assertion | Status | Qualification |
|---|---|---|
| The next peripheral prediction should be query-fixation independent at fixed history/action | Supported for the current fixed-frame crop sensor | Past glimpses are evidence and may legitimately affect it. A chooser reading extra privileged/current-future information changes the conditioning problem. |
| Blocking physical and memory queries from current glimpse keys closes the current attention path | Structurally plausible in the inspected architecture | Also exclude query-dependent modulation, positions, pooling and cache paths; per-group sigma conditioning must not give physical tokens the glimpse sigma. |
| Independent noise levels in one transformer have precedent | Verified | UniDiffuser supports this; our asymmetric mask plus recurrent beliefs and EDM are adaptations, not its validated architecture. |
| The chain rule guarantees the learned sample is an exact coherent world | Overstated | It defines a valid family for one query. Approximate learned conditionals, finite-step sampling and conditioning augmentation are still approximate. Peripheral percepts are not necessarily a sufficient concrete scene. |
| D bounds the price of removing past-glimpse access at 0.08-0.6% | Contradicted as an interpretation | The percentage measures state-dependent fixation advantage over a best fixed window, with a glimpse present in both conditions. It is not total glimpse value or an ablation of the proposed removed route. |
| A calibrated reward posterior may read the glimpse | Supported in principle | Correct conditional calibration on interventional gaze is required; pooled calibration and random exploration do not guarantee it. |
| The factorisation removes every label leak | Overstated | It blocks query information into the peripheral marginal. The glimpse and reward stages still see the query and can learn its logged-policy correlations. |
| Glimpse loss directly trains the predicted peripheral sample to retain detail | Training contract unspecified | True only if training actually routes that loss through the predicted sample. Teacher-forced real-token conditioning does not do so. |
| Three glimpse steps are simply three cheap nine-token passes | Unverified estimate | Physical conditioning prefill, temporal caches and complete frame commit must be included. |

## 1. Preserve past evidence while removing the current query shortcut

The desired conditional is q(X_next | H, a), followed by q(G_next | X_next, H, a, f), where X=(periphery,lighting) and H includes the past glimpses. This removes the artificial causal effect of the new query on the predicted peripheral marginal. It does not require the model to forget or compress away all direct past-glimpse context.

TEACHING.md:265-269 proposes retaining past glimpses only through the belief for the physical stream. That is an additional information-bottleneck decision. The current D result cannot price it:

- `20261029_fovea_probes/measure.py`: F1 reads TSP/reconstruction NLL and retention; F2 evaluates next-frame periphery/lighting G1 after candidate real glimpses enter both belief and context.
- `.../analyse.py:147-160`: R2 compares the state-dependent oracle fixation against a best FIXED fixation. Both get a glimpse. A small difference says little about having versus not having useful glimpse information, or about deleting a specific direct context route.
- Its average latent loss is not a bound on a rare-event or decision cost. The logical check gives 0.5% average extra loss with 100% recall loss on a rare subgroup. This is a counterexample to the inference, not a Saccade measurement.

Retaining direct observed-frame glimpse context is causally safe if the CURRENT target branch cannot access the CURRENT glimpse/query. An observed-context versus prediction-target distinction is one possible implementation direction, but its chunk/stream equivalence and cost need design; no implementation is prescribed here. If Mamba-only retention is chosen, state it as a bet and test useful night/occlusion evidence surviving into future physical predictions, not just a global average loss.

## 2. What the factorisation guarantees, and what it does not

For one query the product q(X|H,a) q(G|X,H,a,f) is a valid joint model and can express the desired data joint with sufficiently accurate conditionals. The physically appropriate independence makes it a sensible bias. It does not guarantee these networks learn the true joint, that three Euler steps sample it accurately, or that conditional augmentation leaves every fine detail consistent.

Nor does a peripheral sample necessarily settle the high-resolution facts omitted by its capacity. Logical example: X does not distinguish whether a small arrow is present; the correct single-view conditional samples arrow/no-arrow with probability 1/2. Sampling two such views independently gives incompatible results half the time. **This is not a reason to add a scene latent immediately**: with one glimpse per frame and separate counterfactual VoI branches, only the appropriate single-query distributions may be needed. But repeatedly querying one supposedly fixed imagined scene requires a specified coupling, shared residual or conditioning on earlier views. A shared random seed alone is not a learned consistency guarantee.

[Consistent Generative Query Networks](https://arxiv.org/pdf/1807.02033), sections 1 and 3, explicitly studies correlated query sets and uses a shared stochastic latent plus deterministic rendering. It supports this distinction, not a requirement to copy its architecture.

The rejection of mask-only tied-noise joint sampling is sensible. An asymmetric marginal physical score and a glimpse score conditional on physical tokens need not form the full joint score required by an ordinary simultaneous reverse diffusion. Sequential marginal/conditional generation avoids claiming that they do.

## 3. Finish the actual conditional training and gradient contract

[UniDiffuser](https://arxiv.org/html/2303.06555), section 3.1, supports independent per-modality noise levels and conditional generation with one modality known. [Cascaded Diffusion Models](https://arxiv.org/html/2106.15282v3), sections 3 and 4.3, supports augmentation to tolerate generated conditioning. Neither specifies our training mixture, recurrent context semantics, cache or loss routes.

Declare whether the glimpse is trained on real peripheral tokens, sampled predicted tokens, or both. With standard real-token conditioning, the glimpse loss trains its conditional predictor and shared hidden representations; it does not automatically backpropagate through the output of the peripheral sampler. Current `saccade/train.py:127` stops gradients through real frame tokens. TSP at lines 135-143 still directly trains current peripheral perception through its own target. These are separate routes. TEACHING.md:192-195 must not turn shared-weight transfer into a promised direct generated-periphery gradient.

The noise/conditioning implementation must cover the sampling regime with appropriate training examples. UniDiffuser's discrete t=0 cannot be inserted literally as EDM sigma=0: native `model.py:407-409` produces c_noise=-inf and c_out=0, with division by c_out in the raw target at line 423. Use an explicit clean-conditioning convention or a declared positive conditioning noise, with consistent preconditioning and loss masks. Define independent per-group sigma draws and physical/memory modulation that never depend on sigma_glimpse.

At sampling, include physical-token conditioning prefill in the cost. Its keys/values are reusable across glimpse steps only while their inputs and modulation remain independent of the changing glimpse noise. Commit one completed frame once; do not accidentally double-advance temporal caches or Mamba for two sampling stages. Keep the real chooser's information timing unchanged: generating a future peripheral sample internally does not license giving it to a chooser that cannot see that frame in reality.

## 4. Reward and termination: keep evidence, strengthen the requirement

The reward head may legitimately use the observed glimpse. The established failure is view-dependent behaviour on controlled crops; we have not localized it uniquely to a position feature or proved its historical cause. The other crop changes content as well as its positional binding. An information-bearing posterior need not give identical values for every realized observation.

The relevant pre-observation consistency is stronger and different: for EVERY fixed legal query f, integrate over generated glimpse evidence, at fixed H, a and X. The resulting joint distribution of reward and termination should be independent of f:

    integral q(r,d | H,a,X,g,f) q(g | H,a,X,f) dg = q(r,d | H,a,X)

Averaging over the existing LOOK policy alone can hide a problem; the logical counterexample has mean reward 0.5 under uniform views, but 0.9 if a controller selects one of them, despite true passive mean 0.5. That counterexample is not a conditionally calibrated model. It explains why an actor-facing test must vary each f, not merely check one policy's average reward/ECE. Sampling and memory require checking distributions, not only matching a reward mean.

Keep the real-crop counter checks, and add the generated-observation marginal check per fixation and consistent action counterfactuals. Exploration/overlap makes learning possible; it is not itself proof of calibration. If a head/view model fails this test, peripheral query independence alone has not protected the actor from reward exploitation.

## 5. Before calling the design settled

- Functional equality of peripheral/lighting samples across all legal query fixations with the same physical RNG, history and action. Include nonzero output weights: zero-initialized heads can make a broken mask pass vacuously. A derivative with respect to integer crop indices is not this test.
- No current-glimpse/query path through memory, modulation or cached states; chunked and streaming implementations agree. Past informative glimpses still have a supported route to future predictions.
- Explicit conditional training regime, gradient routes and scale handling; real-versus-generated conditioning gap is measured.
- Per-fixation reward/termination marginals and real-crop evidence checks.
- Only require multiple-query consistency if the declared imagination/VoI interface actually asks for it. Do not add machinery for a capability not used.

After this, proceed to the chooser's actual objective. Progress of view prediction is useful pretraining for later information gathering, but is not automatically progress in gaze-free dynamics. Action contingency should be a prior rather than an unexamined exclusion of learnable exogenous events. The learning-progress signal, target/reference distribution, exploration schedule and relation to later frozen-world actor training remain open in section 10's proposal.

## Overnight run scope

The current beta-TSP branch at `saccade/train.py:140-144` matches the tested scale-weighted teacher on inspection; faithful reconstruction and detached scale fitting remain. Saved checks report exact disabled/enabled parity including nonzero-LR optimizer steps. This review did not rerun those GPU checks or independently refresh live job status. Nothing in this proposal review changes that run.
