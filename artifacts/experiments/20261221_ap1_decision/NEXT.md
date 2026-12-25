# AP1, AW1 and AL1 decision for review

**Proposed 21 December 2026. Nothing here launches training or changes the canonical package.** [Evidence](RESULTS.md) · [Research](RESEARCH.md) · [Methods](METHODS.md)

## AP1

Train a new world from scratch. Include access to experience from the beginning. The visual and outcome predictions give that access different jobs.

```text
observed world history ─┬─ spatial read ───────────► physical prediction
                        │                                      │
                        │           small predictive eye ◄─────┘
                        │                    │ one sharp observation
                        │                    ▼
                        │      Mamba integrates the percept and action
                        │                    │
                        │                    ▼
                        └─ earlier outcomes ◄─ pre-outcome query
                                    │               │
                                    └──────► forecast features
                                                   │
                                         reward and continuation
                                                   │
               append the real consequence when it arrives
```

**Experience.** My initial budget choice is 1,024 training worlds × 2,500 physical transitions. Reserve separate sets of 64 monitor, 128 DEV and 128 FINAL worlds. Continuously count actual transitions. Respawn observations are input boundaries without ordinary transitions across them. Use 50% standard, 25% with the three variable yields and 25% with the five-law distribution of the law study. This preserves two measured distributions without silently extrapolating to a new joint law set. In the third group balance damage 1–5 within player noise strata. Keep altered-clock worlds with the default damage in the data and as a separate guard. Draw laws independently of terrain and behavior. Retain the existing four players at approximately 53.15%, 21.51%, 14.17%, 11.17% of TRAIN transitions. Keep 5,000-transition worlds and novel combinations for stress tests, and the old first-life panel for continuity. World hashes and seeds are split before training. Do not provide tasks, damage, laws, world numbers, player labels or event classes as policy inputs.

This mixture, duration and split are design choices. At fixed corpus transitions, 2,500 steps rather than 5,000 doubles independent training layouts. In the available 216 TRAIN worlds 83.4% of positions through 2,500 are in later lives versus 91.3% through 5,000. Cross-life contact with previous body positions falls from 47.6% to 33.1%. The new corpus still has considerably fewer independent layouts than world 1. Check the census and storage footprint before committing to collection at scale.

**Persistence.** Keep one replayable sequence of actual encounters in each world. Preserve terrain, plants, law, time, previous evidence and weights across a signalled discontinuity. Reset the body, living entities as in the corrected collector, current motor state, temporal window, record and recurrent carry. Keep the ego-motion stream discontinuous at respawn. Flush pending factual observations on death. Clear all per-world state at a world change. Imagined branches have private copies and are never allowed to replace observations.

**Sensory side.** Keep AP1's perception, current acuity, spatial RoPE, temporal attention, past glimpses and record. Retain the shared encounter reader for places, using the request-context configuration with softmax and ordered heads, physical injection and training on stationary frames too. Keep the four-store blend as a comparison. Do not give every consumer the same mixture of past states or force the same address. The physical choice needs its own profile and integration check. The measured 256-step throughput of the old four-bank trainer cannot be assumed for this new reader.

**Outcome side.** Use the forecast feature variant of [output.py](output.py). For every time step: after the action, form the ordinary Mamba feature used to predict consequences with the next observation absent. Project a query and save a key from that feature. The key cannot see the consequence. Read older bindings, then add the learned zero-start residual immediately before the existing one-step reward and conditional continuation heads. Use ordinary G4 losses. Keep the existing multi-step and percept-conditioned heads unchanged for this comparison. The read does not change Mamba's internal recurrence, the denoiser's belief tokens or the actor's direct inputs in the forward pass. Treat the stored key sources as observations with versioned provenance. Preserve the gradient through the current forecast feature and the trainable read projections. Keep older chunks detached as tested. Reader outputs should not be written back as observations.

When the outcome arrives, bind its native categorical reward representation to the pre-outcome key. The read is an efficient view of the factual log. Its eight-channel association table already summarizes contributions across many similar states, so there is no need for a second episodic search system. Keep the delay at five from observation and the reset rule above. Earlier training must not query future observations in a partially assembled chunk. At inference in a dream, only already sampled private outcomes can be used. A reported forecast never gets access to its own realization. Check this rule in the eye's counterfactual teacher too. An earlier altered look may change the new query. It may not mutate the factual store.

**Eye.** Use the small endpoint, equal immediate visual and joint outcome credit, qualification against uniform and incumbent, continuous shadow updates and the existing 80/20 training and 100% inference convention. Start uniform. Keep direct episodic queries, motor intention, motor imitation credit and unverified delayed credit off. Use the same memory-aware forecast for each hypothetical crop, recomputing the affected belief with identical eligible history. Keep rehearsal data and their normalization coherent. Defer a new release threshold to independent calibration.

**Sword.** Keep the main arm on normal AP1 training. If budgeting a second arm, compare it from initialization through the 64-step half with the identical initial weights, sensor streams, memory, schedule and real labels. In the private-replay arm, linearly raise the probability of an extra stream from 0 to 1 over those 12.8M positions. At an active update, reuse current forward estimates for one non-bootstrap stream. Replay four substituted frames followed by up to four scored factual frames, shifting phase. Do not replace a reset observation. Give each eligible private objective the same per-frame weight as a real target and normalize the G1 contribution. Commit only factual state. This is sparse scheduled exposure to reconstructions. No claim of dense, free-running teacher equivalence. The exact ramp is a proposal. [Measured work](replay_cost.json). If only one run is available, omit Sword.

Promote the private arm to the second half only with a lower paired 32-step distributional prediction error, lower growth from step 1, and no material regression in creature retention, false additions, damage, termination, first-turn action effects, clean S1 or the history-sensitive forecast. Use the random action panel first. Retain the real-history arm if unresolved. Do not hunt for a best intermediate checkpoint on the final panel.

### Before launch

- Integrate in one experiment and check gradients, carried statistics and completion after death, two worlds sharing the same layout, rollback of private reads and exact absence of the current outcome. Compare an uninterrupted run with a fresh-process resume across a respawn, early eye release and the 64→256 boundary.
- Re-run the true combined timing and peak-memory check. Measure storage and free space. Check all reset and time conventions in the collector, monitor and S1. The present baseline S1 has single-life assumptions.
- At every 2.56M frames measure intact versus prior-life cut, denied, broken encounter pairing and pooled replay. Record each score by world and player, quiet and changed rewards and death, calibration, cold starts, yields, clocks and spatial revision. Retain comparisons with standard laws. Check that gains reach actual one-step predictions while the visual learner stays intact.
- Require a held-out inspection of spontaneous memory development. Output-only success with a trained emitter is a reason to include a channel, not proof that early co-development succeeds. Keep the verdict on the shared world and behavior separate.

## AW1

Wait for this AP1. Use a provisional motor plus a shared post-glimpse correction, detached from the world for imitation, with eight individually masked targets. Continue ordinary world losses. Keep the movement head as a separate conditional displacement predictor trained on measured motion. Preserve the movement and action-fork checks. Maintain a predictive eye, with acuity, allocation and relative demonstrated-action likelihood measured in shadow.

The first motor comparison should distinguish access to actual prior actions from optimization. First hold the 2.56M-frame budget, masks, world, time horizons and optimizer fixed. Compare revision alone with revision plus causal command-history embeddings and direct access to the current clean percept and record. A factorial diagnostic can separate those two information paths. Then hold the winning access fixed and vary updates per example to approach the older fit's roughly 2,400–2,700 optimizer steps. The reference controllers and an equally expensive double-post pass protect the comparison. No privileged goals or crafting conditions enter the actor. Score real 256-step play from matched starts, longer play, per-achievement success, timing relative to prerequisites and skill retention. Keep historical 10.72 and demonstration controls visible. Re-run S1 for drift. A new full AW1 on the current world is not needed to choose AP1.

## AL1

Snapshot a competent AW1 policy as the frozen reference. Start with real trajectories and value calibration. Give the eye a prospective relevance signal from advantage relative to its pre-look value, preserving predictive credit. Examine whether real goals or plans change what evidence helps on the same scene. Keep intention input conditional on that evidence. Introduce short imagined updates only after testing action effects and calibration on real simulator forks. Advance from 1 to 4 to 15 steps as the real comparisons permit. Keep 32 steps diagnostic. Do not cross a body's death with returns. Preserve the world's factual memory and branch privately.

Follow the current proposal of signed-advantage PMPO, α 0.5, reverse KL β 0.3 to a real-qualified reference, and a separately trained value on real and approved imagined λ-returns. Update the world on real replay. Promote a new reference on better real returns and retained skills. The safety check is performance in the actual environment, including restarts, unseen combinations and rare losses. A good dream score alone cannot promote a policy.
