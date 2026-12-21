# S1 for AP1 · protocol for review before world 1

**Question.** What can the deployed percept, belief, record, four place stores and released eye do after one real history and one transition? Keep [S1.1–4 and the existing perception blocker](TEST_SPEC.md). Add paired diagnostics. No new pass thresholds. [Decision 3.7](AGENT.md) places dreamed training and motor choice later.

*Written for world 1. From the next AP1 (12-22) the four place stores are one experience store. The controls are the same;
an empty store now reads zero, where the old one read a learned prior.*

```text
episode start → real history with published eye → belief, S4D, temporal cache, four stores
                    │                                  │
                    │                     command → forecast reward and continuation
                    │                                  │
                    │                    sensed displacement → place read → draw coarse
                    │                                         │                ↓
                    │                                         │         choose on that draw
                    │                                         │                ↓
                    │                                         │          draw fine crop
                    │                                         └→ paired read controls
                    └→ commit the real observation exactly once → next test
```

## Frozen selection and scope

Use the ten-checkpoint G1 rule in [CURRICULUM](CURRICULUM.md). Check the run, monitor history, selected checkpoint and evaluation identity. For a full evaluation use TRAIN-400 for probes and the complete 1,009 DEV games. This historical train-400 bank includes 17 monitor episodes and no DEV or FINAL. Use the saved **published** head with its own normalization and temperature, pure learned sampling in use and uniform episode starts. An unreleased eye remains uniform and its benefit unmeasured. A missing or inconsistent controller is an error. A checkpoint smoke test is never evidence of qualification. The trainer and its release guard remain unchanged.

## Prespecified readings

1. Retain entity perception against pixel and initialization references, light and distance strata, two probe seeds and the checkpoint-bound real reader. The perception blocker is the original one. Missing required exposure is unmeasured. Keep belief, current and eight-frame controls and the TSP baselines. Preserve reactive calibration and separate the pre-percept joint reward and continuation forecast. Report the eye's own acquisitions, with a paired uniform-history forecast control on the same real commands. Credit on a different chosen crop cannot establish benefit.
2. Draw 30,000 DEV transitions with replacement under the historical time-weighted rule, seed 0. For every sampled step use real evidence back to the episode start. Replay all four stores, temporal keys and previous S4D record at the inference context noise level. The current real body displacement enters the **awake** test. Current RGB, actual fixation, reward and termination must not condition the generated sample. The generated eye chooses from its own coarse sample. The paired two-sample classifier conditions on recent history, predicted belief, sensed displacement and action, with fixation part of the outcome. Repeat the dependence, time and action corruptions, group by physical episode and report uncertainty. Distinguish reader fidelity from generated quality.
3. On the first 4,096 of those same draws, pair the awake sample against the learned empty-store prior at the current read and the same address and noise. Earlier history stays real and intact. Score peripheral error, ground accuracy, new places, recent places, archive returns after >8 steps by gap and exact versus shifted viewpoint, observed changes, and unsupported cases. Exclude player/occluded cells from ground readings. Count seen, changed and absent using only sightings strictly before the query. Separate current place evidence from longer traces already in the temporal cache. Also suppress only the current record read as a diagnostic of dependence. Do not modify S4D or write the generated sample.
4. Run an action-only control with the current address held at the previous observation, so current displacement cannot reveal success. Score actual move and block outcomes using registration beside real-frame readability, with confidence and a stationary negative. Complement this on the fixed 192 real simulator forks from [the movement investigation](../../artifacts/experiments/20261215_motion_diagnosis/RESULTS.md), recomputing action-dependent belief, holding the past and diffusion noise fixed. Inspect both open and blocked directions at one state, wait versus interaction, first-step reward and vision. The engine table also reports the same commands with the true displacement supplied. Holding the address can itself cue staying put, especially under spatial RoPE. These are information interventions. A deployed motion predictor remains outside S1.
5. Use paired episode resampling for matched effects. No exposure means no estimate. Summaries must include sample counts, source identity, settings, and distinguish smoke from full. Check causal isolation, place effects, gaze fallback, corruptions, repeatability and real hardware footprint using existing checkpoints before launch.

## Boundary with S2

A sensed displacement can reveal that a move worked. Keep conditional reconstruction and action control separate. Self-fed dreams belong to S2. There use joint camera/address agreement, known stable versus changed versus unseen destinations, and distributions over fresh game futures at matched commands. A single recorded path is insufficient as a truth criterion for stochastic dynamics. Never promote an actor, select weights or start another training stage from an S1 interpretation.

## Operation

Use the project environment and a free GPU after training. A manual evaluation of a completed run uses the same monitor-selection code as the service. Replace the run directory and seed for world 2.

```bash
MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python -m saccade.eval.after_p1 --completed artifacts/saccade_ap1/p1_world1 1
```

The OnSuccess handler retains its unit, invocation and successful-exit checks. For AP1 set SACCADE_S1_SHA256 to the output of `.venv/bin/python -m saccade.eval.after_p1 --digest` when binding a service. The digest covers all eight evaluation modules. A naked `s1.py` hash only applies to earlier recipes. No hook is automatically installed. The numbered monitor history must match the selected and last checkpoints. The config, learner code, frozen inputs, corpus and PyTorch version must pass the trainer's identity check. Both modes stop at evaluation. Neither starts a continuation.

The run's `s1/` directory holds the selection, log, JSON results, checkpoint-bound reader and a compressed sample archive with query identities, gaze tape, generated outputs, controls and fork predictions. Results are published only after scoring. Preserve earlier artifacts when retrying. For direct integration checks only, run `.venv/bin/python -m saccade.eval.s1 CHECKPOINT NEW_RESULTS.json 12 10`. Limits switch to 192 queries and disable a passing blocker verdict. They bypass the current-training provenance match to allow historical checkpoint fixtures.

### Reading the output

- `eye` records the exact head version, acquisition counts, marginal termination calibration and paired changes in forecast NLL. The comparison follows each policy's own history, one independently seeded tape per episode. Common probe TSP scores both beliefs on the same exogenous current crop given the real periphery and lighting. This measures a different pathway from the release teacher. Uniform history, episodic sampling and the checkpoint release test have different budgets. Treat this as an effect estimate with uncertainty.
- `s1_1` through `s1_4` retain the historical organization. The S1.3 outcome calibration using the real next percept remains reactive. The generated tuple uses the pre-percept reward distribution and termination conditional on the sampled reward. Classifier accuracy is interpretable only with adequate power on all three corruption controls. Its action intervention leaves the original prediction and sensor condition present. A classifier can detect a disagreement among inputs alone.
- `s1_ap1.place` gives a paired comparison at the same set of clear ground cells. A negative difference in MSE favors the sensed intact read. A positive difference in terrain accuracy favors that read. Null is unmeasured. Earlier reads are retained in the cache. The zero record control passes a zero trace through the learned decoder, retaining its biases. The control leaves Mamba's own record intact. `current_read_mse_differences` includes status versus map and moving versus stationary frames.
- `archive_changed` means that the currently observed ground differs from the previous clear sighting. `archive_after_seen_change` requires an earlier visible change followed by a later return with the new ground still present. This second cohort was added after a support census found no exposures for the first in the 4,096 paired rows. The first remains unmeasured in the representative draw. The complete DEV census has 65 such returns in 58 games. We collect all of them separately as `different_on_return_census`. These extra samples are excluded from the random panel, probe training, classifier and all other averages. Report the old and new class alongside real-frame readability at both sightings. A difference since the last clear view may reflect an occlusion, and the new value may have been unknowable. Neither remembering the old terrain nor missing the new value automatically constitutes an error in memory.
- `engine_forks` uses one shared draw for the six alternative commands at each state. The first 128 roots were ordinary awake states, the other 64 were enriched for interactions. Never use the enriched panel's pooled event rate as a deployment frequency. The paired movement readings report both directions right at one state. Only actions changing the return enter the immediate reward score. Exact- and shifted-view archive groups use the original five-frame write eligibility. No current-frame observations enter a generated query apart from the declared displacement on sensed arms.
- Matched place and fork estimates use 2,000 bootstrap resamples of episodes. With fewer than two exposed games the interval is absent. Acuity, calibration and classifier measures retain the historical episode standard errors. Report every world separately. No inference about from-scratch gains of spatial RoPE can be made with one recipe alone.
