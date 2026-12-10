# Plain PI: native outcome-readout transfer and action consequences

Declared before new fitting or model evaluation, 2026-10-18. User scope: evaluate existing plain PI first; exclude PI_ENTER. Longer world training, scratch training, encoder changes and LongMamba are deferred. Only separate files below are written. This is exploratory evaluation on previously opened DEV data, not sealed confirmation.

## Unresolved question

R45/R50 already measure poor first-action choices from emitted HUD tokens. R53/R54 already localize immediate graded consequence information and test HUD-token regression heads. The completed 20261018 world assessment measures scene forecast scores and recursive degradation, but its factual futures contain no deaths. Do not repeat those studies. The missing experiment is whether ordinary TRAIN-fitted **native reward and continuation readers** can interpret frozen PI's generated states, and how this compares with an expectation read directly from its action-conditioned belief.

## Models and interfaces

Exact D parent `oracle_v1/paired_event/training/paired_u0000.pt`, PI seeds1/2 `transport/pi_seed{1,2}/pi_u3000.pt`. Native D reference and plain PI complete transitions unchanged. IC/PI_ENTER are not evaluated here. The two PI adaptation seeds share D's seed7 ancestor; no isolated architecture or independent scratch-seed claim.

Three equal-capacity readout inputs, each81x448:

- **post**: actual observed successor token192 plus previous completed-action history256 during fitting; generated successor plus its generating history at rollout evaluation. This is a successor-aligned native reward/continuation interface.
- **belief**: current token192 plus action-conditioned history256, predicting the same next-step native outcome as an expectation. It has consumed the candidate outgoing action and is not a pre-action policy input.
- **root** control: current token192 plus outgoing-action one-hot17 padded to256; no dynamics belief. Same head architecture and train tape, fitted once per reader seed and shared across worlds.

Use the inherited per-token Linear448->256, LayerNorm, GELU readout, then mean-pooling and the existing `d4mj.agent.Heads` model body, reward lead0 (255 symlog twohot bins), and continuation logit. Fit only copies of the readout and model/reward/continuation parameters. No world, encoder, policy or critic optimizer. The native world remains eval-mode under no_grad with original parameter flags; changing flags or inference_mode can change numerical execution. Save before/after world digests and verify dummy-future causality.

## TRAIN fitting, calibration and audit

Reuse the source-bound Raw64-frame TRAIN pool and immutable long ledger. Partition episodes by SHA256(`episode_id + '/pi-outcome-v1'`) modulo10:0..7 FIT,8 CAL,9 AUDIT. These are disjoint head splits inside world TRAIN; they are not world-held-out. All DEV branch episodes are excluded from fitting and calibration.

The target population is uniform over (pool row, 16-frame start0..48), including all brightnesses. It is a finite cached-window population, not the natural environment distribution. Draw32,768 FIT,4,096 CAL and4,096 AUDIT roots, seed2026101807, using80% population-uniform plus20% uniform actual terminal targets. Account for **all** death-target rows, including natural terminal rows in the main pool. Inverse proposal weights make loss/metrics target the uniform cached-window population. Report counts and effective sample support. Overlapping windows are not independent episodes.

At each selected target s+15, the current state is s+14 and outgoing action is actions[s+14]. Use a seeded uniformly chosen context length8..15 ending at current state, so cold8-frame DEV and mature15-frame recursive histories are represented. The frozen world never receives the actual successor: append a dummy future and read the preceding row. Labels are `reward_led[s+15]` and `alive[s+15]` from the factual archive; current state must be alive. Generated stochastic branches are never assigned factual outcome labels for fitting.

Reader seeds191/192; same initial readout values, head initializations and sampled minibatches across worlds/routes. Fixed2,000 AdamW updates, batch128, lr1e-3, wd.01, betas(.9,.999), eps1e-8, clip1; existing per-loss RMS balancing decay.99 for importance-weighted native reward cross-entropy and continuation BCE. Save500/1,000/2,000 curves;2,000 is the endpoint, with no DEV early stopping or architecture sweep. The learning rate/cap are a diagnostic head-fitting budget, not a published actor recipe or a convergence assertion.

Fit one positive temperature scale and intercept for continuation on CAL only, weighted BCE plus1e-3(log(scale)^2+intercept^2), bounds scale[.05,20], intercept[-20,20]. Primary probabilities use this TRAIN-only calibration; raw outputs remain saved. AUDIT remains unused by fitting/calibration. Reward uses the existing canonical inverse-symlog of mean symlog-bin center; label it a canonical decoded reward, not an exact native reward expectation. Report held-out real-state reward NLL/error, terminal AUROC/AP, weighted Brier/NLL and class support. A failed head audit limits the test; it cannot prove representation information is absent.

## Existing DEV counterfactual evaluation

Exactly DV16's200 opened opportunity roots /143 episodes, selected by its fixed seed20261030. Reuse cached Raw eight-frame context tokens after source/order verification. All17 first actions remain primary, including SLEEP. Every branch then follows the same stored15-action continuation. Simulator labels are the existing32-key P(dead by k), k1..16. No new simulator collection or label fitting. The continuation is an open-loop diagnostic tape, not a deployable policy.

Generate D's point trajectory and8 plain PI samples per action, H16. Common Gaussian/Gumbel draws across candidate actions and across PI seeds reduce comparison variance while preserving each action's marginal law; samples are independent within an action. Native history rolls at15 frames. Store per-step calibrated/raw continuation, reward, decoded HUD health and timing; no controller is installed. Pairing across actions is a variance reduction device, not an asserted coupling of the real counterfactual worlds.

For each path and readout route, predicted survival through k is the product of its stepwise continuation probabilities; mean over model samples gives the forecast. The belief reader is evaluated before each transition with that outgoing action, the post reader after it; the root control uses the current state's tokens and outgoing action. Terminal survival cannot recover at a later step. The root belief forecast at H1 is also a direct, no-imagination consequence measurement. H16 belief forecasts include generated histories and must not be called a direct H16 root readout.

Primary endpoint: calibrated post-reader H16 consequence forecast, each seed reported. Diagnostics: other routes, raw probabilities, H1/4/8/16, sample-size prefixes1/4/8, and SLEEP-minus-NOOP forecasts. Report squared error against P32 (excess Brier), within-root centered action-effect error, mean-root pair-order AUC, and selected-action expected survival with uniform ties across all17 actions. Add the outcome-independent uncertainty term for full Bernoulli Brier. These are model decision diagnostics, not BC replacement or trained-actor performance. No action exclusion or risk/readout choice after results.

One-step real-state control: encode the stored key0 actual successors, feed the same post reader with the root's matching action history, and score classification against that key's actual dead flag. This tests reader transfer on world-held-out real observations. When comparing a one-real-future chooser, judge it against the other31 keys, P_other=(32*P32-dead_key0)/31, to remove shared-key optimism. Do not call one observed branch a calibrated prior probability forecast. Later stored snapshots do not provide complete real histories and will not be used as teacher-forced outcome controls.

Episode-cluster bootstrap4,000 draws, seed2026101808, preserving the root-weighted estimand; repeated roots within an episode stay together. Report both reader seeds rather than choosing a favorable one. Reader-seed variation and PI adaptation variation are not folded into episode intervals or advertised as scratch replication. All source hashes, data identities, failed checks and intermediate files are retained.

## Interpretation and execution

The experiment should distinguish a faulty/inadequate reader from real-to-generated transfer failure, immediate belief access from recursive consequences, and Monte Carlo noise from persistent action errors. State the training/off-policy coverage limits. A positive supports taking this frozen candidate to a bounded actor pilot; it does not establish actor benefit. A negative identifies a concrete current limitation without requiring every theoretical property to be solved. No empirical actor gate is fabricated, and perfect world prediction is not required.

Use one GPU job at a time, four CPU threads and separate `artifacts/eda/pi_outcome_evaluation_v1`. Run resource/correctness smokes first. Preserve original experiments, checkpoints, NOTEBOOK, WHITEBOARD and sealed sets. No dynamics retraining or architecture modifications.
