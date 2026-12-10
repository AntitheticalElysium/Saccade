# D2: native outcome-readout accessibility, declared before fitting

Purpose: determine whether beta's reward deficits with REAL successor evidence require changing the representation,
or whether the current frozen native input features support a better ordinary outcome head. This is an accessibility
diagnostic, not an end-to-end world-model fix or evidence about improved generated physical scenes.

Worlds: P1-F / beta checkpoint 10. Same architecture as each checkpoint's native Outcome; start from its own weights,
never swap a head between representation spaces. Freeze encoder, Mamba, embedding and generator. Native real inputs
are concatenated (predicted belief, percept embedding), just before the outcome trunk.

Data: canonical `s0_train400_labels.npz` raw episode identities, natural full-frame replay with environment reward
and termination observations only. First 300 episodes fit, final 100 validate; exclude episode-start dummy rewards.
Verify no raw episode identity overlaps the dev panel. No event rebalancing or simulator state features. Two input
policies: S1 random and the guided rule; both native belief histories and current crops are encoded coherently.
Same training episode/frame draw sequence per policy/seed. These policies are separate diagnoses of readout
accessibility/generalization, not a controlled test of just the current query versus memory.

Fit both reward and continuation losses (native G3), no new auxiliary targets. AdamW at the native configured base
LR/betas/epsilon/weight-decay convention, 600 updates, batch 1024, gradient clip at native threshold, two data-order
seeds (611120,611121), last checkpoint only. The native harmonizer G3 weight is fixed at the saved value. No training
extension or target-class checkpoint selection. Validation average NLL/BCE recorded every 100 updates to expose
fitting failure or overfit, not select a favorable class.

Evaluate baseline/refit on the exact cached real and generated features from D1, both gaze policies, same prefixes.
Use full reward distribution and exact reward-marginal death; random/risky/adjacent/sapling proper predictive readings
plus outcome-selected recall diagnostics. Refit never sees generated dev examples or their rewards. Report all
tradeoffs, not table recall alone. Changes are paired per episode; two head seeds do not estimate world-seed spread.

Interpretation: an improvement on held-out dev real-input targets establishes that those retained inputs can support
better prediction without modifying the encoder. It does not establish whether native training failed because of
optimizer competition, data policy or insufficient head training. If generated prediction remains bad after the same
head refit, do not call the world repaired. Failure to fit is not proof that the representation lacks information.
