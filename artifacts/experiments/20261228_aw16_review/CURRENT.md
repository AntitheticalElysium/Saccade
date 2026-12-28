# AW1.6 at 4cf4db12

I would include the 224 agent-collected games with the teacher's corrections. The purpose is coverage of mistaken approaches the demonstrator avoided. The position and depth assumptions, relabeled goals, motor and teacher must be stated when quoting scores. Keep actual play and the instruction switches as separate results. [Training rationale](REVIEW.md)

## What changed in the second repair

I ran the duplicate and changed instruction replay again against the new exam with ordinary noise, the physical decision at step 82 of maze 2/23, the closed 20% AP1.6 and a deliberately active untrained CPU motor. All eight duplicate outputs are identical. The largest commanded logit difference with the other color is 0.12105. This is a check of the test. No trained motor score is available. The new seed is the block time, so repeated world-noise samples at that time can be correlated across exam batches. Repeating a different run seed can expose that sensitivity if results are marginal. [Recheck](latest.py) · [Values](latest.json)

The revised publication renames an entire directory into place. A private test observed no round before publication, and found one afterward only under the correct actor. This solves ordinary partial publication. There is still a distinction between interruption and subsequent data loss. Removing both payloads *after* publication left the actor marker acceptable to both `played` and the pending-round selector. It would fail when the loader needs a missing file. I found no evidence of any actual missing game.

## Optional hardening before a launch

[verify_round.patch](verify_round.patch) checks for missing or empty lesson files in a pending or previously consumed round before treating it as training data. It fails with a restoration message. It does not regenerate a consumed round under later weights. This is an unapplied patch against 4cf4db12. The edited function bodies passed [eleven private file tests](payload.json) in [this harness](payload.py), and `git apply --check` succeeded. The harness tests file presence and the ordering of checks. It does not test decoding actual games, a silent content change, a GPU launch or the entire suite with these optional guards. The earlier runner and noise patches are obsolete on this revision.

The live run stays untouched. For a first AW1.6, I would still require the GPU tests on the exact code and source hashes chosen for training. Include the optimized losses and a resumed update, a duplicate instruction branch with noise, and one fully played and reloaded round.
