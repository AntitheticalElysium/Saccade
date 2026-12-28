# Review of the revision at 851059ba

**Update.** [The revised 4cf4db12 scorer now passes the duplicate control](CURRENT.md). Do not apply the old patch to it.

**This supersedes the runner advice in the first review.** The lock now precedes cleanup, the ordinary comparison fixes the motor's random draws, the count is 96, and the scorer uses the 375 first-decision pairs in 60 mazes from our common panel as the instruction test. It uses 5,120 candidates and a uniform tape like training. The independent live check used the inference count and the deployed eye. Both are useful.

The guard against replaying another actor's games has improved. The marker now pins the actor. I verified it rejects a marker with the wrong actor. A marker matching the actor but missing both payloads still returns true in `played`, and the pending-round selector accepted it in a private fixture. A normal restart with the files intact is different from recovery after corruption. An absent old game now risks a load failure. Before relying on recovery, validate that games.pt and facts.pt exist, and preferably record their digests and round number. An atomic rename for the manifest keeps a partial JSON write from being mistaken for a complete round. Do not apply the original combined patch to the revised code.

## The remaining paired-test error

**The two calls can still return different logits when the instruction is identical.** The private generator is reset in [examine.lived](../20261228_aw16_motor/examine.py). The world's shortcut loss additionally samples corruption levels and noise from the device's default generator. That changes both the filed denoiser notes and their quality. The motor then overhears a pass that can read those notes. The new live-versus-batch test zeroes noise and fixes levels to test the computational order. It cannot expose this discrepancy.

I repeated the same goal, then changed the goal, on the real reward boundary at step 82 of maze 2/23. Real looks, real shortcut draws, 5,120 sampled candidates, CPU, the frozen 20% world and an untrained deliberately activated motor. The duplicate branch had the same pictures, fixations, memory draw indices and input belief. [Reproduction](recheck.py) · [Unmodified run](noise.json)

| Largest absolute difference | Original scorer, repeated goal | Same generator state, repeated goal |
|---|---:|---:|
| Write quality | 1.891 | 0 |
| Filed note | 12.961 | 0 |
| Overheard token | 0.136 | 0 |
| Motor logit at decision | 0.001537 | 0 |

The effect was small in this example, relative to a real goal change (0.121). It still matters when the test asks which sign a nearly tied logit contrast has. It invalidates the logical guarantee for a deterministic policy blind to the instruction. It does not demonstrate an error in any trained policy.

[match_noise.patch](match_noise.patch) is an **unapplied** change to the 851059ba examination only. It forks the device RNG only around the world's loss. It advances a fixed private stream once per factual chunk. Counterfactual calls start from the same state. The ordinary two sittings use one world stream too. No training changes. [Test of the actual patched function](match_noise.py) · [Results](matched.json). With the patch, all eight duplicate-branch comparisons were bit-identical and a real goal change still moved logits by 0.12094. The CPU test ran with ordinary noise enabled. Repeat this duplicate control on the GPU before interpreting the sign test. No releases or launches were changed.
