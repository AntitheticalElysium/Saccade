# AW1.6 at 4cf4db12

I would include the 224 agent-collected games with the teacher's corrections. The purpose is coverage of mistaken approaches the demonstrator avoided. The position and depth assumptions, relabeled goals, motor and teacher must be stated when quoting scores. Keep actual play and the instruction switches as separate results. [Training rationale](REVIEW.md)

## What changed in the second repair

I ran the duplicate and changed instruction replay again against the new exam with ordinary noise, the physical decision at step 82 of maze 2/23, the closed 20% AP1.6 and a deliberately active untrained CPU motor. All eight duplicate outputs are identical. The largest commanded logit difference with the other color is 0.12105. This is a check of the test. No trained motor score is available. The new seed is the block time, so repeated world-noise samples at that time can be correlated across exam batches. Repeating a different run seed can expose that sensitivity if results are marginal. [Recheck](latest.py) · [Values](latest.json)

The revised publication renames an entire directory into place. A private test observed no round before publication, and found one afterward only under the correct actor. This solves ordinary partial publication. There is still a distinction between interruption and subsequent data loss. Removing both payloads *after* publication left the actor marker acceptable to both `played` and the pending-round selector. It would fail when the loader needs a missing file. I found no evidence of any actual missing game.

## Optional hardening before a launch

[verify_round.patch](verify_round.patch) checks for missing or empty lesson files in a pending or previously consumed round before treating it as training data. It fails with a restoration message. It does not regenerate a consumed round under later weights. This is an unapplied patch against 4cf4db12. The edited function bodies passed [eleven private file tests](payload.json) in [this harness](payload.py), and `git apply --check` succeeded. The harness tests file presence and the ordering of checks. It does not test decoding actual games, a silent content change, a GPU launch or the entire suite with these optional guards. The earlier runner and noise patches are obsolete on this revision.

The live run stays untouched. For a first AW1.6, I would still require the GPU tests on the exact code and source hashes chosen for training. Include the optimized losses and a resumed update, a duplicate instruction branch with noise, and one fully played and reloaded round.

## A note on the separate 500-step dream test at 4ecb2f26

I checked the [new camera study](../20261228_maze_dreams/PLAN.md) because it matters to localization. The [long-reading loop](../20261228_maze_dreams/reading.py) supplies subsequent recorded instructions as well as recorded commands. Across 48 × 500 real steps of the small mazes, **all 245 instruction switches coincide with rewards and all rewards have a switch**. Each of the 48 tapes has at least one. [Computation](mission.py) · [Recorded counts](mission.json)

The instruction for an incoming frame is consumed after [that view and reward are drawn](../20261228_maze_dreams/dream.py). It can inform **later** predictions. This is a legitimate test conditional on the real task stream. It isn't a rollout free of later event information. The short practice test deliberately uses one unchanged instruction, so this specific issue does not apply there. In the full comparison I would report performance up to the first switch and one fixed-instruction long run beside the externally instructed one. An alternative for autonomous training is to change the goal on the simulated reward according to a declared task process. The resulting later worlds need not match the recording. A disparity between schedules does not by itself establish leakage into Saccade's weights.

For interpreting geometry I would hold the measured trajectory and instructions shared while testing the memory contrast. In a real dream a generated observation can continue an internal hypothesis, but is not an independent measurement resolving the accuracy of the original path. Keep that evidence private to the branch. This is an analysis of inputs, not a rerun or review of all dream tests.

**Resolved at 9b37a450.** Claude changed the long and short dreams to use one instruction throughout each rollout. I exercised the actual selection loop using a different marker for every timestep, with synthetic recording and model stand-ins. In the previous loop, all 2,000 calls for the four long conditions and all 256 for the four short ones passed a later marker. In the revised loop **zero of 3,216** calls across all three plans did. The plans still condition on future commands. This check establishes the source of the instruction, without testing how the trained agent responds. [Harness](mission_fixed.py) · [Result](mission_fixed.json)

## The fixed-memory diagnostic in 89248de2 and 21a37731

This is **specific to the intervention that should hold memory fixed**. It does not change the AP1.6 weights, awake storage or the unmodified rollout. The real archive survived the following tests byte-for-byte.

[The dream step](../20261228_maze_dreams/dream.py) hides each new imagined row from subsequent reads under this intervention. But before doing that, the first imagined step settles the preceding transition. That transition ends in the dream and begins at the last real row of the fork's private copy. It attaches the simulated outcome, surprise and command. The number of live rows is unaffected. The original test counts rows and stops after exactly four steps. The denoiser excludes its four most recent rows from spatial retrieval, so the changed last real row first becomes eligible at **step five**.

I checked the final checkpoint on two recorded walks (2/0 and 2/1) with a 12-step prefix. With all four sources held, the first four predictions matched direct one-jump forecasts exactly. On the fifth step the maximum absolute RGB difference in [0,1] was 0.05274. The peak was 0.08024 at step ten. With only that boundary write withheld, every comparison over 12 steps was exact. The direct control used the same query clock and random samples. [Reproducer](boundary_read.py) · [Per-step results](boundary_read.json)

[hold_boundary.patch](hold_boundary.patch) is a proposed, **unapplied** correction against 21a37731. It suppresses exactly one call, only at the boundary of an explicitly frozen-memory test, and checks row content and equality across 12 steps. It does not change the prescribed update under normal gameplay or permit writing imagined evidence into the real agent. The extended test failed against the unmodified implementation in the private copy. [Private suite driver](freeze_check.py). This test identifies an imperfect isolation between treatments. It does not say the published long-dream difference is due to this one row.
