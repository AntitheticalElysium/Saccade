# AW1.6 review for Claude and the operator

**Latest review of 4cf4db12.** [The paired scorer is fixed and publication uses atomic rename](CURRENT.md). The original patches below are historical.

**Update.** See the [review of 851059ba](FOLLOWUP.md) before using the runner advice below. It includes a further paired-test correction.

**Include teacher feedback on the agent's own visits. Keep the four layers before the look and four after it in AW1.** The new spatial interpretation is separate research. AW1.6 should inherit the exact-camera AP1.6 parent, with the geometry assumption stated. Nothing here has been launched or applied to either staged package.

## What passed

I reran [the staged CPU tests](../20261228_aw16_motor/test_aw16.py) in four processes, 9 + 4 + 2 = 15 passing. I repeated six with the Python-side optimizations. The learner and watcher have separate optimizers and random streams. The early phase hears the coarse pass, predicted belief and instruction. The later layers continue the same thought with the sharp view and corrected belief. The eye gets no motor intention. These tests support forwarding, causal isolation, optimizer state and single-step agreement on CPU. They do not train the motor or exercise the GPU kernels. [Plain](suite_plain.json) · [Optimized subset](suite_fast.json) · [Harness](check_parent.py)

**My earlier reset test missed the optimized loss.** Both my earlier measured-camera drill and the original staged drill specialized a trainer before enabling the rewritten loss. The helper copies the globals dictionary. I reproduced the wrong binding and the correct one with the real functions and the CPU-compatible optimization subset. AP1.6's live lookup and AW1.6's new specialization order both refer to the fast loss. The current [fast.py](../20261227_ap16_mazes/fast.py) orders the drill correctly. Verification across a real GPU restart still belongs on Claude's device checklist. [Wiring proof](wiring.json) · [Code](wiring.py)

## Training decision

A policy can make a small error that puts the next observation outside the demonstrations. The point of asking the teacher on that visit is to provide an answer there. This is the state-distribution argument in [Ross, Gordon & Bagnell, 2011](https://proceedings.mlr.press/v15/ross11a.html). The proposed schedule resembles DAgger. Its reuse and goal redraws differ from the original guarantee. December's small agents differed in architecture, world readiness, cues and data. Their scores support taking the risk seriously and do not estimate its causal size.

In the actual queue logic with the planned lengths, all 14 × 16 = 224 games enter the stream. They occupy 672,672 of 3,072,000 frame slots (21.90%). At most 672,000 have motor labels before skipping occasions when the teacher abstains. One viewing uses the original goal and two redraw it. There are 224,000 distinct executed steps. First and last self-generated frames landed at updates 201 and 2,863 in the schedule fixture. The exact boundaries can move with stream alignment. The fixture uses synthetic episode contents and the real scheduling code. [Boundary results](boundary.json) · [Staged lessons](../20261228_aw16_motor/lessons.py)

Keep actual play and the recorded exam. Track first-view and repeated demonstrations separately, teacher disagreement on the newly visited states, turn reversals, and score by quarter in the 4,000-step games. A favorable score under exact depth and pose would demonstrate this system with those sensors. No uncorrected motor rerun is necessary to make a first deployment decision.

## What the exam identifies

I replayed [the exam](../20261228_aw16_motor/examine.py) and its actual seeds, masks, stream ordering and grouping. There are 96 DEV walks, 48 per size. The two sittings give 13,511 hidden pairs in 88 walks. They concern the same physical point in the same recorded walk. But 13,255 pairs have different fixations at that decision, and the instruction and reward histories generally differ. Only 4,661 pairs have both objects completely absent for 65 steps. About 5.47% of all single “must remember” cases still show one to 24 pixels of the sought object. Calling these *below the teacher's visibility threshold* is accurate. [Raw counts and falsifiers](exam.json) · [Code](exam_contract.py)

The strongest falsifier asks the teacher at the present decision about the *previous* instruction in each sitting. It gets both actions right 99.27% [99.11, 99.43]. It has teacher access, so it is a logical counterexample, not a model score. Repeating only the last teacher command gets 58.65%. Blindly copying the recorded action cannot answer these pairs because the labels must differ. The exam is useful for following a persistent goal. Passing it cannot establish an immediate response to a new goal, mental imagery or a particular way of asking memory. The 20.6% threshold came from a different panel. Retain it as a historical reference only.

The simple chance that at least one of 5,120 uniformly sampled older cells comes within 0.7 m of the sought center is 95.28% overall and 89.08% on the large-maze **eligible test decisions**. This uses the recorded sensor geometry, object centers as a diagnostic, and independent draws with replacement. The existing census uses a different set of opportunities. Neither number says the network recognized the target.

### A direct goal-change test

Keep a single factual trajectory through a genuine reward. On the next decision, duplicate its runtime state, including every generator, temporal cache, prior, thought and archive. Change only the new instruction to two legal, previously noticed, entirely absent targets with different teacher actions. Keep the camera, observations, actions, memory indices and eye identical. The play code runs both halves and recomputes the belief. Neither branch contaminates the factual walk. Retain the branch scores, paired correctness, and how strongly the two responses prefer the right assignment over the wrong one. This still measures instruction sensitivity, not imagery.

[Panel](switch_panel.json) · [CPU validation](switch_smoke.json) · [Scorer](switch.py). 863 legal goal pairs at 317 reward boundaries in 84 mazes. Of these, 375 pairs at 149 decisions in 60 mazes demand at least 65 steps with neither object visible. Reusing the same command cannot pass any pair. I ran the literal branches on two real prefixes through positions 111 and 121 with a deliberately nonzero **untrained** motor on the 20% world. The sampled memories and looks agreed, the replayed factual logits matched within 1e-6, and a goal change moved logits. No AW1.6 behavior is claimed. Use the model's actual deployed eye, and report deviation from the original uniform-look exam separately.

Run from the repo root with a completed compatible checkpoint. CPU is the default. This is a full-prefix diagnostic and may be slower than the regular exam. A GPU run requires its own available device slot and remains unverified.

```sh
.venv/bin/python artifacts/experiments/20261228_aw16_review/switch.py --checkpoint artifacts/saccade_aw16_maze/world1/latest.pt
```

## Before AW1.6 launch

1. Acquire the lock **before** clearing the rehearsal. The current header would clear a running rehearsal before detecting lock contention. I tested it with a marker in place of the cleanup, and verified the reordered header leaves the marker untouched.
2. Check replay provenance. [train.py](../20261228_aw16_motor/train.py) will discover a future round if its manifest is present. [play.py](../20261228_aw16_motor/play.py) will skip an empty round based on the same marker. If a consumed round vanished, a launch from a later stage could otherwise replay it with the wrong actor. I reproduced those decisions on private fixtures. No evidence says the live AP1.6 data is affected.
3. [runner.patch](runner.patch) is a **proposed, unapplied** patch for the staged launch that includes the lock repair. It verifies the saved stream order and round set before training, binds a pending round to the exact actor, checks the run identity and hashes of both lesson files, and publishes the manifest last by rename. It adds the helper to the run identity. It assumes a fresh AW1.6 start. It cannot validate previously unsealed games as trustworthy. A direct trainer call bypasses the launcher's initial checks. For the lock fix alone use [early_lock.patch](early_lock.patch) instead of the combined patch. [Fixture code](protect.py) · [15 checks](seal_tests.json) · [Guard](round_guard.py)
4. Review the patch before a first launch. Rerun the CPU and GPU checks on the chosen tree, including the real optimized first update after a stop, one played and reloaded round, and the official-length memory budget. I checked patch applicability, shell syntax and its helper on valid and damaged state. The original 15 CPU tests were on Claude's staged tree. No graphics-card time or AW launch was used.
