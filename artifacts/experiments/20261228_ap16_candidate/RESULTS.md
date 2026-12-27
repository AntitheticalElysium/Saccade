# AP1.6 camera and three memory rounds

**For joint review.** The model, optimizer, camera, 64 and 256 schedules, activation checks, memory, controller, checkpoint recovery and full monitors have run together in a short rehearsal. I left production inactive. The new option has its own location in the experiment tree and cannot resume the older exact-geometry package. Neither `saccade/` nor [the staged launch](../20261227_ap16_mazes/PLAN.md) changed here.

[What the agent learns](../20261228_camera_world/DESIGN.md) · [Controlled result with a trained world](../20261228_camera_world/READOUT.md) · [Cost and safeguards](../20261228_camera_world/PRICE.md) · [Editable schedule](../20261228_camera_world/clock.html)

## Proposed configuration

- Keep the three situation queries before Mamba layers 4, 5 and 6. Give the learner an estimate of the current camera pose and covariance in a relative frame. Ask where visible surfaces have been seen. Let the next estimate refine the preceding one. The repeated computation represents a single measurement. A world change clears the previous evidence.
- Use the 27×27 pooled RGB periphery, a recorded relative displacement and a noisy copy of that displacement. Distance is estimated from RGB. Forecast from the pose available before the new picture. Update from that picture, then file under the resulting estimate. Every 64 observations, revise the positions attached to at most the last 128. Do not change the recorded contents or the earlier forecasts. See the [causal order](../20261228_camera_world/chronology.py).
- The world and eye keep their original jobs. Teach the camera by matching nearby views and recovering the more reliable relative path. The stronger motion record is private to these losses. In the proposed maze arm that record is made from real simulator steps. This supplies a nearly exact path up to an origin. It is a privileged reference. There is no absolute pose field, measured depth, object target or expert recommendation in the agent inputs. [Changing the teacher](../20261228_camera_world/private_cuda.json) changes both camera losses while leaving the fixed-model forecasts, posterior and memory unchanged.
- The learning rate for the new camera peaks at .001 under the same schedule factor as the world. The eight disturbance levels of the joint pilot are repeated across 16 lanes and ramp up in 205 updates. A quarter of the lanes see the original steps. The learner records the previous movement errors. The **additional** use of these errors to rescale movement noise and to adjust inferred travel is held out during training, based on [the matched continuation](../20261228_camera_world/DURING.md). A calibration fitted to TRAIN at an actual checkpoint is a separate diagnostic. No previous calibration is bundled as learned knowledge.
- AP1 observes what actions were executed. The [4+4 motor](../20261227_aw1_refinement/RESULTS.md) learns what to do in AW1. There is no actor, imitation or expert policy in this arm. No result below is gameplay.

## Real controller and monitor

This test used the actual controller with 16 real streams. I compressed the schedule to 16 short updates and four long updates for 32,768 frames. I moved the start of teaching and late memory fields forward, used 32 bootstrap sites and 32 first head updates, and moved the onset of world bootstrapping to update eight. The full qualification **panel** and full visual monitor in this test retained the original settings.

| At rehearsal update | First check, 16 | Second check, 20 |
|---|---:|---:|
| Eye version released by the real guard | 3 | 7 |
| Early visual delta against uniform | −0.0000000024 | −0.0000000067 |
| Reward delta against uniform | −0.000407 | +0.000039 |
| Changed reward delta | +0.000182 | +0.000021 |
| Monitored G1 | .27905 | .25481 |
| Eye qualification time | 100.0 s | 153.0 s |
| Peak allocated GPU memory in process | 4.24 GiB | 4.25 GiB |

[Full record](full_panel.json) · [Readout](panels.py) · [Negative cases](refusal.json)

Each check used all 720 roots across 48 mazes, six draws per root, 32 warm and 32 evaluated observations, and 4,000 bootstrap samples. On the second the incumbent also ran. Each G1 monitor read 2,000 windows at all eight levels. The controller remained uniform until released. After loading from the checkpoint it used the earned 80/20 mixture for the four long updates. It served version 7 at the end, after the last training observation. The first check accepted a small ordinary-reward loss inside the fixed .01005 allowance. This early visual signal is effectively tied. Passing the gate verifies wiring and a decision, not useful learned attention. As in the staging design these short release windows have no old store to query. The independent visual monitor runs through real histories.

I also fed the real decision function five deliberately altered sets of scores. Missing evidence, inconclusive evidence and a harmful first candidate kept the served share at zero. A worse challenger left the incumbent at 80%. A harmful incumbent with no usable replacement returned the agent to uniform. These are control-flow tests. [Negative study](negative.py)

## Where the measured schedule lives

The owner can review [entry.py](entry.py) with [the exact adapter](arm.py) and compare it with [the staged trainer](../20261227_ap16_mazes/run.py). No one needs to copy the timing harness. The actual rates come from [the complete active workload](../20261228_camera_world/PRICE.md). This implementation invokes the same camera, cache, controller and derivative choices, with a fresh world, the ordinary learning-rate schedule, its real qualification, full panels and source-checked checkpoints. The temporary timing eye is never loaded.

```bash
K=artifacts/experiments/20261228_ap16_candidate
.venv/bin/python "$K/entry.py" show
.venv/bin/python "$K/checks.py"
.venv/bin/python "$K/panels.py"
.venv/bin/python "$K/negative.py"
```

The first command prints a proposed identity with readiness **false**. The second checks the baseline and refusal and recovery cases. The third requires the local rehearsal files, whose summary is committed. The fourth requires only that summary. The [shell entry](launch.sh) is the opt-in successor in its **own** folder. It requires the staging owner's review decision with the printed arm, mode, identity and a positive readiness flag. No decision is supplied here. A start acquires an exclusive lock, uses the same idle-card checks, revalidates the configuration and device and writes only to the new arm's output under `run/world1`. No queue, automatic launch or AW1 follows. The older script would still use simulator position and depth.

The [ten monitor levels](prior.json) are the original December run at the same observation counts. If G1 exceeds that reference by over 15% twice running, the program stops after saving, before requesting more data. The next start will also pause until the owner records the last checkpoint actually reviewed in the decision. This is the earlier inspection rule, not a claim that the two G1 scales are *comparable*. The new agent learns RGB latents and lacks exact geometry. A changed representation alone can change G1. Inspect the same decoded colors, action forks and first touches under matching sensory access before deciding to continue or calling one architecture better. The earlier 96-maze judge does not yet speak this complete camera state.

The short rehearsal command is `check.py LABEL PHASE UPDATES` inside the guarded GPU wrapper in [the reproduction notes](../20261228_camera_world/GUIDE.md), replacing its last script path with `../20261228_ap16_candidate/check.py`. The check is bounded at 20 updates and expects an unused rehearsal output. The two full gate and monitor runs used `large cut 16`, then `large restore 20` in a fresh process. There is no forced release path in the rehearsal.

## Sources and sensory boundary

There are two reproduction details that matter for handoff.

1. The staged maze package is generated and ignored by Git. Rebuilding its maze ancestor from the Craftax parent `b18143be` fails the pinned hash of `model.py`. The earlier maze was built from **88236153**. The carried phase gradient from b18143be is already restored by the [runtime refresh](../20261226_query_speed/refresh.py). Starting from 88236153 and applying the tracked edits in chronological order reproduced all **13** source files byte for byte, in an isolated directory. Run `lineage.py` to verify that build. Optionally supply a new empty path name that does not yet exist to keep the verified build under it. If reconstructing an absent generated package on another checkout, the printed saccade folder corresponds to `artifacts/experiments/20261227_ap16_mazes/arm/maze/saccade`. None of the staging owner's files need updating when they are already present and pass the hash test.
2. An imported geometry helper previously opened a judge cache to get the ordering of maze identifiers. It read no score and the order did not enter training. I replaced this dependency with the original sorting rule. [The check](boundary.py) verified all 96 identifiers, then blocked any further opening of archives, research results or model checkpoints and initialized the full learner. It has **17,064,846** model parameters, including 79,842 for location and optical distance. The controller's own independently fitted network is separate. [Initialization report](boundary.json)

The program depends on the staged kernels, this repository and its local history, the ordinary maze corpus and the tested Python and CUDA environment. It does not require a learned camera checkpoint or a served eye before learning. The later research probes require their corresponding recorded histories. The implementation is a measured, version-specific adapter. Port the tested operations directly for an eventual canonical implementation.

## Restart and cache comparison

I first compared the uncached learner on an uninterrupted short schedule to the same run restored after the first checkpoint. [Original result](second_receipt.json), at `b40c3d30`. That exposed an integration gap in the prototype. Its measured long-update optimization in the timing harness had no way to run in the first combined trainer. This version binds it to the actual checkpoint used for each 256-step update and **checks that it ran**. The drill counted 256 reuses, 64 for each of four long updates and zero in every short update.

In the final test I deliberately appended a spurious step, a partial gaze record, a spurious completed eye log row and a torn one after the checkpoint, in the disposable trial. A separate process loaded and continued at the change of length. That result matched a fresh uninterrupted run.

- All 12 final state groups matched exactly, including optimizer, the camera history, RNG states, the ledger, Mamba and fixation controller. The per-step values apart from time and peak allocation, qualification and monitor rows, eye training log and binary gaze trace matched too.
- A further comparison with the original uncached implementation gave the same training terms, monitors, gaze trace, model, optimizer and camera payload. The first comparator flagged a difference here. The only differing fields across versions were the names `cfg.implementation.method` and `camera.format`. I verified the exact values of both tags and compared the payloads in memory. This normalization applies **only** to the separate cross-version analysis. The unchanged restart test, source hashes and resume refusal do not normalize anything.
- [Final result](trial_receipt.json) · [Explicit comparison](verify.py) · [Interruption](interrupt.py) · [Earlier derivative failure and fix](../20261228_camera_world/RESTORE.md). The final sequence was `trial cut 16`, then the CPU interruption script, then `trial restore 20` and `trial continuous 20` in separate processes, and finally the CPU `verify.py trial`. The cross-version comparison also reads the earlier scratch checkpoint. Do not reuse its state for training.

The full-rate entry has an additional [disposable start test](standard_start.json) using its own method signature. This used **the actual uncompressed AP1 schedule**, two complete updates, 2,048 observations. It loaded no prior learner and had no release due yet. The first check had stopped before initialization because this desktop exports `QS_NO_RELOAD_POPUP`. The historical parent rejected every variable beginning `QS_`. The new guard exempts only that desktop field and still rejects all training overrides and unknown fields with that prefix. I also tested the prior 10 monitor readings, missing and nonfinite results, two consecutive warnings, review acknowledgment and recovery of a torn final journal line. [Driver checks](checks.py)

## Decision

This is an available option for the owner to review. The full training, held-out scientific evaluation, checkpoint-specific calibration and live AW1 policy have **not** been run on it. The short measurement includes the eye, the location lesson and memory paths. The study of actual correction quality used a longer model fit with recorded uniform fixations. It is possible for the controller and location mechanism to pass their respective tests and develop differently together. I would compare the first actual checkpoint to its own counting-only and foreign-map controls before making claims about the full system.
