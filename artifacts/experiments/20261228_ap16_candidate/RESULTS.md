# AP1.6 camera and three memory rounds

**Projected at 12 h 41 min. No full launch.** [See the final timing](#budget-on-the-owner-version) and [final version checks](#checks-on-the-final-identity). The initial integration and the later chronological sensor are distinguished below.

**For joint review.** The model, optimizer, camera, 64 and 256 schedules, activation checks, memory, controller, checkpoint recovery and full monitors have run together in a short rehearsal. I left production inactive. The new option has its own location in the experiment tree and cannot resume the older exact-geometry package. Neither `saccade/` nor [the staged launch](../20261227_ap16_mazes/PLAN.md) changed here.

[What the agent learns](../20261228_camera_world/DESIGN.md) · [Controlled result with a trained world](../20261228_camera_world/READOUT.md) · [Cost and safeguards](../20261228_camera_world/PRICE.md) · [Editable schedule](../20261228_camera_world/clock.html)

[Measurement requirements](../20261228_relative_teacher/RESULTS.md) · [The three rounds](../20261228_camera_world/ROUNDS.md) · [AW1 handoff](../20261228_aw1_camera_contract/RESULTS.md)

## Proposed configuration

- Keep the three situation queries before Mamba layers 4, 5 and 6. Give the learner an estimate of the current camera pose and covariance in a relative frame. Ask where visible surfaces have been seen. Let the next estimate refine the preceding one. The repeated computation represents a single measurement. A world change clears the previous evidence.
- Use the 27×27 pooled RGB periphery, a recorded relative displacement and a noisy copy of that displacement. Distance is estimated from RGB. Forecast from the pose available before the new picture. Update from that picture, then file under the resulting estimate. Every 64 observations, revise the positions attached to at most the last 128. Do not change the recorded contents or the earlier forecasts. See the [causal order](../20261228_camera_world/chronology.py).
- The world and eye keep their original jobs. Teach the camera by matching nearby views and recovering the more reliable relative path. The stronger motion record is private to these losses. In the proposed maze arm that record is made from real simulator steps. This supplies a nearly exact path up to an origin. It is a privileged reference. There is no absolute pose field, measured depth, object target or expert recommendation in the agent inputs. [Changing the teacher](../20261228_camera_world/private_cuda.json) changes both camera losses while leaving the fixed-model forecasts, posterior and memory unchanged.
- The learning rate for the new camera peaks at .001 under the same schedule factor as the world. The eight disturbance levels of the joint pilot are repeated across 16 lanes and ramp up in 205 updates. A quarter of the lanes see the original steps. The learner records the previous movement errors. The **additional** use of these errors to rescale movement noise and to adjust inferred travel is held out during training, based on [the matched continuation](../20261228_camera_world/DURING.md). A calibration fitted to TRAIN at an actual checkpoint is a separate diagnostic. No previous calibration is bundled as learned knowledge.
- AP1 observes what actions were executed. The [4+4 motor](../20261227_aw1_refinement/RESULTS.md) learns what to do in AW1. There is no actor, imitation or expert policy in this arm. No result below is gameplay.

## Real controller and monitor

The original rehearsal, before the final sensor draw revision, used the actual controller with 16 real streams. I compressed the schedule to 16 short updates and four long updates for 32,768 frames. I moved the start of teaching and late memory fields forward, used 32 bootstrap sites and 32 first head updates, and moved the onset of world bootstrapping to update eight. The full qualification **panel** and full visual monitor in this test retained the original settings.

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

## Final sensor boundary

Checking causality for [the AW1 handoff](../20261228_aw1_camera_contract/RESULTS.md) uncovered a separate reproducibility problem. At a fixed instrument input, earlier outputs were already protected. But when **generating** measurement errors the disturbance table was sized by the longest total journey in the whole batch. Changing later movement could therefore shift the earlier random draws. Replacing the second half with stillness changed the first half in 372 of 512 lane-steps at length 64 and 1,536 of 2,048 at length 256. This is a failure of a fixed-randomness intervention. It is not evidence that the model inferred the future from the distribution in ordinary training.

The [owner version](maze_instrument_schedule.py) now reserves a fixed group of draws by observation and lane. The slow gain changes at 20 m from the last world boundary within the update. Starting a new world also starts a new gain. Earlier prefixes use previously recorded movements. The teacher retains its own clean record. Each update still draws a new disturbance, so persistence over more than one optimizer update is not modeled by the corruption itself.

The [test on real chunks](chronological.json) now gives **zero** change in earlier observations following a later edit, under shortening, on other lanes and after a reset when the preceding world changes. It exercises a positive change too. On 4,096 artificial constant-speed walks the standard deviations were within 0.3% of the intended ones. Correlation of horizontal noise along the travel direction was .487 within and −.002 across gain segments, against .5 and 0 expected. This is a new source identity. Older experimental runs used their original disturbances, and the paired performance tests use fixed measured paths at evaluation. Neither the earlier trajectories nor their receipts have been relabeled.

## Budget on the owner version

**Use 12 h 41 min for planning, reserving all 13 hours.** This rerun of the expensive stages changed histories and the disturbance generator, using another permutation of real mazes. It is a sensitivity test. The 32 warmed short updates averaged **1.681 s** and the 24 warmed long updates **7.545 s** including routine collection. Peak allocation on the two paths was 4.27 GiB. The 28 long updates including warm-up retained and reused 1,792 projections, and the amount allocated between long steps was constant at .7211 GiB.

Reusing the five thousand earlier update rates, all controller, monitor and save charges and the extra stationary scale estimate, the projected total is **45,633 s** for 25.6 million observations. This is 181 s more than the first optimized estimate. It leaves 19 min 27 s. Charging the slowest observed quarter of both expensive stages brings that to 12 h 53 min. A sustained 5% slowdown in training would instead take 13 h 17 min. The long-step limit at the other observed rates is 7.918 s. Monitor averages over many updates including those that teach the eye. This price measures training on an otherwise free card with a warm compiler cache. It excludes later stress tests, deployment corrections, the full independent scientific judge and AW1.

[Raw 64](final_price_short.json) · [Raw 256](final_price_long.json) · [Arithmetic](priced.json) · [Recheck](final_price.py) · [Interactive schedule](../20261228_camera_world/clock.html)

### Checks on the final identity

[Chronological replay](final_check.py) · [Full panel](final_direct.json) · [Restart](final_held.json) · [Agreement across panels](paired_drills.json) · [Recompute the ledger](evidence.py)

I repeated the end-to-end checks after changing the simulated sensor. At 16 and 20 updates the genuine full guard qualified the eye as v3 and v7. The first decision took 99.71 seconds and the second, including the incumbent, 153.85. Monitored G1 was .27903 and .25478. The learned mixture was 80% for updates 17–20. Visual moves were again very small, +0.0000000054 then −0.0000000185. Reward deltas were −0.000367 then +0.000288, both inside the guard's allowance. Do not infer a mature policy from a 32,768-frame rehearsal.

- The reduced-panel trajectory restored in another process and equaled the uninterrupted run, including all the controller state and logs. It exercised 256 verified projection reuses, none at the short length.
- The first enlarged-panel process completed the monitor and wrote its receipt but returned status 143 in the shell. The service reported 6.2 GB peak host memory within the cap. I could not identify the sender. The next process checked the checkpoint, restored at update 16 and completed the four long steps and next full panel with exit 0. A separate comparison with the uninterrupted trial verified identical parameters, learning history, eye weights, trace and all comparable state groups. The full and reduced trials necessarily differ in configuration and in the controller's settings and log lengths.
- The uncompressed two-update [start test](standard_start.json), [initialization boundary](boundary.json), both gate trials and the [time records](final_price_long.json) agree on the same owner identity. The first versions are kept for audit. None of these programs starts production, changes readiness or touches another run.

With the same isolated wrapper, `final_check.py held cut`, `held restore` and `held continuous` exercise the reduced panel. Use `direct cut` and `direct restore` for the two full panels. `entry.py canary` exercises the first two ordinary steps in a temporary directory. `final_price.py short` and `final_price.py long` exercise the two costs. Use separate new destinations for a fresh rehearsal. The CPU checks are `causal_checks.py`, `final_check.py verify held`, `final_check.py verify direct`, `paired_drills.py`, `final_price.py report`, and `evidence.py`. The last one needs only the committed measurements.

## Scoring the first actual checkpoint

[Checkpoint consumer](assess.py) · [Cold 24-walk example](assessed_first.json)

This consumer accepts a numbered camera checkpoint in this arm only, or the named cold fixture. It checks the version, exposure, model, optimizer-independent source identity and corpus manifest, includes the checkpoint’s file digest in the output path and checks the file again after the operation. It does not overwrite model state, publish a change, train on the evaluation data, or modify a checkpoint. The 96 calibration records are TRAIN walks 400–495. The calibration uses synthetic disturbances and the ordinary movement forecast. The signed response uses the same recorded movements, camera distances and optical derivative. Calibration does not require a true distance field. The scientific replays hold fixation draws fixed across conditions, including a deliberately wrong map. The trained head was loaded and exercised separately by the controller qualification. A fixed-tape read cannot measure that head's benefit.

After a reviewed run has actually produced checkpoint 01 and released the GPU, the individual calls from the repository root would be

```bash
K=artifacts/experiments/20261228_ap16_candidate
Q=artifacts/experiments/20261226_query_speed
P=.venv/bin/python
"$P" "$K/assess.py" verify 01
bash "$Q/run.sh" gpu maze ../20261228_ap16_candidate/assess.py fit 01
"$P" "$K/assess.py" signed 01
bash "$Q/run.sh" gpu maze ../20261228_ap16_candidate/assess.py replay 01 first
"$P" "$K/assess.py" report 01 first
```

The last two calls can use `second` to read the remaining 72. Run the calls separately to handle any error. This panel requires the corresponding maze-judge files and [prior eligibility table](../20261228_sensed_place/HOW.md). The owner training itself does not. The owner can apply the same protocol at other numbered checkpoints. Eye release and this scientific read are different decisions.

**The cold rehearsal does not already know where it is.** I tested all five calls with `fixture` on its 32,768-frame checkpoint. The 96-walk scale fit took 53.35 seconds and the signed fit ran separately on CPU. The first attempt at the latter received a termination signal before writing its result. A fresh process finished the complete fit. The checkpoint digest remained unchanged. On the 24 development walks only 15.5% of finite rays were within a factor of 1.25 of their actual distance. Under impaired movement the newest sample hit 7.37% counting steps and 6.60% with both corrections. The change was −0.77 percentage points [−1.88, +0.28]. Mean position error decreased from 1.770 to 1.639 m. The picture metric barely changed. A serving eye and an improving pose are insufficient evidence of successful recall.

This is a useful failing control. It is too early for an acceptance decision about capability. The larger 524,288-observation research fits were different learners with uniform looks. The first regular checkpoint would be at 2,560,000 observations. Read it against its own integration control, displaced appearances and other-maze evidence, including the costs on reliable movement. Before relying on a long trained result, also check the original first-touch, color, command and wall tests in the correct new sensory regime.
