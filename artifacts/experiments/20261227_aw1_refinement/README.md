# A motor that can revise its decision

**Completed sample** — use only `main4`. The user stopped the repeat. The two-initialization and supplementary instructions below describe the original protocol. No pooled results are used. [Actual coverage](REPLICATION.md#final-compute-boundary-27-december)

This study belongs in AW1. The only permitted trained parent is the independent [motor-free world](../20261227_ap1_shared/README.md), after the full 25.6M observations and all ten readings. AP1 remains usable on its own. None of the code in this directory is imported by that run.

Read [the comparison and budget](PLAN.md), [what is being measured](MEASURE.md) and [results](RESULTS.md) together. See the [older eye interventions](../20261226_motor_and_eye/RESULTS.md) for the earlier causal observations that motivated the comparison.

## Decisions and controls

Four independently optimized actors see exactly the same stream of evidence. The policy with a second fresh activation bank and the policy carrying its state through the same stack have comparable depth. Splitting the stack and waiting for the crop have a smaller matched depth. All four preserve one learned set of eight starting vectors and a shared memory key for the competing questions within that actor.

[Simulation](classic.py) → [preparation, look and real decision](play.py) → [paired scores](live_scores.py). The controller sees the image, displacement, earlier command, observed reward and end flag. In each simulated life, the pre-look computation uses masked placeholders. Only real glimpses enter any stored row or persistent attention state. Incoming action, outgoing action and sensed displacement occupy different fields. The trained GPU check excluded the nine-slot shortcut. Use a full final pass with the real patch and keep the trained attention layout. [Precision checks](REPLICATION.md#precision-and-live-sizing) The simulator truncates the score at the first death.

[Labels](lessons.py) remain outside the world chunk. [Matched update](stage.py) and [controller gradients](policy.py) carry the world's own optimizer and evidence forward, with no expert gradient into its predictive machinery. The learned eye and its ordinary labels keep advancing. [Held-out imitation](panel.py) uses common, uniform training-independent gaze tapes for comparisons. [Scores](decisions.py) include the additional distribution-based reference. The [eye intervention](assay.py) tests giving the provisional state to the eye on *this* learner using a separate [readout](look_rank.py). The readout learns on TRAIN games and stays separate from the released predictive eye.

## Reproduce

Use the original local environments, `artifacts/craftax_support_v2`, persistent worlds, sensor labels and the 25 December instructor history files. The [shared package](../20261227_ap1_shared/build.py) and [operator study](../20261226_query_speed/README.md) fix the exact source and hardware path. Run these checks from the repository root on independent CPU workers with memory limits. Replace 1 with another released evaluation checkpoint if needed. The parent recovery check takes the age of the **current complete** atomic recovery and verifies that its weights match the evaluation file at that age. It never opens its logs for writing.

```bash
A=artifacts/experiments/20261227_aw1_refinement
F=artifacts/experiments/20261226_query_speed
P=.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=''
"$P" "$A/lessons.py"
"$P" "$A/decisions.py"
"$P" "$A/panel.py" audit
"$P" "$A/assay.py" count
"$P" "$A/look_rank.py"
"$P" "$A/dry.py" 1
"$P" "$A/check_assay.py" 1
"$P" "$A/check_play.py" 1
"$P" "$A/classic.py" verify 16
"$P" "$A/recover.py" 10
```

The pilot uses the guarded GPU wrapper one process at a time. Substitute the **actual** name, size, microbatch count, number of held-out maps and numbers of selector training and test episodes from the results. Do not invoke the reference commands while another run occupies the accelerator. The restore test checks exact state before continuing. There is a separate command to check it without continuing.

```bash
W=../20261227_aw1_refinement
bash "$F/run.sh" gpu craftax "$W/stage.py" "$NAME" --budget "$N" --micro "$MICRO" --stop 4
bash "$F/run.sh" gpu craftax "$W/stage.py" "$NAME" --budget "$N" --micro "$MICRO" --verify-only
bash "$F/run.sh" gpu craftax "$W/stage.py" "$NAME" --budget "$N" --micro "$MICRO"
bash "$F/run.sh" gpu craftax "$W/panel.py" "$NAME" "$MAPS" 8
"$P" "$A/decisions.py" "$NAME" "$MAPS" 8
bash "$F/run.sh" gpu craftax "$W/assay.py" "$NAME" "$TRAIN" "$TEST"
"$P" "$A/look_rank.py" "$NAME" "$TRAIN" "$TEST"
bash "$F/run.sh" gpu craftax "$W/classic.py" "$NAME" matched 1 16
bash "$F/run.sh" gpu craftax "$W/classic.py" "$NAME" feedback 1 16 "selectors_${TRAIN}_${TEST}"
"$P" "$A/live_scores.py" "$NAME" 1 16 matched
"$P" "$A/live_scores.py" "$NAME" 1 16 feedback
```

## Storage

Each study writes only into its own subdirectory. Before training the actors, available space on the project disk rose to 98 GiB. I moved the planned recovery location from temporary storage to `run/recovery/NAME/`. It holds the full world and actor recovery point, its private gaze trace and log and the training chronology. Preserve those files together. The completed evaluation export at `run/NAME/actors.pt` contains the motors, their matched world and eye and identifying hashes. It omits optimizer state. The simulator's compilation cache alone still uses temporary storage. The child never opens its parent for update.

Read [the replication protocol](REPLICATION.md) for the expanded controls. Use the same `--expanded` flag and the same `--init` value (1226 or 3319) on restore as on first launch. In this mode the runner computes all eight policies and the reported primary order is still packed, carry, split, late. `dry.py 2 --expanded` verifies the supplemental gradient paths and exact absence of current-glimpse influence for the trained pre-only policy in the CPU fixture. `classic.py verify 16 16` creates the recorded simulation check and 256 action-random reference games. Use `pooled.py time NAME[,NAME]`, `pooled.py decide NAME,NAME 144 8`, `pooled.py gaze NAME,NAME 512 256` and `pooled.py live NAME,NAME 256 matched` (or `feedback`) for repeated fits with the corresponding complete counts. [Timing](timing.py) reports the controller's own forward/backward separately.

The [handoff control](HANDOFF.md) requires the completed 144-map panel for each fit. Use the GPU guard and `handoff.py NAME 144 8 48` on the same trained policies. On the CPU, use `handoff.py test` for the numerical fixtures and `routes.py NAME 144 48` for paired scores. A comma-separated list of the original names in `routes.py` pools over the matched initializations.

For the [two sensory paths](EVIDENCE.md) check the numerical controls with `evidence.py test` on CPU. After completing the original crop assay use the guarded GPU with `evidence.py NAME 256`, then `acuity.py NAME 256` and optionally `acuity.py NAME,REPLICA 256` on CPU. Use the actual held-out episode count if smaller. `address_change` measures the probability that independent draws of location yield different preferred commands on the same observation with sharp crops.

[Correct versus exchanged proposals](COUPLING.md) keeps the fitted intention selector fixed. After both primary live conditions, run the guarded GPU with `exchange.py live NAME BATCHES 16 selectors_512_256` and then `exchange.py score NAME BATCHES 16` on CPU. Substitute the actual selector and supply the two comma-separated names for pooled scoring. Run `exchange.py test` for a dry check of the matched exchange as different games terminate.

Use [teacher_play.py](teacher_play.py) on CPU for the symbolic reference, first without arguments and then with the chosen number of live games. For the [post-training tests](DRIFT.md), use `drift.py forecast NAME` under a CPU limit and `drift.py visual NAME`, `drift.py monitor NAME` under the GPU guard. `drift.py forecast fixture` runs the causal reference check. The [direct memory interventions](PLAY_MEMORY.md) use `deny.py test` on a CPU and `deny.py NAME BATCHES` on the GPU, after matched live evaluation. Use `play_breakdown.py NAME BATCHES` for scores or `play_breakdown.py NAME BATCHES short` for the fully observed policies alone.

Keep the native packed mask and the full pass for deployment. Check all eight trained controllers in `live_check.py NAME` first. In addition to the GPU commands above, run `stage.py NAME --verify-only` with the actual seed and sizing arguments after the last update, then `verify_export.py NAME` on CPU. Historical comparison uses [the frozen panel](HISTORY.md), `archive_control.py restore` on CPU, `archive_control.py live NAME` on GPU, then `archive_control.py audit NAME` and `archive_control.py aggregate NAME[,REPLICA]` on CPU. For [all four supplemental layouts](extra_play.py) call `extra_play.py real NAME BATCHES` on GPU and `extra_play.py score NAME[,REPLICA] BATCHES` on CPU. The simultaneous within-metric bands use `comparisons.py NAME[,REPLICA] decide 144` and `comparisons.py NAME[,REPLICA] play 256`.

The recorded study sizes were 1,250 updates at 64 observations for 16 streams, four microbatches, flags `--expanded --micro 4 --budget 1250` with tag `main4 --init 1226` or `replica --init 3319`, eight test windows on 144 maps, 512/256 episodes for the look assay, and 16 live batches of 16 worlds. The 16-game preflight batch is included. The extra measurements are evaluation, and no real-play reward is a training target.

After all live files, `audit_play.py NAME` independently replays each actual command in the non-rendering CPU evaluator. `replication.py main4,replica` checks all training tape identities and computes the policy divergence between fits. `figure.py 256 144 256` combines the paired reports. The empirical numbers for the eye message in the first real deployment use its first readout seed, also measured on recorded games in [targeting](main4_targeting.json).
