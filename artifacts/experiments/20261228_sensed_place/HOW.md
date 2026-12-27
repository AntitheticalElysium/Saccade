# Reproducing the camera study

[Decisions and results](RESULTS.md) · [Replay audit](REPLAY.md) · [Plans](PLAN.md)

All computations are within this experiment, except reading the unmodified public experiment sources, camera recordings and cached evaluations. They use the repository Python environment. No AP1.6 parent was trained here. Use a working copy in a separate folder at the same level for a fresh reproduction. Some scripts skip completed scenes and stop if a fit already exists. The main optical measurements, replay tables and diagram are tracked. Large local inputs and per-frame arrays stay under the experiment's ignored `run/` folder.

## Inputs and splits

- `artifacts/maze_v2` as converted in `20261222_maze_3d`. TRAIN shards 10–13, MONITOR 0, DEV 2–5. No FINAL or held-out teacher recommendations. The optics run starts from scratch.
- `~/.cache/saccade_runs/20261223_maze_judge/panel/dev.npz` for genuinely returning surfaces, actual contacts and action interventions. The candidate inventory includes previously observed centers within 25 cm of a query's true surface, at least 65 steps earlier, and whose ideal projection is inside the intended cell. Eligibility is solely for scoring.
- `20261227_ap16_mazes/arm/maze` is the proposed staged world with three layers of access. Its source digests are checked by its own `base.py`. The belief recurrence follows `20261223_writer_review/cpu.py` with the same numerical correction as the staged tests. [CPU implementation](reference.py)
- Transfer of an *already fitted* location reader needs the `20261228_motion_teaches_sight` data in the sibling's normal cache and the older maze pilot checkpoint at `artifacts/saccade_asking_maze/p1_world1/ckpt_04.pt`. These are never used in the unprivileged optical fit. The two versions of the study used a different initial trust and different access patterns. [First reference](study_math.py) · [Second reference](block_math.py). The source SHA256 values in the transfer reports identify the original scripts rather than claiming the later copy on disk is identical.
- Both checksums and the role of each saved result matter. In particular `walk-pilot-exact-own-old-poor.npz` changed between an earlier measurement and the latest reading. `gauge.py` records the digest it actually used. `external.py` records a digest per path and reads the historical map available at each block boundary for the replay variants.

## Local replay commands

These document the runs. They are not a launch or a queue.

```bash
D=artifacts/experiments/20261228_sensed_place
P=.venv/bin/python
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$P" "$D/data_view.py" fit monitor dev
"$P" "$D/fit.py" video
"$P" "$D/fit.py" instrument
"$P" "$D/fit.py" noisy
"$P" "$D/fit.py" action
"$P" "$D/fit.py" both
"$P" "$D/joint_view.py" residual
"$P" "$D/joint_view.py" masked
```

The chord study was `chords.py MODE SIGNAL`, crossing the three modes `video`, `both` and `noisy` with signals `photo` and `range`. Each main fit has the suffix `_2401_2400`, referring to the seed and the update count. Run the following per relevant label set. Include the action model among the scores before evaluating a combined prior.

```bash
"$P" "$D/grade.py" dev action_2401_2400 video_2401_2400 instrument_2401_2400 noisy_2401_2400 both_2401_2400
"$P" "$D/grade.py" dev residual_2401_2400 masked_2401_2400
"$P" "$D/grade.py" dev video_photo_2401_2400 video_range_2401_2400 both_photo_2401_2400 both_range_2401_2400 noisy_photo_2401_2400 noisy_range_2401_2400
"$P" "$D/addresses.py" index
"$P" "$D/controls.py" benchmark action_2401_2400 video_2401_2400 instrument_2401_2400 noisy_2401_2400 both_2401_2400 residual_2401_2400 masked_2401_2400
"$P" "$D/controls.py" video_photo_2401_2400 video_range_2401_2400 both_photo_2401_2400 both_range_2401_2400 noisy_photo_2401_2400 noisy_range_2401_2400
"$P" "$D/calibrate.py" video_2401_2400 action_2401_2400 both_2401_2400 masked_2401_2400 residual_2401_2400
"$P" "$D/align.py" video
"$P" "$D/align.py" video wrong
"$P" "$D/align.py" noisy
"$P" "$D/align.py" residual
"$P" "$D/causal.py"
```

For the small learned reader, `teach.py prep` creates fixed RGB summaries and the two observation-derived estimates on the required splits. `teach.py range`, `teach.py inferred` and `teach.py command` perform the three matched fits. The arguments of `walk_self.py` are `model:evidence:age` with a final `report`. The full table has frozen input names. Replace hyphens between model, evidence and age with colons. Evidence may itself contain a hyphen. The command fit does not access the instrument, active teacher agent, exact range, or simulator frame. Several conditions use the tracking error of the pose as diagnostic only. The injected-noise reference is always that arm's less-degraded trajectory.

```bash
"$P" "$D/walk_self.py" inferred:inferred:400 range:range:400 command:command:400
"$P" "$D/walk_self.py" inferred:inferred:1600 inferred:range:1600 inferred:inferred-clean:1600 inferred:inferred-recent:1600 inferred:inferred-wrong:1600
"$P" "$D/walk_self.py" range:range:1600 range:inferred:1600 range:range-clean:1600
"$P" "$D/walk_self.py" command:command:1600 command:command-recent:1600 command:command-wrong:1600 report
"$P" "$D/evidence.py"
"$P" "$D/picture.py"
```

For transfers, the study's preserved weights at 1,000, 3,000 and 4,000 updates were used. The final `pilot-exact.pt` contains both earlier ages. A copy of its 1,000-update snapshot can be used as `run/teacher.pt`, its endpoint as `run/full-teacher.pt`, and `both-exact.pt` as `run/block.pt`. Reproduce the first transfer with `transfer.py LABEL:AGE` for each label of `xfer_score.WAYS`, then `xfer_score.py AGE`. Use `latest.py LABEL` for each of the later `latest.MODES` and then `latest.py report`. The optional `verify_transfer.py` requires the two earlier source snapshots in `run/` and verifies the tabled reference functions against those sources. The retained reference modules matched all three rounds and final recurrent state exactly in both checks.

The replay audit uses `external.py` with the tags from the source filenames, without the leading `walk-` or the trailing `.npz`. Use one invocation for the original 20 maps and another for the later 24, as recorded in [external.json](external.json) and [fresh.json](fresh.json). The latter is a separate small/large DEV panel. All uncertainty intervals are conditional on the tested fits. These are tests with a fixed number of examples in one generated environment family.
