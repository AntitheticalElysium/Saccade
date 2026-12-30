# Reproduction and scope

The experiment uses the existing environment, the pinned [AP1.7 code and data](../20261230_ap17/REPRODUCE.md), its 2,500-update control, and the repaired retinal sampler. Old weights are read at evaluation time only. This arm writes under its own ignored run directory. The original package is unchanged. Recovery checkpoints, compressed replays, frozen visual decoders, counterfactual feature packets and fitted eye weights stay on this workstation. Processed results are stored beside the code.

Run from the root of the same checkout. Use one graphics process at a time. The launcher checks for competing GPU work. The trainer stops at 2,500 updates and has no full-run option. The recorded commands below describe the study, not a request to start it over. Existing model hashes and available observation files are required for evaluation. Rerunning from a completed save cannot advance beyond the limit.

## Training history

Set `a=artifacts/experiments/20261230_objective` in the shell. Before the split fit, the following checks were made on training data only.

```sh
bash "$a/run.sh" gpu calibrate30.py scale
bash "$a/run.sh" gpu calibrate30.py 2500 250 1250
bash "$a/run.sh" cpu proof30.py
bash "$a/run.sh" gpu proof30.py
bash "$a/run.sh" gpu trial30.py split prefix
bash "$a/run.sh" gpu trial30.py split dry
bash "$a/run.sh" gpu trial30.py split resume
bash "$a/run.sh" cpu proof30.py split
```

The first dry rehearsal stopped before writing the recovery file when an unrelated Git maintenance job filled the volume. It never supplied any training state. The dry rehearsal was repeated with space available. Both full fits require the expected signature in a small approval record. The unit ran without automatic restart and with a host memory cap of 11 GiB. The original stream, teaching ledger, optimizer schedule, random states, frame counts, shadow-eye budget and parent data manifest are checked at the end. The control, in contrast to the new arms, had an interruption in its original pilot, with the replayed updates measured as exact. See the original protocol.

```sh
bash "$a/run.sh" gpu trial30.py split pilot
```

The [conditional comparator](BALANCE.md) requires its trigger in the paired split results. Its cold gradient scales were computed on the same 72 blocks and its recovery was verified separately.

```sh
bash "$a/run.sh" gpu balance30.py calibrate
bash "$a/run.sh" gpu balance30.py dry
bash "$a/run.sh" gpu balance30.py resume
bash "$a/run.sh" cpu proof30.py distance
bash "$a/run.sh" gpu balance30.py pilot
```

## Paired evaluation

Use `name=split` or `name=distance`. The same original AP1.7 judges are loaded with alternate weight and output paths. The replay scores the students in the physical units of the same independent reference. The appearance reader is a measurement instrument fitted for each model on identical monitor walks. It does not feed back to training. The base is the original AP1.7, even for the ordinary and hidden colour checks. The exposure and random-state assertions are made by the score program.

```sh
bash "$a/run.sh" gpu paired30.py "$name" replay
bash "$a/run.sh" gpu paired30.py "$name" picture
bash "$a/run.sh" cpu paired30.py "$name" score
bash "$a/run.sh" cpu comparison30.py "$name" original
bash "$a/run.sh" cpu profile30.py "$name"
bash "$a/run.sh" cpu units30.py "$name"
bash "$a/run.sh" cpu signed30.py original "$name"
bash "$a/run.sh" gpu paired30.py "$name" early
bash "$a/run.sh" cpu paired30.py "$name" early_score
```

The extra reference checks at an interval of four frames are descriptive. The primary interval is every eight frames. Each statistic weights the same eligible observations across arms. For confidence intervals, resample whole mazes with their multiplicity and their original observation counts in common. Use `comparison30.py distance split` and `profile30.py distance split` for the direct comparison between the new treatments.

## Independent eye test

The world stays fixed at the **original** pilot. The same original gaze scoring function runs before additional spatial calculations. Held-out outcomes, visual scores, pre-look logits, site identity and the measured-walk assignment are checked against the original saved tape. All training and test packets use separate walks. The scores of a posterior correction and a forecast use the same pre-look references. A TRAIN check reverses windows in each alternative batch. No teacher-selected crop enters the world.

```sh
bash "$a/run.sh" cpu eye_proof30.py
bash "$a/run.sh" cpu eye_check30.py
bash "$a/run.sh" gpu eye_capture30.py original unit
bash "$a/run.sh" gpu eye_capture30.py original dev
bash "$a/run.sh" cpu eye_grade30.py original
bash "$a/run.sh" gpu eye_capture30.py original train
bash "$a/run.sh" gpu eye_fit30.py original
bash "$a/run.sh" cpu eye_grade30.py original trained
bash "$a/run.sh" cpu eye_checks30.py original
```

Each of the three paired seeds starts with the same weights in the four conditions and the same sequence of mini-batches. The eye test has no autonomous rollout. This design cannot establish the performance of a released eye over a new sequence of fixations.

The additional screen-position and channel-weight check uses `bash "$a/run.sh" cpu eye_specific30.py original` on the same predictions. It does not refit the eye. The four input files for each seed in the ignored fit cache contain predictions at every test window. Each sample's stored `win` is the mapping from the candidate order to the retinal window id.
