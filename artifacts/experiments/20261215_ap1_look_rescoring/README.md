# AP1 world 1: held-out G1 under the served eye's looks

The question, the arms and how to read them are in `rescore.py`'s docstring.

## Why this arm exists

At checkpoint 3 (30%), AP1's held-out G1 rose from 0.00201 to 0.00213. P1.5 fell from 0.00289 to 0.00233 over the
same frames. Training G1 kept falling (0.00167 to 0.00155).

The training trace (`predictive_gaze.bin`) splits at checkpoint 2:
- **Up to checkpoint 2 (uniform looks):** 5.61 bits of entropy, the maximum. The player window takes 2.1%.
- **Checkpoints 2 to 3 (served mixture):** 5.13 bits. The player window takes 18.2%, and HUD windows 0.4-1.1% each.

Checkpoints 2 and 3 carry the same published head (version 1021) and the same normalisation. The policy did not
change between them; only the world did.

## Running it (GPU free only)

```
.venv/bin/python artifacts/experiments/20261215_ap1_look_rescoring/rescore.py --windows 16 \
    artifacts/saccade_ap1/p1_world1/ckpt_02.pt          # smoke, about 2 min, no parity
.venv/bin/python artifacts/experiments/20261215_ap1_look_rescoring/rescore.py \
    artifacts/saccade_ap1/p1_world1/ckpt_0{2,3,4}.pt
```

The last checkpoint's tape is the shared one. If checkpoint 4's release passes, it serves a new eye. In that case,
score 2 and 3 together, so the shared tape is version 1021's, then score 4 on its own.

## Pausing AP1 for it

Verified against `saccade/train.py`, `predictive_eye.py` and `eval/after_p1.py`:

1. Wait for the checkpoint's monitor row in `log.jsonl`. By then, `ckpt_NN.pt` and `latest.pt` are written. They also
   record the gaze log's and trace's sizes.
2. Detach the S1 hook:
   ```
   rm $XDG_RUNTIME_DIR/systemd/user/saccade-ap1-world1.service.d/50-s1.conf
   systemctl --user daemon-reload
   ```
   Otherwise, the stop starts S1. S1 would refuse, since the exit was not clean, but that leaves a failed unit behind.
3. Stop the run: `systemctl --user stop saccade-ap1-world1`. A stop is not a failure, so `Restart=on-failure` does not
   fire.
4. Run the rescoring.
5. Restart with `bash artifacts/experiments/20261215_ap1_launch/launch.sh 1`. The trainer resumes from `latest.pt`
   after validating the recipe, seed and source/input hashes; these are file contents, so the history rewrite does
   not matter. It also truncates `predictive_gaze.{jsonl,bin}` to the checkpoint's sizes.
6. Rebind S1 to the new invocation with `.venv/bin/python -m artifacts.experiments.20261215_ap1_launch.install_s1_hook 1`.
   This step is required: the old binding names the stopped invocation, so S1 would refuse at the end.

What a pause leaves behind:
- `log.jsonl` keeps the stopped segment's training rows past the checkpoint, so those updates appear twice. Monitor
  rows stay unique, and those are all that S1's checkpoint selection reads.
- The resumed run differs from an uninterrupted one only by the SDPA backward nondeterminism, which is already
  present in the run.
