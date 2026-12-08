# Rehearse the frozen-v3 eye fit

Start with the same shared eye and fit its weights to the selected v3 checkpoint. The head sees the pre-look eight-block physical features pooled at each possible crop. Reward and future-glimpse likelihoods supply its tags on real acquired frames. No character, object, or HUD region is supplied to the head. The visual target is sampled independently of the candidate look. The estimator handles v3's committed noisy record, while belief assimilates the raw record. Freeze the v3 model and use a fresh output directory.

```bash
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export SACCADE_PACMAN_EYE_OUT=artifacts/experiments/20261206_pacman_eye_cpu/run/v3
V3_EYE_CHECKPOINT=/path/to/verified/v3/checkpoint.pt
module=artifacts.experiments.20261206_pacman_eye_cpu
.venv/bin/python -m "$module.check" --checkpoint "$V3_EYE_CHECKPOINT"
.venv/bin/python -m "$module.measure" train --count 176 --checkpoint "$V3_EYE_CHECKPOINT"
.venv/bin/python -m "$module.measure" train --count 336 --skip 176 --name train_extra --checkpoint "$V3_EYE_CHECKPOINT"
.venv/bin/python -m "$module.measure" cal --count 44 --visual 16 --checkpoint "$V3_EYE_CHECKPOINT"
.venv/bin/python -m "$module.measure" dev --count 64 --visual 49 --checkpoint "$V3_EYE_CHECKPOINT"
.venv/bin/python -m "$module.fit_and_read"
.venv/bin/python -m artifacts.experiments.20261206_eye_schedule_hud.rates --checkpoint "$V3_EYE_CHECKPOINT"
.venv/bin/python -m "$module.plot" --world-label 'Pac-Man v3'
```

The commands test one frozen v3 candidate in the same audit roles, with episode-disjoint eye training, selection and evaluation. They exclude the v3 steering panel from eye selection and evaluation. Steering and event gates need their independent frozen-reader rollouts at actual play time. The native v2 diagnostic has a separate directory. A `world_sha256` guard binds each head to its own world snapshot. Stable reward and visual normalization are fitted on TRAIN only. CPU output stays separate from the current v3 trainer.

## Before changing v3's gaze or world weights

- Compare the frozen head against uniform gaze, a fixed CAL window and matching marginal look frequencies. Score reward, future visual likelihood and continuation separately on common histories and on histories acquired by each policy. The own-history check uses the same action tape and starts with 12 acquired looks before each scored anchor. Extend the check across longer histories for a deployment choice.
- Evaluate the matched-turn gate and ordinary model events with the candidate eye, using the same commands and noise as uniform gaze. The pilot's light CPU dream check only verifies integration and small-sample behavior. Timing from that probe does not transfer to the GPU renderer.
- Fit the frozen bootstrap with its full teacher budget. The 20% setting is the first release rung of joint AP1, where the world also learns from the selected crops. A frozen policy can be qualified directly at its intended mixture. The fixed-rate grid tests acquired histories, and does not itself train or ramp the head.
- If the frozen candidate clears the prediction and control checks, a world continuation can compare learned and uniform acquisition from the same checkpoint. Use the guarded AP1 ramp if using that continuation to test joint learning. The trainer requires a checkpoint-time held-out evaluator callback to promote the candidate.
- If predictive gains disappear on the eye's own histories, test fresh labels on those histories with retained archive replay and a matched uniform-roll-in update. Keep the original head available as a comparator. Track continuation as a domain-independent guard.
