# Reproducing the three comparisons

These scripts use the read-only AP1 world 1 update 15,625 and Craftax Classic support-v2 in this checkout. The checkpoint path is in [net.py](net.py). Large world and optimizer states, raw sequences and feature caches are local in the ignored run directory. Keep them local. The compact JSON scores and episode-level paired totals are versioned. The policy is experimental. No training command installs it in Saccade.

## What was shared

* The three full motor streams get identical training observations. The 625-update common pass uses the AP1 optimizer, original data state, 16 streams, eight prefix observations, 256 steps, one stream per gradient accumulation slice, v3521 at 80/20, ordinary AP1 losses and continuing shadow teaching. No releases. We keep world 1's memory and motion throughout to test the motor on the existing AP1. No movement-head training, experimental place reader, alternate corpus, CAER, simulator return target or policy gradient.
* The motor reads the denoiser's actual detached keys and values at eight depths, with spatial/temporal access including prior glimpses. Its own eight blocks are width 256 with four heads. The provisional pass reads the prior belief and physical observations. The post pass reads the corrected belief plus physical and newly observed fine tokens. The residual stream uses the same block weights before and after inspection, adds a zero-initialized linear projection of the latter to the former and predicts eight actions. The final decision loss trains both branches. The policy cannot alter the backbone directly. The extra queries cost compute even though the number of weights is close.
* The active arms start at fresh training boundaries with a matching seed, continuing world weights and moments. A2 starts at AP1, the factorial at AP1 plus the 625-update continuation. Within each comparison the teaching indices and masks align. Across the two experiments the scene stream is identical, and the draw of teaching sites varies because the seed depends on the global update. Each active arm uses its own fixations during training and evaluation. Acquisition in training uses 20% uniform exploration. At use it samples the learned distribution alone after the initial uniform look. It is not an argmax policy.
* AP1 retains a private world history. Physical evidence enters the gaze scorer before the current sharp crop. In the A2 comparison all three heads consume the physical pass with history and place. In the factorial, each uses the original v3521 feature interface. The intent feature comes from the provisional motor stream with full past context. The 00 and 01 controls give this input a constant learned transformation of a fixed vector. The prospective motor cannot see the command. C2 uses the demonstrated first action only as a label, excluding injected actions. [Actual signal](coach.py), [aggregation](agent.py), [treatment lock](TREATMENTS.md), [correction](RAMP.md).
* Teaching uses a half-uniform, half-stratified site choice with the existing AP1 function. The predictive targets are next reward plus continuation log score and fine-pixel log score for a common random next probe. The motor label is relative demonstrated-action log probability over the eight sharp windows. Scales are trained without DEV data. These interventions consider a single look. They do not estimate delayed action value.
* Labels for interpretation and game prerequisites are loaded after training. [Annotation audit](annotation.json) includes the 397 reserved monitor games in the corpus count. The common fit uses the 7,672 actual TRAIN games. Masks exclude the current injected command per horizon, even across different injected actions. Episode and chunk boundaries stop targets. DEV is reused research data. FINAL stays untouched.

## Commands

Use a fresh scratch copy with this checkout's local checkpoints, training store and previous experiments' inputs. The older caches are the 12-17 active recollection teacher, current9217 to current9219 in 12-20 eye decision, the 12-16 AW1 readouts and the 12-17 memory-in-action panel. Allow space for transient physical features. Use moderate thread limits and a single GPU. The training scripts protect their own recovery state. Do not mix outputs of different source revisions in the same run directory.

```bash
export PYTHONPATH=. MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=artifacts/experiments/20261220_aw1_campaign
mkdir -p "$D/run"
trial() { .venv/bin/python -u -B "$D/$1.py" "${@:2}"; }
trial inherited labels
trial capture
trial frozen
trial frozen_grade
trial frozen_check
trial rehearsal
trial rehearsal_grade
trial rehearsal --initialize
trial checks causal
trial checks smoke256 256 16 start
trial checks smoke256 256 16 resume
trial continue_world motors 625 256 16 >"$D/run/motors.log" 2>&1
# recover.py only reproduces the historical, deliberately discarded bf16 restart bug.
sed '/^run_step check_precision recover$/d' "$D/preflight.sh" | bash
bash "$D/campaign.sh"
bash "$D/extras.sh"
trial attention
trial mechanic --extended
trial verify
```

The original training-curve measurements at 225, 400 and 625 used the current snapshot at each milestone. They are not prerequisites for the paired scores. The independent temperature calibration uses the archived 32 monitor games at step 625. See [the supplementary plan](TRANSFER.md) for the distinction between the gaze temperature and the policy's sampling temperature.

## Reading the outputs

[analysis.py](analysis.py) gives each game one bootstrap weight, preserving all its sites and all paired treatments. 10,000 replicates, 95% intervals except 97.5% for visual and joint log-score contrasts. Predicted-action scores use masked targets. Actual play samples one current action each real step until death or 256 commands, with shared command-sampling and transition random tapes. The first 320 and following 320 keys are disjoint. They share the trained parameters and use the same blockwise random schedules. The historical controller has a different training procedure and simulator noise.

Names 00, 10, 01, 11 encode B3 and C2 in that order. 'ramp' uses the true zero start and 'cross' the original first-step temperature discrepancy. 'warm_00' is the exploratory gaze-temperature control. Within the same model, 'swap' replaces the proposed intention, 'off' removes the action term and restores the original scale and 'held' removes the action term at unchanged scale. In the full-choice files, 'expected' subtracts a uniform sharp choice and 'best' uses hindsight. The acuity files are authoritative for sharp minus blurred. The earlier single-window blur used a different batch shape and is retained solely to audit the correction.

'visual' is a higher-is-better per-RGB score on the random probe following an ordinary sampled decision. 'outcome' uses every valid logged transition. Changed rewards exclude terminal transitions. 'death' is log continuation likelihood on actual terminations, not a death count. Fixed arm differences across histories do not identify a single 3×3 crop's effect. The one-look interventions are within a fixed history. Their episode-level intervals quantify variation across games conditional on the fitted weights, not across training seeds.

Also run the motor pooling, the policy swaps on the same fitted worlds and the second-set prediction check in that order. For CPU summaries on this study the original noisy reader logits need double-precision softmax. The first draft of the 96-game analysis treated these logits as probabilities. The correction in inherited.py reproduces the historical first-action negative log likelihood exactly for both reference readers. It does not change new-policy, real-game, frozen-goal or training outputs.

```bash
trial pool
trial inherited grade
trial events
trial figures
bash "$D/switch.sh"
bash "$D/confirm.sh"
trial preference
trial verify --end
```

The primary 320-game evaluation of each motor uses the same maps as the old sight and goal policy. It remains a historical comparison. The additional 96-game benchmark replays the earlier S1 gaze coordinates and CPU context-noise draws with the newly fitted motors on the continued model. It checks every included episode, command, mask and crop against the saved panels. Its older readers are three-fit mean scores, distinct from the sight and goal ensemble. The replayed physical features can differ because the world has continued learning.
