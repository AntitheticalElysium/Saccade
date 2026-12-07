# AP1-P4 soft-CAER transfer

The first block continues v4's ckpt_10 for 500 world updates of 64 steps and 16 streams. V4's corpus, clean Mamba record, capped denoiser record, and ordinary monitor stay in use. There is no READY support mix. The world runs at the v2 CAER pilot's 5e-5 rate (1.5e-5 for the encoder) from the first update.

## World and eye state

The source weights, optimizer, episode cursors, RNGs, carry, belief cache and both records transfer directly. The eye is initialized from the separately fitted frozen-v4 artifact. Its 608 labelled sites, normalization, learned weights and optimizer are inherited. The new run starts with an empty gaze trace, rung zero and served version zero.

Uniform acquisition is mandatory for the first block. The eye keeps learning from fresh TRAIN sites every 4,096 observations using the canonical four-look credit and anchored replay. The shadow rollout must reproduce the stream's exact recorded uniform fixations. The checkpoint evaluator measures the final candidate and records the existing credit scores. It has no authority to publish during this block.

The existing release rule requires the visual lower bound to exceed zero and the changed-reward lower bound to be at least zero. The frozen-v4 candidate passed visual credit and missed the changed-reward rule. For a later promotion, consider non-inferiority to uniform under a predeclared practical margin, with ordinary reward, continuation and actual gameplay guards. A 20% learned mixture should first be compared against uniform on separate acquired histories. No margin or future promotion is selected from this block's validation scores.

## State and checkpoint schedule

The source is at update 7813 and 12,802,048 frames. This transfer saves at relative updates 250 and 500, absolute updates 8063 and 8313. The generic trainer's checkpoint numbers are 51 and 52. The final expected frame is 13,314,048. The older checkpoint numbers receive placeholder log records before the start checkpoint becomes visible, so a restart does not try to load absent parent checkpoints from this directory. Source checkpoint and eye digests are part of the recipe identity.

Run with the same out directory to resume. If an interruption predates the first intermediate save, the run replays from the staged source state and truncates the partial gaze logs to the durable checkpoint. A finished checkpoint is a no-op on a subsequent launch with the same recipe.

## Soft CAER

The v2 soft arm remains the experiment's precedent. Its matched continuation increased turn-versus-straight separation by +0.099 and put both commands right on 42/96 starts against 33/96 for its control. The port compares the conditional and action-null predictions at half signal with shared noise, normalizes the periphery cell weights per stream, applies the 0.1 floor and uses 10% stream-level action dropout. The same weights are used in both the flow and bootstrap terms. Credit labels and the monitor continue to read the v4 capped record.

## Judging and launch

Use the paired sealed v4 DEV steering panel and the held-key, late-ghost, READY and terminal guards. The selected checkpoint requires its own display reader fit for final demo comparisons. A green outline can render its actual uniform gaze without changing acquisition.

```bash
systemd-run --user --unit=saccade-ap1p4-ft --same-dir -p MemoryMax=22G -p Restart=on-failure -p RestartSec=120 \
  -p StartLimitBurst=5 -p StartLimitIntervalSec=12h bash artifacts/experiments/20261207_ap1p4_finetune/run.sh
```

[Review and frozen-eye preflight](../20261207_ap1p4_review/REVIEW.md).

## Full 5,000-update continuation

The 500-update run described above is the shadow block of the full fine-tune. The completion unit hands off from its sealed checkpoint 52 at update 8313 and preserves the optimizer, world and eye weights, data and RNG cursors, both records and belief state. It then runs another 4,500 updates at the same rate and chunk size in `run/full`, with no READY support mix. The final checkpoint is 35 in the full run's separate checkpoint grid, at absolute update 12813 and frame 17,922,048. The handoff waits for the shadow checkpoint and its monitor before using the GPU.

At the handoff and each 500-update checkpoint thereafter, qualification tests the next rung (20%, 40%, 60%, 80%) against uniform. The forecast guard uses separate acquired histories with matched engine frames, commands and random draws. It protects ordinary reward, changed reward, continuation and terminal forecasts separately. The paired, episode-clustered 95% lower bounds may allow up to a 1% geometric likelihood loss on those outcomes. The common-history visual bound may allow up to 0.0002 nats of loss per RGB scalar and its changed-reward bound uses the same outcome margin. These are practical non-inferiority tolerances set before reading the 500-update result. The renderer and held-key gameplay guards remain separate. Qualification can keep the eye in shadow while the full 5,000-update world budget continues. A passing candidate advances only one rung.
