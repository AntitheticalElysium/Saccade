# TSP and a shared neural display

TSP predicts a crop before the new glimpse arrives. Its foveal adapter reconstructs that crop after the observation. Both use a shared per-cell pixel head. The Pac-Man world test already applies the first path to all 81 cells and replaces the nine foveated cells with the second path. Each displayed tile is an independent decoder mean given its own percept plus shared conditioning. The December 4 isolated refit used full-frame TSP targets on 25 TRAIN games at widths 256, 512 and 1,024. Its 288 px player-position hit rose from 16% to 29% at width 1,024. The larger head with 216 px targets reached 31%, against 99% for downsampled real frames. A historical Craftax TSP-only refit with the faithful objective recovered all tested body-stat digits on real held-out tokens, so TSP has demonstrated useful pixel readout on that task.

[Native display](../20261204_ap1p_world_test/dream.py#L51) · [Width refit](../20261204_ap1p_world_test/RESULTS.md) · [Craftax TSP refit](../20261030_decoder_diagnosis/RESULTS.md).

## CPU checks on frozen real percepts

Train one generic architecture per domain, with separate weights, at 216 px for AP1-P v1 and native 63 px for P1.5 Craftax. The four probes read the same peripheral, foveal and lighting features at the same positions, use 1,000 matched updates, and use no game labels for training. The matched native TSP comparison on v1 also reads its usual predicted belief. There are 768 factual v1 frames from eight DEV games, 676 with a visible player. The Craftax panel is 1,536 frames from 16 DEV episodes of at least 96 steps. Pixel MSE is in [0, 1] intensity. The changed-pixel mask uses the current and preceding real frames and a fixed threshold of 32/255 in any channel. The follow-up's training weights use continuous absolute frame differences, without this evaluation threshold.

| Read | v1 MSE ×1,000 | v1 changed MSE ×1,000 | v1 player within 8 px | Craftax MSE ×1,000 | Craftax changed MSE ×1,000 |
|---|---:|---:|---:|---:|---:|
| Native TSP display | 2.49 | 85.13 | 109/676 (16.1%) | — | — |
| Tilewise MSE | 3.58 | 97.35 | 0/676 | 0.92 | 1.56 |
| Spatial MSE | 2.94 | 108.41 | 19/676 (2.8%) | 2.19 | 3.32 |
| Spatial MSE + finite differences | 7.20 | 148.92 | 0/676 | 4.42 | 4.73 |
| Spatial, motion-weighted MSE | 9.76 | 73.64 | 1/676 (0.15%) | 3.70 | 3.16 |
| True frame after resize | — | — | 670/676 (99.1%) | — | — |

Spatial MSE on v1 improves overall error by 17.8% against the matched pointwise fit, while increasing changed-pixel error by 11.4%. Motion weighting cuts changed-pixel error by 32.1% against spatial MSE, while the stricter player-position metric drops from 19 hits to one and total pixel error rises. Against native TSP, spatial MSE loses 13.3 percentage points on the player metric, with a game-cluster bootstrap interval of [−16.7, −10.5] points. Craftax's pointwise arm has the lowest error at this budget. Fit times on two CPU threads ranged from 17 to 27 seconds per v1 arm and from four to six seconds per Craftax arm, excluding data preparation. The diagnostic trains no world weights and saves only metrics.

The named roles use a common input grid, but the comparison uses one seed, a smaller decoder and shorter fit than the historical TSP refit, separately fitted weights, independent frames and no autoregressive prediction. The motion-weighted loss was added after the first spatial MSE result. The color-based player judge measures a visibly rendered player under one established threshold. These readings rule out this shortcut for the demo. They leave temporal decoding, stronger spatial fusion, and reconstruction-trained representations open.

[Plan](PLAN.md) · [CPU implementation](compare.py) · [Initial results](compare.json) · [Motion-weighted results](motion.json).

## Design consequence

Use the validated state-reading route for the near-term demo and keep a learned full-frame decoder as the portable rendering path. TSP is a baseline and the before-glimpse forecasting path. Reconstruction trained for human display can use the committed whole percept, including the foveal positions, and can use causal history if it improves readability on matched frames. A display loss has no reason to change the eye's visual credit while this route is being qualified. Reusing learned display weights across separately trained observation encoders is a separate experiment from reusing the architecture.

Dreamer 4 is a precedent for a separate pixel decoder and a video reconstruction objective, with a causal tokenizer, learned patch-decoding queries, and MSE plus 0.2 LPIPS. Its dynamics predicts the frozen tokenizer's continuous latents with four shortcut evaluations per frame, then the decoder produces RGB. The tokenizer was fitted with mask augmentation before dynamics training. For Saccade's existing checkpoints, start with a frozen-percept feed-forward decoder. A later temporal test can do history mixing at the token grid and high-resolution rendering spatially, as in the video-autoencoder factorization in H3AE. Judge the generated pixels and sparse state fidelity separately, including player, ghosts, HUD, and Craftax mobs and night visibility. Qualify causal controls and interactive latency before deploying a generic renderer.

[Dreamer 4, §3](https://arxiv.org/html/2509.24527v1#S3) · [Dreamer 4 interactive demonstrations](https://danijar.com/project/dreamer4/) · [H3AE, §3.1](https://arxiv.org/html/2504.10567v2#S3.SS1).
