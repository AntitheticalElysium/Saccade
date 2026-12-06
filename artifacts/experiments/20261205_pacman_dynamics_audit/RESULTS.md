# Pac-Man v2 steering and the rollout gap

## What the recordings teach

For each usable play transition, the baseline predicts the next movement category from the current tile and the last movement, computed using frames available at that time. Add the current or previous key and measure held-out log-loss reduction. Count tables fit on TRAIN/monitor episodes and score on DEV. Metrics refer to movement only, not reward or game rules. V1 downsampling here uses the exact same recorded tape, with the stated aggregation of real keys. It does not train a coarsened model.

| Tape | Current key changes | Key gain over tile and prior movement | Additional gain with previous key already present |
|---|---:|---:|---:|
| Pac-Man v1, 2 updates/frame | 8.3% | ~0.18 bits | ~0.05 bits |
| Same v1 tape, grouped into 6, first key | 8.3% | ~0.36 bits | ~0.16 bits |
| Pac-Man v2, 6 updates/frame | 17.8% | ~0.40 bits | ~0.31 bits |
| Craftax, movement on the same type of held-out stratified predictor | 83.1% | 1.01 bits | 0.68 bits |

Both Pac-Man datasets contain all four directional keys. The consequential difference is that successive actions in Pac-Man mostly repeat, and many held inputs only become effective at junctions. V2 advances or changes the command more often and adds substantial signal beyond its predecessor. Comparing v1's two temporal grids shows a cadence effect in the *labels*. It does not apportion the model's gain between cadence and corpus changes.

Coarsening v2 from 6 to 12 updates per observation makes the key sequence more informative (about 0.62 bits versus 0.49 for its first key). It also hides a key change within about 17.5% of windows if storing one action. A release protocol that simply subsamples frames and keeps the last key loses both action timing and a portion of the information needed for the longer transition. Holding an action for a declared longer interval or retaining the substep sequence would be different experiments. [Corpus readings](run/corpus.json)

## Training length and action routes

Take 48 real turns and 48 straight examples from disjoint held-out games, with exact recorded periphery, record and warm history. At the next transition, use three common full-noise draws, hold the target and optical history fixed, and intervene on the previous-action input and the latest Mamba action token. Use one diffusion prediction on each same target. Read losses over the cells occupied by Pac-Man before and after the move and over the whole grid. The alternating key is an ordinary opposite-direction action. Its loss measures information for predicting the *recorded* future; it does not measure the unknown real counterfactual's correctness.

| V2 training checkpoint | Correct-key turn-cell MSE | Change when the key is removed from both routes |
|---|---:|---:|
| 10% | 0.434 | +0.0057 |
| 50% | 0.203 | +0.0809 |
| 80% | 0.177 | +0.0908 |
| 100% | 0.166 | +0.0925 |

The final turn-cell no-key penalty is +0.0925 [0.0495, 0.1342]. An opposite key gives +0.1942 [0.1227, 0.2691]. Removing the direct denoiser action alone gives +0.1013 [0.0658, 0.1387]. Removing the latest action from belief alone gives −0.0090 [−0.0275, +0.0063]. The model's native world path uses action in predicting turns; its direct input dominates this one-transition probe. The within-checkpoint controls are more interpretable across training than raw loss levels across independently evolving token representations. Most of the measured improvement precedes the last portion of training. More updates could improve the local predictor, while the current rollout data expose a separate failure. [Checkpoint action interventions](run/checkpoints.json)

## Feeding back the generated state

48 archived v2 starts with a visible factual player through all measured horizons. The native K=4 open loop shares random seeds in recorded and no-key arms, and both use the archived previous key for the first frame. Compare those arms at each endpoint with a one-step branch refreshed from the real prefix at the same time. The refresh evaluation uses fresh native random noise. The paired start, movement target and token reader are common. Missing decoded player positions count as misses.

| Game updates | Recorded keys, self-fed | No new key, self-fed | Recorded history refreshed |
|---|---:|---:|---:|
| 6 | 89.6% | 89.6% | 89.6% |
| 12 | 77.1% | 68.8% | 85.4% |
| 30 | 58.3% | 33.3% | 89.6% |
| 60 | 35.4% | 14.6% | 89.6% |

At 60 updates the recorded keys add +20.8 points [8.3, 33.3] over removing newly supplied inputs. Refreshing real history adds +54.2 points [35.4, 70.8] over the self-fed recorded-key path. The largest measured problem is keeping the generated scene and its subsequent conditioning grounded. The intervention corrects every part of the history, so it cannot isolate the earliest failing feature, distinguish position drift from ghost/mode/context drift, or quantify the value of a particular training repair. [Horizon comparison](run/horizon.json)

## Held keys and resolution

The original held-key rollout retains the archived key for its first prediction, then applies the intervention. Shifting the approximate rule to have that same first key yields 29.8% within 8 px with missing predictions counted as misses, or 31.5% conditional on detection, versus 26.5% and 28.1% against the immediate-key rule. The reference shift also changes which key/start pairs count as distinct turns (264 to 228). It removes a timing mismatch without removing the steering deficit. The rule is still an approximation to the engine. [Held-key alignment re-score](run/held_phase.json)

Spatial downsampling would reduce pixel throughput. The current coarse prediction still sums the same 81 latent cells, so changing native cell size alone does not directly change their relative score weights. The original tracker recovers the factual Pac-Man position to 0.62 px median with current tokens. The current test neither establishes a resolution bottleneck nor prices a newly trained lower-resolution model. The most discriminating next dataset is fixed starting situations with actual engine branches after different legal keys at meaningful turns, aligned from the first key. The most discriminating training test is short generated-context continuation scored against real successors, with a matched factual-context continuation. These separate action diversity and state drift without an overnight repetition of the same recipe.

[Temporal action repeat in ALE](https://arxiv.org/abs/1709.06009) · [Same-state action-control tests in CoCo](https://arxiv.org/abs/2608.04653) · [Small task-critical details in DIAMOND](https://arxiv.org/abs/2405.12399)

On the 48-turn local checkpoint panel, the source and target player occupy an average of 1.17 distinct grid cells. Those cells account for 29.9% of final-checkpoint factual periphery MSE in the one-call probe. The objective already sees a concentrated local error. Spatial downsampling is therefore a throughput idea with a detail trade-off, rather than a reliable way to strengthen action credit. [Loss allocation](run/local_loss.json)
