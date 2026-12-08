# Playable demo reliability check

The keyboard previously read the held-key state when a model step began. A press and release between two steps could disappear. The launcher now queues the tap for the next generated frame and shows the action sent to the model. A real-launcher test posts press and release together while a step is outstanding and verifies that Left, Right, Up and Down each reach Saccade once. Restart clears the input queue, the world state and the sampler's noise history.

The earlier launch explicitly used episode 34, frame 111, with the game already in progress. The default opening now selects a complete level-one episode at the first playable frame after the archived READY sequence (frame 41, score 0 on the current bundle). Those opening frames warm Saccade. Play after that point is imagined by the model. The requested two-times floating client is 448×600, including the command strip. The viewport preserves the 224×288 aspect ratio.

## Frozen same-keys validation

We tested causal correlation of the initial periphery and lighting noise with an unchanged world. Both noise tensors retain unit Gaussian marginals. The fine-glimpse noise and context writes keep their original draws, and the random generator advances by exactly the same number of draws. This adapts the progressive noise construction of [Preserve Your Own Correlation](https://arxiv.org/abs/2305.10474) to inference on a frozen model. That paper used a corresponding training setup.

We selected a neighbor correlation of 0.96 on a small discovery set, then reused it on eight separate level-one openings and eight mid-game cases of 40 frames each. Same checkpoint, histories, keys and seed within each pair on CUDA. The recorded real path supplies descriptive reference positions. A plausible imagined trajectory can diverge from it.

| Measure on the 16 validation starts | Native | Correlated |
|---|---:|---:|
| Pac-Man missing out of 608 visible opportunities | 104 | 63 |
| Pac-Man within 8 pixels out of 608 | 259 | 278 |
| Named ghost missing out of 2,216 visible opportunities | 460 | 387 |
| Ghost visibility switches while the reference ghost stayed visible | 222 | 170 |
| Ghost shown in a reference-absent slot while active | 92 | 120 |
| Wrong non-play marks on real active frames | 27 | 27 |
| Openings where held Left and held Right moved in opposite requested directions | 8/8 | 8/8 |

At the separate actual opening used in the live launcher, retaining the same recorded keys gives 19→0 named ghost misses over 160 opportunities with correlation. Other cases have weaker gains. In the eight mid-game cases, Pac-Man is missing less but agrees with the recorded position less often by the 8-pixel metric (73→62). Saccade can still miss turns or drift.

We also tested a display-only confidence filter. It dismissed a few one-frame phase changes but delayed the one true transition on the long tapes and recovered no additional correct ghost positions on those tapes. It is left out of the live demo. The existing qualified pellet display remains active.

[Same-keys clip with both samplers](run/reliability/same-keys-stability.mp4) · [Independent validation](run/reliability/sampling-validation.json) · [Keyboard transport test](run/reliability/live-tap.json) · [Reader-only control](run/reliability/reader-stability.json)
