# Why the sprites jump

The remake draws the coordinates it receives with its game executive stopped. Pac-Man's position is passed through after subtracting the horizontal padding and rounding.

On seven 96-step stable dreams, the previous display shows 40 Pac-Man moves over 16 pixels on consecutive decoded active frames. Thirty-two connect two ordinary periphery detections. The original tracker locates 98.3% of detected factual Pac-Man sprites within eight pixels, with a median error of 0.60 pixels. In dreams its winning location can shift between cells. At 26 of the 40 jumps, full reader scores contain an alternate detection near the previous location. At 14, the periphery and preprojection heads agree on the jump destination. These sets can overlap. Both readers use the same sampled frame, so agreement can still reflect a shared error.

A leap to Pac-Man means the ghost moves more than 16 pixels in one active step, starts more than 18 pixels away from him, and lands within 10 pixels. Stable mode has 18, including 15 red and three pink. Fifteen remain after excluding movements where Pac-Man also jumps. The original reader makes four. Eleven of the 18 use a destination supplied by the missing-actor fallback. Thirteen have an alternate detection near the ghost's last position. Both readers had selected each ghost's winning position independently, with no continuity check.

## Display change

The display associates detections across active frames. It checks nearby lower-ranked detections when a winner jumps, holds one frame, and allows reacquisition after consistent evidence at a reachable position. The two-way reassignment preserves identities when both raw assignments jump and the opposite pair is feasible. The tunnel uses the pinned engine's actual row and offscreen wrap distance. The tracker permits real overlaps and clears tracks across sustained phase changes. It has no access to the controls or the game's future.

The display uses the same preprojection head refitted on 480 labeled one-step samples from the frozen model. The 80 calibration scenes and 90 DEV scenes stay fixed. The new head cuts false sightings across five actors from 22 to 17 on the exact one-step labels. A separate player-only probe gets 71/79 within eight pixels on all three seeds at 480 samples. At 160 samples the same head gets 53–71/79, and a version with 4.2× as many parameters gets 58–71/79. Adding a spatial convolution at 480 scenes also gets 71/79 on every seed. Broader native training stabilized the head. The continuity change removes the jumps.

| Stable sampler, identical latents | Previous display | Tracked display and refit |
|---|---:|---:|
| Consecutive active Pac-Man jumps over 16 px | 40 | 0 |
| Named ghost leaps to Pac-Man | 18 | 0 |
| Large two-way ghost identity exchanges | 3 | 0 |
| Pac-Man within eight pixels of the recorded continuation | 232 | 240 |
| Ghosts within eight pixels of the recorded continuation | 927 | 929 |
| Pac-Man missing against the reference | 82 | 119 |
| Ghosts missing against the reference | 207 | 289 |

Across stable, focused assist, burst assist and eye-only tapes, consecutive active Pac-Man jumps fall from 193 to zero, ghost leaps to Pac-Man from 76 to zero, and large identity exchanges from 11 to zero. Every reader comparison reuses identical latents. The true gameplay can diverge from the recorded continuation. Reappearance after a gap can still look abrupt, and phase changes use their own reader. Across 40 factual death windows, both displays draw 14 of 24 pixel-labeled contacts with both actors correctly localized.

## Steering assist

On a directional action, each coarse denoising step is evaluated with the requested key and with the same history and a CAER-trained null action at the denoiser input. The sampler adds the difference back to the conditional periphery prediction, weighted around the two estimates' likely player locations. No sprite or direction is placed by the renderer. Lighting and the fine view use the normal sampling routes and release takes the original sampler. This is classifier-free guidance applied to action conditioning. The first-step reversal and turn tests improve, while the long assisted rollouts still degrade. The assist is off by default and **C** toggles it.

[Jump attribution](run/reliability/teleport-cases.json) · [Original-head tracking ablation](run/reliability/ghost-teleports.json) · [Final replay and contact guard](run/reliability/ghost-teleports-480.json) · [Width and data experiment](run/reliability/reader-capacity.json) · [Five-actor refit](run/reliability/hidden-joint-capacity.json)
