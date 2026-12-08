# Player identity and deliberate gaze

## Red-ghost reacquisition

Across 1,872 saved steps from the deployed sampler, ten displayed Pac-Man jumps ended close to the red ghost. Nine followed a visibility gap and one followed a phase change. The original smoother had already removed jumps between consecutive active frames. At reacquisition, two readers can agree on the same mistaken identity, so requiring agreement changes the count only from ten to nine.

The tested handoff checks a distant player observation when it coincides with a named ghost. It looks for a nearby plausible player candidate separate from the ghost, and otherwise leaves the player temporarily unresolved. Continuous movement into a real contact remains eligible. The handoff reduces red-ghost landings from ten to one on the same latent tapes, with 61 fewer visible player frames and the same 203 estimates within eight pixels of the recorded reference. It does not remove other jumps. The display never feeds position decisions back to Saccade.

## What the fine crop adds

The regular viewer reads periphery tokens and uses the denoiser's physical state before projection when the primary actor reader abstains. It does not read the fine crop. The probe compares the same 176 training and 96 held-out generated first frames, using an actor-centered crop as an evidence-access test. The eligible near-red crop subset has 72 visible targets of each identity. The table reports the median of three fits.

| Evidence given to the same probe | Pac-Man within 8 px | Red ghost within 8 px |
|---|---:|---:|
| Periphery | 35/72 | 41/72 |
| Plus preprojection physical features | 42/72 | 45/72 |
| Plus sampled fine crop | 44/72 | 42/72 |
| Plus preprojection fine features | 46/72 | 48/72 |

The richer fine reader receives only the crop that Saccade actually drew. It can corroborate a disputed identity inside that crop. It did not recover any additional actor in the 384-step native comparison over the handoff alone. It remains available as an explicit option alongside the shipped handoff. The targeted-crop test establishes capacity to read useful detail, and native coverage and actual benefit still need to be demonstrated.

## Gaze preview

Uniform gaze is the demo's original default. The published eye uses its learned branch on 20% of looks, and the 80% uniform draws still cover the full fixation lattice. Its deployment and the ordinary uniform arm both switched on 98% of the 480 evaluation frames. The prototype chooses the saved eye's best-scoring crop and retains the last choice until another crop has a 1.6× larger policy probability. The actual crop and outline share the same selection. There are no targets supplied by the player or ghost readers.

In the native matched-input replay, the preview switched in 28% of frames compared with uniform's 98%. It covered the depicted Pac-Man at 140/350 visible opportunities versus 57/360 and a depicted named ghost at 271/371 versus 103/323. Both replays reached 384 steps. Their different acquired crops changed the subsequent dream, including the sampled rewards. This test does not qualify a new training policy. The preview uses the existing published head and **E** toggles between deliberate acquisition and uniform.

## Craftax and a decision token

The earlier frozen Craftax comparison of the joint outcome objective found an acquired-history terminal improvement of +0.034 nats relative to its incumbent and a changed-reward regression of −0.044 nats. Today's cached holdout comparison shows the same tradeoff. At 40% the common-history terminal continuation gain over uniform is +0.0068 for the joint head versus +0.0017 for the published-reference head. Greedy joint decisions improve that reading, while ordinary-reward credit loses about 0.0145 nats against uniform. This does not amount to a general qualification.

The original look token was a one-way query through the physical denoiser and cached history. Its old information objective collapsed onto the HUD. The current actor uses window features from the physical activations with a shared prediction head. The new frozen-feature comparison restores a learned scene query while keeping visual credit fixed. It shows a promising Pac-Man terminal gain over matched mean pooling, but on Craftax it still loses changed-reward credit or selects zero update strength. Production look tokens should read the physical and already committed features before the current crop exists, score a new look or retaining the current one, then hand the crop to the motor readout. The physical pass should stay invariant to changes in the look token. This prototype does not test that streaming integration or its costs.

## Overnight decision

V4's file named ckpt_10 contains global update 7,813, before soft CAER and learned gaze. Global update 10,313 is ckpt_30, already 2,500 updates into the previous fine-tune. The stop was global 11,813. Its comparable light steering panel gives 106/200 versus 104/200 at 10,313. The monitor G1 improved from 0.0018271 to 0.0017504, about 4.2%. Late ghost and phase tests still do not establish a sustained gameplay gain.

To improve the existing demo, start with a time-boxed 1,500-update paired comparison from global 10,313 and keep the stopped 4,000-update checkpoint as the deployment fallback. Use the same corpus, soft CAER and V4 record rule. Teach the eye with the canonical joint objective, sample by reward bin and observed continuation, and compare actual acquired histories against the same source with the incumbent gaze. Check steering, terminal behavior and sustained play. At the measured late wall rate, 1,500 updates is about 2.5 hours per arm before additional evaluations.

To test early co-adaptation cleanly instead, use the actual base file ckpt_10 and refit the bootstrap. A 5,000-update arm is about eight hours of training at the measured rate. The existing 608-site eye buffer uses the old credit target layout and cannot seed the new credit supervision. The canonical teacher already includes continuation. Reuse only the joint sampler from the older experimental adapter, because the adapter's old score wrapper would add continuation a second time. Keep look-token integration separate from this comparison until its causal and behavioral gates pass.

A frozen V4 smoke completed a fresh 16-site bootstrap using all 49 alternatives and the joint sampler. It ran in 69 seconds and made zero world-weight updates. The allocator warned once and recovered. The production-size head and world run remain separate from this test.

[Red-jump audit](run/red-jumps.json) · [Native reader and gaze replays](run/native-readout.json) · [Fine evidence test](run/fine-comparison.json) · [Actual gaze preview](run/deliberate-gaze.mp4) · [Craftax and common-history gaze credit](run/gaze-policy.json) · [Look-query comparison](run/look-query.json) · [Checkpoint and bootstrap preflight](run/overnight-check.json)
